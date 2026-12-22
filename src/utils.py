import torch
from torch_geometric.data import Data
import torch.nn as nn

import numpy as np
from matplotlib import pyplot as plt 
import pandas as pd
import copy
import os

from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score,average_precision_score

import pickle

def prepare_mortality_time_to_event(
    ADMISSIONS,
    encoded_data,
    node2id,
    version,
    device,
    obs_size=48,
    gap_size=12,
    pred_size=48,
    use_censoring=True
):
    cols = get_column_names(version)

    hf_admissions = filter_graph_admissions(
        ADMISSIONS,
        encoded_data,
        cols
    ).copy()

    hf_admissions[cols["ADMIT"]] = pd.to_datetime(hf_admissions[cols["ADMIT"]])
    hf_admissions[cols["DISCH"]] = pd.to_datetime(hf_admissions[cols["DISCH"]])

    if "DEATHTIME" in hf_admissions.columns:
        hf_admissions["DEATHTIME"] = pd.to_datetime(hf_admissions["DEATHTIME"])
        event_time_col = "DEATHTIME"
    else:
        event_time_col = None

    hf_admissions["time_to_event_hours"] = np.nan

    if event_time_col is not None:
        hf_admissions.loc[
            hf_admissions[cols["FLAG"]] == 1,
            "time_to_event_hours"
        ] = (
            (hf_admissions[event_time_col] - hf_admissions[cols["ADMIT"]])
            .dt.total_seconds() / 3600
        )

    hf_admissions.loc[
        hf_admissions[cols["FLAG"]] == 0,
        "time_to_event_hours"
    ] = (
        (hf_admissions[cols["DISCH"]] - hf_admissions[cols["ADMIT"]])
        .dt.total_seconds() / 3600
    )

    lower = obs_size + gap_size
    upper = obs_size + gap_size + pred_size

    hf_admissions["mortality"] = 0

    death_mask = (
        (hf_admissions[cols["FLAG"]] == 1) &
        (hf_admissions["time_to_event_hours"] >= lower) &
        (hf_admissions["time_to_event_hours"] <= upper)
    )

    hf_admissions.loc[death_mask, "mortality"] = 1

    if use_censoring:
        hf_admissions["censored"] = (
            (hf_admissions[cols["FLAG"]] == 0) |
            (hf_admissions["time_to_event_hours"] < lower)
        )

    print("ICU-style time-to-event labeling complete")
    print(f"  Positive cases: {hf_admissions['mortality'].sum()}")
    print(f"  Event rate: {hf_admissions['mortality'].mean():.4f}")
    print(f"  Window: [{lower}, {upper}] hours from admission")

    if use_censoring:
        print(f"  Censored: {hf_admissions['censored'].sum()}")

    visit_nodes_all, visit_nodes, node2patient = build_visit_patient_mapping(
        encoded_data,
        node2id,
        hf_admissions,
        cols,
        device
    )

    return {
        "hf_admissions": hf_admissions,
        "visit_nodes_all": visit_nodes_all,
        "visit_nodes": visit_nodes,
        "node2patient": node2patient,
        "obs_size": obs_size,
        "gap_size": gap_size,
        "pred_size": pred_size
    }


##########.  sequential functions .##########

def build_sequential_hf_diagnosis_data(
    hf_admissions,
    node2id,
    test_size=0.2,
    stratify_first_visit=False,
    random_state=42,
    device='cpu',
    version=None,
    min_num_hadm=2
):
    """
    Build sequential node and BINARY future HF onset tensors.
    Label = 1 if any HF code appears in any future admission within 365 days.
    """
    if 'full' in version:
        SUBJECT_COL = 'subject_id'.upper()
        HADMTIME_COL = 'admittime'.upper()
        HADM_COL = 'hadm_id'.upper()
    else:
        SUBJECT_COL = 'subject_id'
        HADMTIME_COL = 'admittime'
        HADM_COL = 'hadm_id'

    # Build sequences + filter min admissions
    patient_sequences = {}
    max_seq_len = 0
    for pid, group in hf_admissions.groupby(SUBJECT_COL):
        group = group.sort_values(HADMTIME_COL)
        if len(group) < min_num_hadm:
            continue

        seq_nodes = [node2id[vid] for vid in group[HADM_COL]]
        seq_labels = group['future_hf_365d'].tolist()  # binary 0/1 scalars

        patient_sequences[pid] = {'nodes': seq_nodes, 'labels': seq_labels}
        max_seq_len = max(max_seq_len, len(seq_nodes))

    unique_patients = list(patient_sequences.keys())
    num_patients = len(unique_patients)

    total_before = hf_admissions[SUBJECT_COL].nunique()
    num_removed = total_before - num_patients

    print(f"Patients removed (≤ {min_num_hadm-1} admission): {num_removed}")
    print(f"Patients kept (≥ {min_num_hadm} admissions): {num_patients}")

    if num_patients == 0:
        raise ValueError("No patients after filtering")

    # Tensors (now 2D labels)
    node_tensor = torch.zeros((num_patients, max_seq_len), dtype=torch.long, device=device)
    label_tensor = torch.zeros((num_patients, max_seq_len), dtype=torch.float32, device=device)
    mask_tensor = torch.zeros((num_patients, max_seq_len), dtype=torch.bool, device=device)

    for i, pid in enumerate(unique_patients):
        seq_nodes = np.array(patient_sequences[pid]['nodes'])
        seq_labels = np.array(patient_sequences[pid]['labels'], dtype=np.float32)
        seq_len = len(seq_nodes)
        node_tensor[i, :seq_len] = torch.tensor(seq_nodes, device=device)
        label_tensor[i, :seq_len] = torch.tensor(seq_labels, device=device)
        mask_tensor[i, :seq_len] = 1

    # Time delta tensor
    time_delta_tensor = torch.zeros((num_patients, max_seq_len), dtype=torch.float32, device=device)

    if 'time_delta_days' in hf_admissions.columns:
        for i, pid in enumerate(unique_patients):
            patient_adms = hf_admissions[hf_admissions[SUBJECT_COL] == pid].sort_values(HADMTIME_COL)
            seq_deltas = patient_adms['time_delta_days'].values
            seq_len = min(len(seq_deltas), max_seq_len)
            time_delta_tensor[i, :seq_len] = torch.tensor(seq_deltas[:seq_len], dtype=torch.float32, device=device)
    else:
        print('No time_delta_days — using zeros.')

    # Train/test split
    if stratify_first_visit:
        first_labels = np.array([
            label_tensor[i, mask_tensor[i].nonzero(as_tuple=True)[0][0]].item()
            for i in range(num_patients)
        ])
        train_idx, test_idx = train_test_split(
            np.arange(num_patients),
            test_size=test_size,
            stratify=first_labels,
            random_state=random_state
        )
    else:
        indices = np.arange(num_patients)
        split = int(num_patients * (1 - test_size))
        train_idx, test_idx = indices[:split], indices[split:]

    print("Sequential HF onset data prepared (365-day binary):")
    print(f"- Patients: {num_patients}, Max sequence length: {max_seq_len}")
    print(f"- Train patients: {len(train_idx)}, Test patients: {len(test_idx)}")

    return {
        'train_nodes': node_tensor[train_idx],
        'train_labels': label_tensor[train_idx],
        'train_mask': mask_tensor[train_idx],
        'test_nodes': node_tensor[test_idx],
        'test_labels': label_tensor[test_idx],
        'test_mask': mask_tensor[test_idx],
        'train_time_deltas': time_delta_tensor[train_idx],
        'test_time_deltas': time_delta_tensor[test_idx],
        'max_seq_len': max_seq_len,
        'num_patients': num_patients
    }

def train_model(
    model,
    x,
    edge_index,
    edge_type,

    seq_nodes_train, seq_labels_train, seq_mask_train,
    seq_nodes_test, seq_labels_test, seq_mask_test,
    train_time_deltas=None, test_time_deltas=None,
    
    num_epochs=50,
    lr=1e-3,
    device='cpu',
    pos_weight=None,                # Optional: scalar or tensor for binary weighting    
):
    """
    Training loop for sequential predictors — now optimized for binary tasks.
    Labels are 2D [batch, seq_len] (0/1 per visit).
    Tracks best model on AUPRC.
    """
    model = model.to(device)

    # Loss: BCE for binary classification
    criterion = nn.BCEWithLogitsLoss(
        reduction='none',
        pos_weight=pos_weight.to(device) if pos_weight is not None else None
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Move inputs to device
    x = x.to(device)
    seq_nodes_train = seq_nodes_train.to(device)
    seq_labels_train = seq_labels_train.to(device)
    seq_mask_train = seq_mask_train.to(device)

    seq_nodes_test = seq_nodes_test.to(device)
    seq_labels_test = seq_labels_test.to(device)
    seq_mask_test = seq_mask_test.to(device)

    if train_time_deltas is not None:
        train_time_deltas = train_time_deltas.to(device)
    if test_time_deltas is not None:
        test_time_deltas = test_time_deltas.to(device)

    for epoch in range(1, num_epochs + 1):

        # ---- Training ----
        model.train()
        optimizer.zero_grad()

        logits = model(
            x,
            edge_index,
            seq_nodes_train,
            seq_mask_train,
            time_deltas=train_time_deltas,
            edge_type=edge_type
        )

        # Binary case: mask is 2D [batch, seq_len]
        mask = seq_mask_train.float()  # ensure float for multiplication

        loss_tensor = criterion(logits, seq_labels_train)
        loss = (loss_tensor * mask).sum() / mask.sum()  # average over real visits
                
        loss.backward()
        optimizer.step()

        # ---- Evaluation ----
        model.eval()
        with torch.no_grad():
            logits_eval = model(
                x,
                edge_index,
                seq_nodes_test,
                seq_mask_test,
                time_deltas=test_time_deltas,
                edge_type=edge_type
            )

            # Flatten real positions (2D)
            valid_mask = seq_mask_test.bool()  # [batch, seq_len]
            
            probs = torch.sigmoid(logits_eval[valid_mask]).cpu().numpy()
            labels = seq_labels_test[valid_mask].cpu().numpy()

            # Binary metrics
            auc = roc_auc_score(labels, probs) if len(labels) > 0 else 0
            acc = accuracy_score(labels, (probs > 0.5).astype(int)) if len(labels) > 0 else 0
            auprc = average_precision_score(labels, probs) if len(labels) > 0 else 0

        if epoch % 5 == 0 or epoch == 1:            
            print(f"Epoch {epoch:02d}: Loss={loss.item():.4f}, "                
                f"Test: AUROC={auc:.4f}, AUPRC={auprc:.4f}, Acc={acc:.4f}")
        



def build_sequential_patient_data(
    hf_admissions,
    node2id,
    label_source,
    label_type='column',   # 'column' or 'dict'
    stratify_first_visit=True,
    test_size=0.2,
    random_state=42,
    device='cpu',
    version = None,
    min_num_hadm=0
):
    """
    Build sequential node, label, and mask tensors for patients.

    Parameters
    ----------
    hf_admissions : pd.DataFrame
        Patient admissions dataframe.
    node2id : dict
        Mapping from hadm_id to node index.
    label_source : str or dict
        If label_type='column', the column name containing labels.
        If label_type='dict', a dictionary mapping hadm_id to label.
    label_type : str
        'column' for mortality, 'dict' for readmission.
    stratify_first_visit : bool
        Whether to stratify train/test by first visit label.
    test_size : float
        Fraction of patients in test set.
    random_state : int
    device : str
        PyTorch device.
    version: str
        Full dataset 'full' or demo version (None). 
    min_num_hadm: int
        Minimum number of admissions. 
    
    Returns
    -------
    Dict with train/test node, label, mask tensors.
    """
    
    if version == 'full' or version == 'full_with_text':
        SUBJECT_ID_COL = 'subject_id'.upper()
        HADM_TIME_COL = 'admittime'.upper()
        HADM_COL = 'hadm_id'.upper()
    
    else:
        SUBJECT_ID_COL = 'subject_id'
        HADM_TIME_COL = 'admittime'
        HADM_COL = 'hadm_id'

    # Build sequences
    patient_sequences = {}
    max_seq_len = 0
    for pid, group in hf_admissions.groupby(SUBJECT_ID_COL):
        group = group.sort_values(HADM_TIME_COL)
        seq_nodes = [node2id[vid] for vid in group[HADM_COL]]

        if len(seq_nodes) <= min_num_hadm:
            continue
        
        if label_type == 'column':
            seq_labels = [row[label_source] for _, row in group.iterrows()]
        elif label_type == 'dict':
            seq_labels = [label_source[vid] for vid in group[HADM_COL]]
        else:
            raise ValueError("label_type must be 'column' or 'dict'")
        
        patient_sequences[pid] = {'nodes': seq_nodes, 'labels': seq_labels}
        max_seq_len = max(max_seq_len, len(seq_nodes))
    
    unique_patients = list(patient_sequences.keys())
    num_patients = len(unique_patients)

    total_patients = hf_admissions[SUBJECT_ID_COL].nunique()
    num_removed = total_patients - num_patients
    
    # Pad sequences
    node_tensor = torch.zeros((num_patients, max_seq_len), dtype=torch.long, device=device)
    label_tensor = torch.zeros((num_patients, max_seq_len), dtype=torch.float32, device=device)
    mask_tensor  = torch.zeros((num_patients, max_seq_len), dtype=torch.bool, device=device)
    
    for i, pid in enumerate(unique_patients):
        seq_nodes = patient_sequences[pid]['nodes']
        seq_labels = patient_sequences[pid]['labels']
        seq_len = len(seq_nodes)
        node_tensor[i, :seq_len] = torch.tensor(seq_nodes, device=device)
        label_tensor[i, :seq_len] = torch.tensor(seq_labels, device=device)
        mask_tensor[i, :seq_len] = 1

    # Time delta tensor
    time_delta_tensor = torch.zeros(
        (num_patients, max_seq_len),
        dtype=torch.float32,
        device=device
    )

    if  'time_delta_days' in hf_admissions.columns:
        for i, pid in enumerate(unique_patients):

            patient_adms = (
                hf_admissions[hf_admissions[SUBJECT_ID_COL] == pid]
                .sort_values(HADM_TIME_COL)
            )
            seq_deltas = patient_adms['time_delta_days'].values
            seq_len = min(len(seq_deltas), max_seq_len)
            time_delta_tensor[i, :seq_len] = torch.tensor(
                seq_deltas[:seq_len],
                dtype=torch.float32,
                device=device
            )
    else: print('No time delta days specified.')

    
    # Stratified train/test split
    if stratify_first_visit:
        first_labels = []
        for i in range(num_patients):
            valid_indices = mask_tensor[i].nonzero(as_tuple=True)[0]
            first_labels.append(label_tensor[i, valid_indices[0]].item())
        first_labels = np.array(first_labels)
        
        train_idx, test_idx = train_test_split(
            np.arange(num_patients),
            test_size=test_size,
            stratify=first_labels,
            random_state=random_state
        )
    else:
        indices = np.arange(num_patients)
        split = int(num_patients * (1 - test_size))
        train_idx, test_idx = indices[:split], indices[split:]
    
    data = {
        'train_nodes': node_tensor[train_idx],
        'train_labels': label_tensor[train_idx],
        'train_mask' : mask_tensor[train_idx],
        'test_nodes' : node_tensor[test_idx],
        'test_labels' : label_tensor[test_idx],
        'test_mask'  : mask_tensor[test_idx],
        'train_time_deltas': time_delta_tensor[train_idx],
        'test_time_deltas': time_delta_tensor[test_idx],
        'max_seq_len': max_seq_len,
        'num_patients': num_patients
    }
    
    print(f"Sequential data preparation complete ({label_type} labels):")
    print(f"- Original patients: {total_patients}, Remaining patients (>1 visits): {num_patients}")
    print(f"- Patients: {num_patients}, Max sequence length: {max_seq_len}")
    print(f"- Train patients: {len(train_idx)}, Test patients: {len(test_idx)}")
    
    return data

def build_phkg_with_codes(
    encoded_data,                 
    literal_dict=None,
    prefix_codes=True,
    emb_dim=30,                   
    device='cpu',
    use_text_emb=False,
    make_bidirectional=False,
    lab_weight_norm='zscore',     # 'zscore', 'minmax', 'none', or 'raw'
    nan_replacement=1.0           # default weight when value is nan or missing
):
    """
    Build PHKG with:
    - Optional text embedding initialization for code nodes
    - Lab values as normalized edge weights (on lab-type edges only)
    """
    edge_type_map = {'med': 0, 'lab': 1, 'proc': 2, 'diag': 3}
    visit_nodes_all = list(encoded_data.keys())
    node2id = {vid: i for i, vid in enumerate(visit_nodes_all)}
    current_idx = len(visit_nodes_all)

    edge_src, edge_dst, edge_type, edge_weight = [], [], [], []

    code_emb_dict = {}
    text_emb_dim = emb_dim

    if use_text_emb:
        for vid, content in encoded_data.items():
            for key in ['diag', 'proc', 'med', 'lab']:
                codes = content.get(key, np.array([]))
                embs = content.get(f'{key}_emb', np.array([]).reshape(0, 384))
                for code, emb in zip(codes, embs):
                    code_key = f"{key}_{code}" if prefix_codes else str(code)
                    code_emb_dict[code_key] = emb
                    text_emb_dim = emb.shape[0]

    # Pre-collect lab values for normalization (only if needed)
    lab_values_per_type = {}  # itemid → list of values across all admissions
    if literal_dict is not None and lab_weight_norm != 'none':
        for (visit_uri, lab_uri), val in literal_dict.items():
            if visit_uri.startswith('hadm#') and lab_uri.startswith('loinc#'):
                itemid = lab_uri.split('#')[1]
                if itemid not in lab_values_per_type:
                    lab_values_per_type[itemid] = []
                if np.isfinite(val):
                    lab_values_per_type[itemid].append(val)

    # Compute normalization stats per lab type
    lab_norm_stats = {}
    for itemid, vals in lab_values_per_type.items():
        if not vals:
            continue
        vals = np.array(vals)
        if lab_weight_norm == 'zscore':
            mean = vals.mean()
            std = vals.std() if vals.std() > 0 else 1.0
            lab_norm_stats[itemid] = ('zscore', mean, std)
        elif lab_weight_norm == 'minmax':
            minv, maxv = vals.min(), vals.max()
            if maxv > minv:
                lab_norm_stats[itemid] = ('minmax', minv, maxv)
            else:
                lab_norm_stats[itemid] = ('none', 0, 1)

    # Build edges
    for vid, content in encoded_data.items():
        visit_idx = node2id[vid]
        for key, codes in content.items():
            if key in ['diag_emb', 'proc_emb', 'med_emb', 'lab_emb']:
                continue
            codes = np.array(codes).flatten()
            for code in codes:
                code_key = f"{key}_{code}" if prefix_codes else str(code)
                if code_key not in node2id:
                    node2id[code_key] = current_idx
                    current_idx += 1
                code_idx = node2id[code_key]

                edge_src.append(visit_idx)
                edge_dst.append(code_idx)
                edge_type.append(edge_type_map[key])

                # Edge weight logic
                weight = 1.0
                if key == 'lab' and literal_dict is not None:
                    visit_uri = f"hadm#{vid}"
                    lab_uri = f"loinc#{code}"
                    val = literal_dict.get((visit_uri, lab_uri), np.nan)
                    if np.isfinite(val):
                        itemid = str(code)
                        if itemid in lab_norm_stats:
                            norm_type, *params = lab_norm_stats[itemid]
                            if norm_type == 'zscore':
                                mean, std = params
                                weight = (val - mean) / std
                            elif norm_type == 'minmax':
                                minv, maxv = params
                                weight = (val - minv) / (maxv - minv)
                            # 'none' or 'raw' → weight = val
                            else:
                                weight = val
                        else:
                            weight = val
                    else:
                        weight = nan_replacement  # nan → safe default

                edge_weight.append(weight)

    # Build graph tensors
    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long, device=device)
    edge_type = torch.tensor(edge_type, dtype=torch.long, device=device)
    edge_weight = torch.tensor(edge_weight, dtype=torch.float32, device=device)

    if make_bidirectional:
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        edge_type = torch.cat([edge_type, edge_type], dim=0)
        edge_weight = torch.cat([edge_weight, edge_weight], dim=0)

    num_nodes = current_idx
    node_type = torch.zeros(num_nodes, dtype=torch.long, device=device)
    node_type[len(visit_nodes_all):] = 1

    # Node features
    if use_text_emb:
        x = torch.randn(num_nodes, text_emb_dim, device=device)
        print("Initializing code nodes with text embeddings...")
        for code_key, code_idx in tqdm(node2id.items()):
            if code_key in code_emb_dict:
                x[code_idx] = torch.tensor(code_emb_dict[code_key], dtype=torch.float32, device=device)
    else:
        x = torch.randn(num_nodes, emb_dim, device=device) * 0.01

    return Data(
        edge_index=edge_index,
        edge_type=edge_type,
        edge_weight=edge_weight,
        node_type=node_type,
        num_nodes=num_nodes,
        x=x
    ), node2id

def plot_mortality_dist(hf_admissions):
    # Count proportions
    mortality_dist = hf_admissions['mortality'].value_counts(normalize=True)
    mortality_dist.index = ['Alive', 'Deceased']

    # Plot
    mortality_dist.plot(kind='bar', color=['skyblue','salmon'])
    plt.ylabel("Proportion")
    plt.title("Mortality Label Distribution")
    plt.xticks(rotation=0)
    plt.show()

    print(mortality_dist)

def plot_readmt_dist(hf_admissions):

    # Define the windows you want to check
    windows = [7, 14, 30, 60, 90]

    label_distributions = {}

    for w in windows:
        readmit_labels = {}
        for pid, group in hf_admissions.groupby('subject_id'):
            group = group.reset_index(drop=True)
            for i, row in group.iterrows():
                if row['hospital_expire_flag'] == 1:
                    readmit_labels[row['hadm_id']] = 0
                    continue
                next_adm_time = group.loc[i+1, 'admittime'] if i+1 < len(group) else None
                if next_adm_time is not None:
                    delta_days = (next_adm_time - row['dischtime']).days
                    readmit_labels[row['hadm_id']] = 1 if 0 < delta_days <= w else 0
                else:
                    readmit_labels[row['hadm_id']] = 0
        # Save distribution as proportion
        label_distributions[w] = pd.Series(readmit_labels).value_counts(normalize=True)

    # Convert to DataFrame for easier plotting
    dist_df = pd.DataFrame(label_distributions).T
    dist_df.columns = ['No Readmit', 'Readmit']
    print(dist_df)

    # Plot
    dist_df.plot(kind='bar', stacked=True, figsize=(8,5))
    plt.ylabel("Proportion")
    plt.title("Readmission Label Distribution by Window Size")
    plt.show()



def plot_multiclass_diag_distribution(all_hf_codes,hf_seq_data):

    # Combine train and test labels
    all_labels = torch.cat([hf_seq_data['train_labels'], 
                            hf_seq_data['test_labels']], dim=0)  # [num_patients, seq_len, num_codes]

    # Sum over patients and sequence steps to get count per HF code
    class_counts = all_labels.sum(dim=(0,1)).cpu().numpy()  # shape [num_codes]

    # Plot
    plt.figure(figsize=(10,5))
    plt.bar(range(len(class_counts)), class_counts, color='skyblue')
    plt.xticks(range(len(class_counts)), all_hf_codes, rotation=45)
    plt.xlabel("HF Diagnosis Code")
    plt.ylabel("Number of Occurrences")
    plt.title("Distribution of HF Diagnosis Classes")
    plt.tight_layout()
    plt.show()

    # Print counts for each code
    for code, count in zip(all_hf_codes, class_counts):
        print(f"Code {code}: {int(count)} occurrences")    