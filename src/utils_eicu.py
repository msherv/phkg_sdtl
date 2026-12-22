import warnings

import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def get_column_names(version):

    if "full" in version.lower() or "mimic" in version.lower():
        return {
            "HADM": "HADM_ID",
            "SUBJECT": "SUBJECT_ID",
            "ADMIT": "ADMITTIME",
            "DISCH": "DISCHTIME",
            "FLAG": "HOSPITAL_EXPIRE_FLAG",
        }

    # eicu
    return {
        "HADM": "hadm_id",
        "SUBJECT": "subject_id",
        "ADMIT": "admittime",
        "DISCH": "dischtime",
        "FLAG": "hospital_expire_flag",
    }

def normalize_eicu_times(df, cols):

    df = df.copy()
    base = pd.Timestamp("2000-01-01")

    df = df.sort_values([cols["SUBJECT"], "unitvisitnumber"])

    df[cols["ADMIT"]] = pd.NaT
    df[cols["DISCH"]] = pd.NaT

    for pid, group in df.groupby(cols["SUBJECT"]):

        current_time = base

        for idx in group.index:

            admit = current_time

            offset = df.loc[idx, "unitdischargeoffset"]
            duration = pd.to_timedelta(offset, unit="m") if pd.notna(offset) else pd.Timedelta(0)

            disch = admit + duration

            df.loc[idx, cols["ADMIT"]] = admit
            df.loc[idx, cols["DISCH"]] = disch

            current_time = disch

    return df

def build_visit_patient_mapping(encoded_data, node2id, df):
    """
        visit_nodes[i] = node for visit i
        patient_ids[i] = patient for visit i
    """

    visit_nodes = []
    patient_ids = []
    node2patient = {}

    for vid in encoded_data.keys():

        node_idx = node2id[vid]

        pid = df.loc[df["hadm_id"] == vid, "subject_id"].values[0]

        node2patient[node_idx] = pid

        visit_nodes.append(node_idx)
        patient_ids.append(pid)

    visit_nodes = torch.tensor(visit_nodes)

    return visit_nodes, patient_ids, node2patient

def compute_time_deltas(df, cols):

    df = df.copy()
    df = df.sort_values([cols["SUBJECT"], cols["ADMIT"]]).reset_index()

    df["time_delta"] = 0.0

    for pid, group in df.groupby(cols["SUBJECT"]):

        prev_dis = None

        for _, row in group.iterrows():

            idx = row["index"]

            curr_adm = row[cols["ADMIT"]]

            if prev_dis is None:
                delta = 0.0
            else:
                delta = (curr_adm - prev_dis).total_seconds() / 3600.0 if pd.notna(curr_adm) and pd.notna(prev_dis) else 0.0

            df.loc[idx, "time_delta"] = max(delta, 0.0)

            prev_dis = row[cols["DISCH"]]

    return df.drop(columns=["index"])

def compute_future_labels(df, encoded_data, cols, code_set, window=365):

    labels = {}

    for pid, group in df.groupby(cols["SUBJECT"]):

        group = group.sort_values('admittime').reset_index(drop=True)

        for i, row in group.iterrows():

            vid = row[cols["HADM"]]
            flag = 0

            if i + 1 < len(group):

                for j in range(i + 1, len(group)):

                    delta = (group.loc[j, cols["ADMIT"]] - row[cols["DISCH"]]).days

                    if delta > window:
                        break

                    future_vid = group.loc[j, cols["HADM"]]
                    future_codes = set(
                        str(x) for x in np.array(
                            encoded_data[future_vid].get("diag", [])
                        ).flatten()
                    )

                    if future_codes & code_set:
                        flag = 1
                        break

            labels[vid] = flag

    return labels


def extract_diag_codes(encoded_data):

    all_codes = set()

    for content in encoded_data.values():
        diags = np.array(content.get("diag", [])).flatten()

        for d in diags:
            all_codes.add(str(d))

    all_codes = sorted(all_codes)

    code2idx = {c: i for i, c in enumerate(all_codes)}

    print("Number of diagnosis nodes:", len(all_codes))

    return all_codes, code2idx

def filter_admissions(admissions, encoded_data, cols):

    hf_admissions = admissions[
        admissions[cols["HADM"]].isin(encoded_data.keys())
    ].copy()

    print("Filtered admissions:", len(hf_admissions))

    return hf_admissions


def compute_future_hf_labels(
    hf_admissions,
    encoded_data,
    code_set,
    cols,
    window_days=np.inf,
):

    future_labels = {}

    for pid, group in hf_admissions.groupby(cols["SUBJECT"]):

        group = group.sort_values(cols["ADMIT"]).reset_index(drop=True)

        for i, row in group.iterrows():

            vid = row[cols["HADM"]]
            has_future_hf = 0

            if i + 1 < len(group):

                future_group = group.iloc[i + 1:]

                for _, future_row in future_group.iterrows():

                    future_vid = future_row[cols["HADM"]]

                    future_diags = set(
                        str(c)
                        for c in np.array(
                            encoded_data[future_vid].get("diag", [])
                        ).flatten()
                    )

                    if future_diags & code_set:
                        has_future_hf = 1
                        break

            future_labels[vid] = has_future_hf

    return future_labels

def prepare_dataset(version, admissions, encoded_data, data, node2id, device):

    cols = get_column_names(version)

    visit_nodes, patient_ids, node2patient = build_visit_patient_mapping(
        encoded_data,
        node2id,
        admissions,
    )

    diag_codes, code2idx = extract_diag_codes(encoded_data)

    hf_admissions = filter_admissions(admissions, encoded_data, cols)

    hf_admissions = normalize_eicu_times(hf_admissions, cols)
    hf_admissions = compute_time_deltas(hf_admissions, cols)

    hf_admissions = hf_admissions.sort_values(
        [cols["SUBJECT"], cols["ADMIT"]]
    ).reset_index(drop=True)

    future_labels = compute_future_hf_labels(
        hf_admissions,
        encoded_data,
        set(code2idx.keys()),
        cols,
    )

    hf_admissions["future_hf_365d"] = hf_admissions[cols["HADM"]].map(future_labels).fillna(0).astype(int)

    return {
        "graph": data,
        "node2id": node2id,
        "visit_nodes": visit_nodes,
        "node2patient": node2patient,
        "hf_admissions": hf_admissions,
        "diag_codes": diag_codes,
        "code2idx": code2idx,
    }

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


##### Readmission ########
def compute_readmission_labels(
    hf_admissions, cols, readmit_window=np.inf, eicu_patient_data=None
):
    """Label the next ICU stay within a finite window in days, without a ward filter.

    Finite windows include gaps from zero up to and including the window.
    The raw patient table must include every ICU stay, not just graph stays.
    """
    if not isinstance(readmit_window, (int, float, np.integer, np.floating)):
        raise ValueError("readmit_window must be a nonnegative number of days")
    if np.isnan(readmit_window) or readmit_window < 0:
        raise ValueError("readmit_window must be a nonnegative number of days")

    if np.isfinite(readmit_window):
        if eicu_patient_data is None:
            raise ValueError(
                "A finite readmit_window requires the full eicu_patient_data table "
                "with hospitaladmitoffset and unitdischargeoffset."
            )
        required = [
            "patientunitstayid", "patienthealthsystemstayid",
            "hospitaladmitoffset", "unitdischargeoffset",
        ]
        missing = set(required) - set(eicu_patient_data.columns)
        if missing:
            raise ValueError(f"eicu_patient_data is missing columns: {sorted(missing)}")

        stays = eicu_patient_data.loc[
            eicu_patient_data["patienthealthsystemstayid"].isin(
                hf_admissions[cols["SUBJECT"]]
            ),
            required,
        ].copy()
        if (
            stays["patientunitstayid"].isna().any()
            or stays["patientunitstayid"].duplicated().any()
        ):
            raise ValueError("eicu_patient_data must have unique, non-null ICU stay IDs")
        for column in ("hospitaladmitoffset", "unitdischargeoffset"):
            stays[column] = pd.to_numeric(stays[column], errors="raise")
            if not np.isfinite(stays[column]).all():
                raise ValueError(f"eicu_patient_data contains missing or invalid {column} offsets")
        if (stays["unitdischargeoffset"] < 0).any():
            raise ValueError("eicu_patient_data contains negative unitdischargeoffset values")

        stays["admit_minutes"] = -stays["hospitaladmitoffset"]
        stays["discharge_minutes"] = stays["admit_minutes"] + stays["unitdischargeoffset"]
        stays = stays.sort_values(
            ["patienthealthsystemstayid", "admit_minutes", "patientunitstayid"]
        )
        stays["next_admit_minutes"] = stays.groupby("patienthealthsystemstayid")[
            "admit_minutes"
        ].shift(-1)
        targets = hf_admissions[[cols["HADM"], cols["SUBJECT"], cols["FLAG"]]].merge(
            stays,
            left_on=cols["HADM"],
            right_on="patientunitstayid",
            how="left",
            validate="one_to_one",
        )
        if targets["patientunitstayid"].isna().any() or not (
            targets[cols["SUBJECT"]] == targets["patienthealthsystemstayid"]
        ).all():
            raise ValueError("ICU stays in admissions do not match eicu_patient_data")
        gap = targets["next_admit_minutes"] - targets["discharge_minutes"]
        overlaps = int((gap < 0).sum())
        if overlaps:
            warnings.warn(
                f"{overlaps} ICU stay(s) have overlapping next stays; these are not "
                "counted as returns.",
                UserWarning,
                stacklevel=2,
            )
        positive = (
            (targets[cols["FLAG"]] != 1)
            & gap.ge(0)
            & gap.le(readmit_window * 24 * 60)
        )
        return dict(zip(targets[cols["HADM"]], positive.astype(int)))
    
    readmit_labels = {}

    hf_admissions = hf_admissions.sort_values(
        [cols["SUBJECT"], cols["ADMIT"]]
    )

    for pid, group in hf_admissions.groupby(cols["SUBJECT"]):

        group = group.reset_index(drop=True)
        n = len(group)

        for i in range(n):

            row = group.iloc[i]

            if row[cols["FLAG"]] == 1:
                readmit_labels[row[cols["HADM"]]] = 0
                continue

            curr_hadm = row[cols["HADM"]]
            has_readmit = 0

            for j in range(i + 1, n):
                if group.iloc[j][cols["HADM"]] != curr_hadm:
                    has_readmit = 1
                    break

            readmit_labels[curr_hadm] = has_readmit

    return readmit_labels



def prepare_temporal_columns(df, cols):

    df[cols["ADMIT"]] = pd.to_datetime(df[cols["ADMIT"]])
    df[cols["DISCH"]] = pd.to_datetime(df[cols["DISCH"]])

    df.sort_values(
        [cols["SUBJECT"], cols["ADMIT"]],
        inplace=True
    )

    return df


def filter_graph_admissions(admissions, encoded_data, cols):

    df = admissions[
        admissions[cols["HADM"]].isin(encoded_data.keys())
    ].copy()

    return df


def prepare_readmission_data(
    ADMISSIONS,
    encoded_data,
    node2id,
    version,
    device,
    readmit_window=np.inf,
    eicu_patient_data=None,
):
    """Prepare labels; finite eICU windows require the full raw patient table."""

    cols = get_column_names(version)

    # keep admissions appearing in graph
    hf_admissions = filter_graph_admissions(
        ADMISSIONS,
        encoded_data,
        cols
    )

    # prepare timestamps
    hf_admissions = prepare_temporal_columns(
        hf_admissions,
        cols
    )

    # compute readmission labels
    readmit_labels = compute_readmission_labels(
        hf_admissions,
        cols,
        readmit_window=readmit_window,
        eicu_patient_data=eicu_patient_data,
    )

    # add time delta feature
    hf_admissions = compute_time_deltas(
        hf_admissions,
        cols
    )

    return {
        "hf_admissions": hf_admissions,
        "readmit_labels": readmit_labels
    }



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

        # Stratification needs >= 2 patients per class; small blocks may have fewer.
        _, class_counts = np.unique(first_labels, return_counts=True)
        if class_counts.min() < 2:
            print(f"Warning: a first-visit class has {class_counts.min()} patient(s); "
                  "falling back to a non-stratified random split.")
            first_labels = None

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



#### Mortality ##### 


def add_mortality_labels(admissions, cols):

    admissions["mortality"] = admissions[cols["FLAG"]]

    return admissions




def prepare_mortality_data(
    ADMISSIONS,
    encoded_data,
    node2id,
    version,
    device
):

    cols = get_column_names(version)

    # keep only admissions present in PHKG
    hf_admissions = filter_graph_admissions(
        ADMISSIONS,
        encoded_data,
        cols
    )

    # add mortality column
    hf_admissions = add_mortality_labels(
        hf_admissions,
        cols
    )

    # build optional mapping
    visit_nodes_all, visit_nodes, node2patient = \
        build_visit_patient_mapping(
            encoded_data,
            node2id,
            hf_admissions,
        )

    return {
        "hf_admissions": hf_admissions,
        "visit_nodes_all": visit_nodes_all,
        "visit_nodes": visit_nodes,
        "node2patient": node2patient,
    }