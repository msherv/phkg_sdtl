import pandas as pd
import numpy as np
import pickle
import torch

try :
    from .utils import build_phkg_with_codes
except:
    from utils import build_phkg_with_codes



def prepare_readmission_data(
    ADMISSIONS,
    encoded_data,
    node2id,
    version,
    device,
    readmit_window=90
):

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
        readmit_window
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

def compute_readmission_labels(
    hf_admissions,
    cols,
    readmit_window=90
):

    readmit_labels = {}

    for pid, group in hf_admissions.groupby(cols["SUBJECT"]):

        group = group.reset_index(drop=True)

        for i, row in group.iterrows():

            # death during admission → cannot readmit
            if row[cols["FLAG"]] == 1:
                readmit_labels[row[cols["HADM"]]] = 0
                continue

            next_adm_time = (
                group.loc[i+1, cols["ADMIT"]]
                if i+1 < len(group)
                else None
            )

            if next_adm_time is not None:

                delta_days = (
                    next_adm_time - row[cols["DISCH"]]
                ).days

                readmit_labels[row[cols["HADM"]]] = (
                    1 if 0 < delta_days <= readmit_window else 0
                )

            else:

                readmit_labels[row[cols["HADM"]]] = 0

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
            cols,
            device
        )

    return {
        "hf_admissions": hf_admissions,
        "visit_nodes_all": visit_nodes_all,
        "visit_nodes": visit_nodes,
        "node2patient": node2patient,
    }


def get_column_names(upper):

    if upper:
        return {
            "HADM": "HADM_ID",
            "SUBJECT": "SUBJECT_ID",
            "ADMIT": "ADMITTIME",
            "DISCH": "DISCHTIME",
            "FLAG": "HOSPITAL_EXPIRE_FLAG",
        }

    return {
        "HADM": "hadm_id",
        "SUBJECT": "subject_id",
        "ADMIT": "admittime",
        "DISCH": "dischtime",
        "FLAG": "hospital_expire_flag",
    }


def build_visit_patient_mapping(encoded_data, node2id, admissions, cols, device):

    visit_nodes = []
    patient_ids = []
    node2patient = {}

    for vid in encoded_data.keys():

        node_idx = node2id[vid]

        patient_id = admissions.loc[
            admissions[cols["HADM"]] == vid,
            cols["SUBJECT"]
        ].values[0]

        node2patient[node_idx] = patient_id

        visit_nodes.append(node_idx)
        patient_ids.append(patient_id)

    visit_nodes = torch.tensor(visit_nodes, device=device)

    unique_patients = sorted(set(patient_ids))

    print("Number of unique patients:", len(unique_patients))

    return visit_nodes, patient_ids, node2patient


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

def compute_time_deltas(hf_admissions, cols):

    hf_admissions[cols["ADMIT"]] = pd.to_datetime(hf_admissions[cols["ADMIT"]])
    hf_admissions[cols["DISCH"]] = pd.to_datetime(hf_admissions[cols["DISCH"]])

    hf_admissions.sort_values([cols["SUBJECT"], cols["ADMIT"]], inplace=True)

    hf_admissions["time_delta_days"] = 0.0

    for pid, group in hf_admissions.groupby(cols["SUBJECT"]):

        for i in range(1, len(group)):

            prev_disch = group.iloc[i - 1][cols["DISCH"]]
            curr_admit = group.iloc[i][cols["ADMIT"]]

            delta_days = (curr_admit - prev_disch).days

            hf_admissions.loc[group.index[i], "time_delta_days"] = max(delta_days, 0)

    return hf_admissions


def compute_future_hf_labels(
    hf_admissions,
    encoded_data,
    code_set,
    cols,
    window_days=365,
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

                    delta = (
                        future_row[cols["ADMIT"]] - row[cols["DISCH"]]
                    ).days

                    if delta > window_days:
                        break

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

def prepare_dataset(version,admissions, encoded_data,data, node2id, device):

    if 'full' in version:
        upper = True
    else:
        upper = False

    cols = get_column_names(upper)

    visit_nodes, patient_ids, node2patient = build_visit_patient_mapping(
        encoded_data,
        node2id,
        admissions,
        cols,
        device,
    )

    diag_codes, code2idx = extract_diag_codes(encoded_data)

    hf_admissions = filter_admissions(admissions, encoded_data, cols)

    hf_admissions = compute_time_deltas(hf_admissions, cols)

    future_labels = compute_future_hf_labels(
        hf_admissions,
        encoded_data,
        set(code2idx.keys()),
        cols,
    )

    hf_admissions["future_hf_365d"] = hf_admissions[cols["HADM"]].map(future_labels)

    return {
        "graph": data,
        "node2id": node2id,
        "visit_nodes": visit_nodes,
        "node2patient": node2patient,
        "hf_admissions": hf_admissions,
        "diag_codes": diag_codes,
        "code2idx": code2idx,
    }