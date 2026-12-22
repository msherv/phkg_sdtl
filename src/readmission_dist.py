"""Distributed ICU-return (readmission) prediction for the eICU HF blocks.

Implements ``sdtl/specs/readmission_distributed.md`` on top of the code in
``sdtl/src``. It supports the three label cases produced by ``sdtl/data`` (the
label rule lives in the block pickle, so this module is case independent).

Leakage guarantees, each covered by ``sdtl/tests/run_checks.py``:

* The prediction for ICU stay t uses only stays <= t of the same hospitalization:
  causal decoder (causal Transformer, or unidirectional GRU/LSTM) and a
  single-layer encoder, so a stay's embedding is built from its own codes only.
* The time feature of stay t is the gap *before* t (previous discharge to this
  admission), never the gap after it (which defines the label). ``gap_days`` and
  ``label`` from the block admissions are never used as inputs.
* Blocks and train/validation/test splits are by patient. Model selection uses
  validation data only.
* Stays excluded from the label (``unlabeled_stay_ids``) stay in the sequence so
  later stays can use them, but are ignored by the loss and the metrics.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import pickle
import random
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

try:  # imported as a module from sdtl/src, or as a package
    from utils import build_phkg_with_codes
    from seq_gnn import SequentialPredictor
    from utils_dist import (
        average_states, compute_average_of_block_models, ema_merge_local_global,
        ema_update, get_best_block_model,
    )
except ImportError:  # pragma: no cover
    from .utils import build_phkg_with_codes
    from .seq_gnn import SequentialPredictor
    from .utils_dist import (
        average_states, compute_average_of_block_models, ema_merge_local_global,
        ema_update, get_best_block_model,
    )

NUM_EDGE_TYPES = 4  # med, lab, proc, diag; fixed so every client has the same shapes
SECONDS_PER_DAY = 86400.0
DECODERS = ("TRANSFORMER", "GRU", "LSTM")


@dataclass
class Config:
    emb_dim: int = 30
    feature_scale: float = 0.01
    encoder_layers: int = 1
    encoder_hidden: int = 512
    encoder_out: int = 256
    decoder_type: str = "TRANSFORMER"
    causal: bool = True            # False is a leakage DIAGNOSTIC only (Transformer)
    decoder_hidden: int = 128
    decoder_layers: int = 2
    nhead: int = 4
    dropout: float = 0.2
    time_feature_dim: int = 32
    lr: float = 1e-4
    pos_weight: float = 1.0
    rounds: int = 5
    runs: int = 5
    epochs: int = 1
    gamma: float = 0.01
    beta: float = 0.01
    run_part: str = "full"
    block_part: str = "full"
    across: str = "average"        # "average" or "best"
    val_frac: float = 0.125
    seed: int = 42
    mode: str = "federated"        # "federated" or "local"
    shuffle_labels: bool = False
    device: str = "cpu"
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        if self.encoder_layers != 1:
            raise ValueError(
                "encoder_layers must be 1: with more layers a stay's embedding "
                "would receive messages through shared code nodes from other "
                "stays of the same patient, including later ones."
            )
        if self.decoder_type.upper() not in DECODERS:
            raise ValueError(
                f"decoder_type must be one of {DECODERS}; other decoders are "
                "not causal over stays."
            )
        if not self.causal and self.decoder_type.upper() != "TRANSFORMER":
            raise ValueError("causal=False is only defined for the Transformer decoder")
        if self.across not in ("average", "best"):
            raise ValueError("across must be 'average' or 'best'")
        if self.mode not in ("federated", "local"):
            raise ValueError("mode must be 'federated' or 'local'")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_blocks(path: Path | str) -> dict:
    with open(path, "rb") as stream:
        blocks = pickle.load(stream)
    return {int(k): v for k, v in sorted(blocks.items())}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def code_feature(key: str, dim: int, scale: float, seed: int) -> np.ndarray:
    """Fixed feature for a code, identical in every block and every run.

    Uses crc32 (stable across processes), not Python's randomized ``hash``.
    """
    rng = np.random.default_rng([seed, zlib.crc32(key.encode("utf-8"))])
    return (rng.standard_normal(dim) * scale).astype(np.float32)


def build_graph(encoded_data: dict, cfg: Config):
    """Bidirectional graph; visit nodes get zeros, code nodes get fixed features."""
    with contextlib.redirect_stdout(io.StringIO()):
        data, node2id = build_phkg_with_codes(
            encoded_data, emb_dim=cfg.emb_dim, make_bidirectional=True,
        )
    x = torch.zeros(data.num_nodes, cfg.emb_dim)
    for key, idx in node2id.items():
        if isinstance(key, str):
            x[idx] = torch.from_numpy(
                code_feature(key, cfg.emb_dim, cfg.feature_scale, cfg.seed)
            )
    data.x = x
    return data, node2id


def previous_gap_days(admissions: pd.DataFrame) -> pd.Series:
    """Gap before each stay: previous discharge -> this admission, in days.

    0 for the first stay of a hospitalization and for overlapping stays. This is
    known when the stay starts. It is *not* ``gap_days`` (the gap to the next
    stay), which defines the label.
    """
    ordered = admissions.sort_values(["subject_id", "admittime", "hadm_id"])
    previous_discharge = ordered.groupby("subject_id")["dischtime"].shift(1)
    gap = (ordered["admittime"] - previous_discharge).dt.total_seconds() / SECONDS_PER_DAY
    return gap.fillna(0.0).clip(lower=0.0).reindex(admissions.index)


def split_patients(block: dict, val_frac: float, seed: int, all_test: bool = False):
    """Patient-level train/validation/test partition of one block."""
    if all_test:
        return [], [], sorted(block["patients"])
    test = sorted(block["test_patients"])
    rest = np.array(sorted(block["train_patients"]))
    np.random.default_rng(seed).shuffle(rest)
    n_val = int(round(len(rest) * val_frac)) if len(rest) > 1 else 0
    return sorted(rest[n_val:].tolist()), sorted(rest[:n_val].tolist()), test


def build_tensors(block: dict, node2id: dict, cfg: Config, all_test: bool = False,
                  seed_offset: int = 0) -> dict:
    """Per-split tensors; one sequence per hospitalization, stays in time order."""
    adm = block["admissions"].copy()
    adm["delta_days"] = previous_gap_days(adm)
    adm = adm.sort_values(["subject_id", "admittime", "hadm_id"])

    patient_of_hosp = adm.groupby("subject_id")["patient_id"].nunique()
    if (patient_of_hosp != 1).any():
        raise ValueError("A hospitalization belongs to more than one patient")

    labels = {int(k): int(v) for k, v in block["labels"].items()}
    if cfg.shuffle_labels:  # leakage sanity check: labels carry no signal
        keys = sorted(labels)
        values = [labels[k] for k in keys]
        np.random.default_rng(cfg.seed + seed_offset).shuffle(values)
        labels = dict(zip(keys, values))

    train_p, val_p, test_p = split_patients(
        block, cfg.val_frac, cfg.seed + seed_offset, all_test
    )
    parts = {"train": train_p, "val": val_p, "test": test_p}
    groups = {sid: g for sid, g in adm.groupby("subject_id", sort=True)}
    max_len = max((len(g) for g in groups.values()), default=1)

    tensors = {"max_len": max_len}
    for name, patients in parts.items():
        patient_set = set(patients)
        sids = [s for s, g in groups.items() if g["patient_id"].iloc[0] in patient_set]
        n = len(sids)
        nodes = torch.zeros(n, max_len, dtype=torch.long)
        deltas = torch.zeros(n, max_len)
        seq_mask = torch.zeros(n, max_len, dtype=torch.bool)
        y = torch.zeros(n, max_len)
        label_mask = torch.zeros(n, max_len, dtype=torch.bool)
        stay_ids = torch.full((n, max_len), -1, dtype=torch.long)
        for i, sid in enumerate(sids):
            g = groups[sid]
            length = len(g)
            hadm = g["hadm_id"].astype(int).tolist()
            nodes[i, :length] = torch.tensor([node2id[h] for h in hadm])
            deltas[i, :length] = torch.tensor(g["delta_days"].to_numpy(), dtype=torch.float32)
            seq_mask[i, :length] = True
            stay_ids[i, :length] = torch.tensor(hadm)
            for j, h in enumerate(hadm):
                if h in labels:
                    y[i, j] = float(labels[h])
                    label_mask[i, j] = True
        tensors[name] = {
            "nodes": nodes, "time_deltas": deltas, "seq_mask": seq_mask,
            "labels": y, "label_mask": label_mask, "stay_ids": stay_ids,
            "patients": patients,
        }
    return tensors


def pad_split(split: dict, length: int) -> dict:
    out = {}
    for key, value in split.items():
        if not torch.is_tensor(value):
            out[key] = value
            continue
        pad = length - value.shape[1]
        fill = -1 if key == "stay_ids" else 0
        out[key] = torch.nn.functional.pad(value, (0, pad), value=fill) if pad else value
    return out


def concat_splits(splits: list[dict]) -> dict:
    length = max(s["nodes"].shape[1] for s in splits)
    padded = [pad_split(s, length) for s in splits]
    out = {k: torch.cat([p[k] for p in padded]) for k in padded[0] if torch.is_tensor(padded[0][k])}
    out["patients"] = [p for s in splits for p in s["patients"]]
    return out


# ----------------------------------------------------------------------------
# Model, training, evaluation
# ----------------------------------------------------------------------------
def make_model(cfg: Config, seq_len: int) -> SequentialPredictor:
    with contextlib.redirect_stdout(io.StringIO()):  # decoder prints on creation
        model = SequentialPredictor(
            node_in_dim=cfg.emb_dim, encoder_hidden=cfg.encoder_hidden,
            encoder_out=cfg.encoder_out, encoder_layers=cfg.encoder_layers,
            conv_type="GIN", decoder_type=cfg.decoder_type,
            decoder_hidden=cfg.decoder_hidden, decoder_layers=cfg.decoder_layers,
            seq_len=seq_len, num_classes=1, nhead=cfg.nhead, dropout=cfg.dropout,
            time_feature_dim=cfg.time_feature_dim, num_edge_types=NUM_EDGE_TYPES,
        )
    model.decoder.causal = cfg.causal
    return model


def forward(model, data, split: dict, device) -> torch.Tensor:
    return model(
        data.x.to(device), data.edge_index.to(device),
        split["nodes"].to(device), split["seq_mask"].to(device),
        time_deltas=split["time_deltas"].to(device),
        edge_type=data.edge_type.to(device),
    )


def metrics(logits: torch.Tensor, split: dict) -> dict:
    """AUROC/AUPRC on labeled stays only; NaN when a class is missing."""
    mask = split["label_mask"].to(logits.device)
    y = split["labels"].to(logits.device)[mask].cpu().numpy()
    p = torch.sigmoid(logits[mask]).cpu().numpy()
    n = int(len(y))
    out = {"n_labeled": n, "prevalence": float(y.mean()) if n else float("nan"),
           "auroc": float("nan"), "auprc": float("nan")}
    if n and 0 < y.sum() < n:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
    return out


@torch.no_grad()
def evaluate(model, data, split: dict, device) -> dict:
    if split["nodes"].shape[0] == 0:
        return {"n_labeled": 0, "prevalence": float("nan"),
                "auroc": float("nan"), "auprc": float("nan")}
    model.eval()
    return metrics(forward(model, data, split, device), split)


def train_local(model, data, train: dict, val: dict, cfg: Config, device) -> tuple[dict, list]:
    """Full-batch training; the loss uses labeled stays only.

    Returns the state with the best validation AUPRC (the last state when the
    validation split has a single class) and the per-epoch history.
    """
    model = model.to(device)
    criterion = torch.nn.BCEWithLogitsLoss(
        reduction="none", pos_weight=torch.tensor(cfg.pos_weight, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    label_mask = train["label_mask"].to(device).float()
    y = train["labels"].to(device)
    best_state, best_score, history = None, -1.0, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = forward(model, data, train, device)
        loss = (criterion(logits, y) * label_mask).sum() / label_mask.sum().clamp(min=1.0)
        loss.backward()
        optimizer.step()
        val_metrics = evaluate(model, data, val, device)
        history.append({"epoch": epoch, "loss": float(loss.item()), **{f"val_{k}": v for k, v in val_metrics.items()}})
        score = val_metrics["auprc"]
        if best_state is None or (not np.isnan(score) and score >= best_score):
            best_state = copy.deepcopy(model.state_dict())
            best_score = score if not np.isnan(score) else best_score
    return best_state, history


# ----------------------------------------------------------------------------
# Distributed protocol
# ----------------------------------------------------------------------------
def prepare_block(block: dict, cfg: Config, index: int, all_test: bool = False) -> dict:
    data, node2id = build_graph(block["encoded_data"], cfg)
    tensors = build_tensors(block, node2id, cfg, all_test=all_test, seed_offset=index)
    return {"index": index, "data": data, "node2id": node2id, "tensors": tensors}


def _row(**kw) -> dict:
    return kw


def run_distributed(blocks: dict, cfg: Config, out_dir: Path, num_clients: int | None = None,
                    log=print) -> dict:
    """Federated (or local-only) training over blocks; returns the summary."""
    cfg.validate()
    device = torch.device(cfg.device)
    out_dir = Path(out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    indices = sorted(blocks)
    if len(indices) < 2:
        raise ValueError("Need at least two blocks (clients plus a held-out block)")
    holdout_idx = indices[-1]
    client_idx = indices[:-1][:num_clients] if num_clients else indices[:-1]

    log(f"Clients: {client_idx} | held-out block: {holdout_idx} | mode: {cfg.mode}")
    clients = {i: prepare_block(blocks[i], cfg, i) for i in client_idx}
    holdout = prepare_block(blocks[holdout_idx], cfg, holdout_idx, all_test=True)
    seq_len = max([c["tensors"]["max_len"] for c in clients.values()] + [holdout["tensors"]["max_len"]])
    for c in list(clients.values()) + [holdout]:  # one decoder shape everywhere
        for part in ("train", "val", "test"):
            c["tensors"][part] = pad_split(c["tensors"][part], seq_len)

    round_rows, run_rows, global_rows = [], [], []
    global_state = None
    best_paths = {i: ckpt_dir / f"best_model_block_{i}.pt" for i in client_idx}
    global_val = {}

    for rnd in range(cfg.rounds):
        log(f"\n=== Round {rnd + 1}/{cfg.rounds} ===")
        val_auprc = []
        for i, c in clients.items():
            run_states = []
            for k in range(cfg.runs):
                seed_everything(cfg.seed + 1000 * rnd + 100 * i + k)
                model = make_model(cfg, seq_len)
                run_path = ckpt_dir / f"block{i}_run{k}.pt"
                if rnd > 0:
                    model.load_state_dict(torch.load(run_path, map_location="cpu"))
                    if global_state is not None and cfg.mode == "federated":
                        merged = ema_merge_local_global(
                            model.state_dict(), global_state, gamma=cfg.gamma,
                            part=cfg.block_part,
                        )
                        model.load_state_dict(merged, strict=True)
                state, _ = train_local(model, c["data"], c["tensors"]["train"],
                                       c["tensors"]["val"], cfg, device)
                torch.save(state, run_path)
                model.load_state_dict(state)
                run_states.append(state)
                for part in ("val", "test"):
                    run_rows.append(_row(round=rnd, block=i, run=k, split=part,
                                         **evaluate(model, c["data"], c["tensors"][part], device)))
            client_state = average_states(run_states, part=cfg.run_part)
            model = make_model(cfg, seq_len)
            model.load_state_dict(client_state)
            client_metrics = {}
            for part in ("val", "test"):
                m = evaluate(model, c["data"], c["tensors"][part], device)
                client_metrics[part] = m
                round_rows.append(_row(round=rnd, block=i, model="client_avg", split=part, **m))
            val_auprc.append(0.0 if np.isnan(client_metrics["val"]["auprc"]) else client_metrics["val"]["auprc"])
            torch.save({"model_state": client_state,
                        "config": {"round": rnd, "block": i, "decoder": cfg.decoder_type,
                                   "emb_dim": cfg.emb_dim,
                                   "val_auprc": client_metrics["val"]["auprc"],
                                   "test_auprc": client_metrics["test"]["auprc"]}},
                       best_paths[i])
            log(f"  block {i}: val AUPRC {client_metrics['val']['auprc']:.4f} | "
                f"test AUROC {client_metrics['test']['auroc']:.4f} AUPRC {client_metrics['test']['auprc']:.4f} "
                f"(prevalence {client_metrics['test']['prevalence']:.3f})")

        if cfg.mode == "federated":
            paths = [best_paths[i] for i in client_idx]
            if cfg.across == "average":
                new_state = compute_average_of_block_models(paths, part=cfg.block_part)
                global_state = ema_update(global_state, new_state, beta=cfg.beta, part=cfg.block_part)
            else:
                best = get_best_block_model([str(p) for p in paths], val_auprc, part=cfg.block_part)
                global_state = best if best is not None else global_state
            torch.save(global_state, ckpt_dir / f"global_round{rnd}.pt")
            model = make_model(cfg, seq_len)
            model.load_state_dict(global_state)
            vals = []
            for i, c in clients.items():
                for part in ("val", "test"):
                    m = evaluate(model, c["data"], c["tensors"][part], device)
                    global_rows.append(_row(round=rnd, block=i, model="global", split=part, **m))
                    if part == "val":
                        vals.append(m["auprc"])
            m = evaluate(model, holdout["data"], holdout["tensors"]["test"], device)
            global_rows.append(_row(round=rnd, block=holdout_idx, model="global", split="heldout", **m))
            global_val[rnd] = float(np.nanmean(vals)) if not all(np.isnan(vals)) else float("nan")
            log(f"  global: mean client val AUPRC {global_val[rnd]:.4f} | held-out block {holdout_idx}: "
                f"AUROC {m['auroc']:.4f} AUPRC {m['auprc']:.4f} (prevalence {m['prevalence']:.3f})")

    # Select the round on validation data only.
    if cfg.mode == "federated":
        scores = {r: (-1.0 if np.isnan(v) else v) for r, v in global_val.items()}
        selected_model, rows = "global", global_rows
    else:
        per_round = pd.DataFrame(round_rows)
        v = per_round[per_round["split"] == "val"].groupby("round")["auprc"].mean()
        scores = {int(r): (-1.0 if np.isnan(s) else float(s)) for r, s in v.items()}
        selected_model, rows = "client_avg", round_rows
    selected_round = max(scores, key=scores.get)
    frame = pd.DataFrame(rows)
    selected = frame[(frame["round"] == selected_round)]
    pooled = _pooled_test(selected, selected_model, clients, cfg, device, ckpt_dir, global_state, seq_len, selected_round)

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(round_rows).to_csv(out_dir / "rounds.csv", index=False)
    pd.DataFrame(run_rows).to_csv(out_dir / "runs.csv", index=False)
    pd.DataFrame(global_rows).to_csv(out_dir / "global_eval.csv", index=False)
    if cfg.mode == "federated":
        torch.save(torch.load(ckpt_dir / f"global_round{selected_round}.pt", map_location="cpu"),
                   ckpt_dir / "global.pt")
    summary = {
        "selected_round": int(selected_round), "selection": "validation AUPRC",
        "model": selected_model, "pooled_client_test": pooled,
        "heldout_test": _heldout(selected) if cfg.mode == "federated" else None,
        "per_client_test": selected[(selected["split"] == "test") & (selected["model"] == selected_model)]
                           .drop(columns=["model"]).to_dict("records"),
    }
    with open(out_dir / "summary.json", "w") as stream:
        json.dump({"config": {k: v for k, v in cfg.__dict__.items() if k != "extra"}, **summary},
                  stream, indent=2, default=float)
    return summary


def _heldout(selected: pd.DataFrame):
    row = selected[selected["split"] == "heldout"]
    return None if row.empty else row.iloc[0].drop(["model"]).to_dict()


@torch.no_grad()
def _pooled_test(selected, selected_model, clients, cfg, device, ckpt_dir, global_state, seq_len, rnd):
    """Pooled AUROC/AUPRC over all client test splits for the selected round."""
    if selected_model == "global":
        states = {i: torch.load(ckpt_dir / f"global_round{rnd}.pt", map_location="cpu") for i in clients}
    else:
        states = {i: None for i in clients}  # client models: use the per-block row instead
        rows = selected[(selected["split"] == "test") & (selected["model"] == "client_avg")]
        return {"note": "see per_client_test", "mean_auprc": float(rows["auprc"].mean()),
                "mean_auroc": float(rows["auroc"].mean())}
    model = make_model(cfg, seq_len)
    model.load_state_dict(states[next(iter(clients))])
    model.eval()
    probs, ys = [], []
    for c in clients.values():
        split = c["tensors"]["test"]
        if split["nodes"].shape[0] == 0:
            continue
        logits = forward(model, c["data"], split, device)
        mask = split["label_mask"].to(device)
        probs.append(torch.sigmoid(logits[mask]).cpu().numpy())
        ys.append(split["labels"].to(device)[mask].cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(probs)
    ok = 0 < y.sum() < len(y)
    return {"n_labeled": int(len(y)), "prevalence": float(y.mean()),
            "auroc": float(roc_auc_score(y, p)) if ok else float("nan"),
            "auprc": float(average_precision_score(y, p)) if ok else float("nan")}


# ----------------------------------------------------------------------------
# Centralized baseline
# ----------------------------------------------------------------------------
def run_centralized(blocks: dict, cfg: Config, out_dir: Path, num_clients: int | None = None,
                    central_epochs: int | None = None, log=print) -> dict:
    """Train on the pooled client training data; evaluate like the federated run."""
    cfg.validate()
    device = torch.device(cfg.device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    indices = sorted(blocks)
    holdout_idx = indices[-1]
    client_idx = indices[:-1][:num_clients] if num_clients else indices[:-1]

    encoded = {}
    for i in client_idx:
        encoded.update(blocks[i]["encoded_data"])
    data, node2id = build_graph(encoded, cfg)
    per_block = {i: build_tensors(blocks[i], node2id, cfg, seed_offset=i) for i in client_idx}
    seq_len = max(t["max_len"] for t in per_block.values())
    train = concat_splits([t["train"] for t in per_block.values()])
    val = concat_splits([t["val"] for t in per_block.values()])
    tests = {i: pad_split(t["test"], seq_len) for i, t in per_block.items()}
    held = prepare_block(blocks[holdout_idx], cfg, holdout_idx, all_test=True)
    held_test = pad_split(held["tensors"]["test"], seq_len)
    train, val = pad_split(train, seq_len), pad_split(val, seq_len)

    epochs = central_epochs or cfg.rounds * cfg.epochs
    run_cfg = copy.deepcopy(cfg)
    run_cfg.epochs = epochs
    log(f"Centralized: {train['nodes'].shape[0]} training sequences, {epochs} epochs, {cfg.runs} runs")
    rows = []
    for k in range(cfg.runs):
        seed_everything(cfg.seed + k)
        model = make_model(cfg, seq_len)
        state, _ = train_local(model, data, train, val, run_cfg, device)
        model.load_state_dict(state)
        for i, t in tests.items():
            rows.append(_row(run=k, block=i, split="test", **evaluate(model, data, t, device)))
        rows.append(_row(run=k, block=holdout_idx, split="heldout",
                         **evaluate(model, held["data"], held_test, device)))
        rows.append(_row(run=k, block=-1, split="val", **evaluate(model, data, val, device)))
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "baseline_centralized.csv", index=False)
    summary = frame.groupby(["split"])[["auroc", "auprc"]].agg(["mean", "std"]).to_dict()
    with open(out_dir / "baseline_centralized.json", "w") as stream:
        json.dump({"epochs": epochs, "runs": cfg.runs,
                   "summary": {f"{a}_{b}": v for (a, b), v in summary.items()}}, stream, indent=2, default=str)
    return {"frame": frame, "summary": summary}
