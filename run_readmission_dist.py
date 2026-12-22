"""Run distributed ICU-return prediction on the eICU HF block data.

Examples (from the repository root):

    python sdtl/run_readmission_dist.py --case 1
    python sdtl/run_readmission_dist.py --case 3 --mode local
    python sdtl/run_readmission_dist.py --case 1 --centralized
    python sdtl/run_readmission_dist.py --case 1 --shuffle-labels   # leakage sanity check

See sdtl/specs/readmission_distributed.md.
"""

import argparse
import sys
from pathlib import Path

SDTL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SDTL_DIR / "src"))

from readmission_dist import Config, load_blocks, run_centralized, run_distributed  # noqa: E402

CASES = {
    "1": "encoded_data_dist_eicu_hf_case1_ward_return.pkl",
    "2": "encoded_data_dist_eicu_hf_case2_ward_return_30d.pkl",
    "3": "encoded_data_dist_eicu_hf_case3_any_later_stay.pkl",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--case", choices=sorted(CASES), help="Block file of case 1, 2 or 3 in sdtl/data")
    src.add_argument("--blocks", type=Path, help="Path to a block pickle from sdtl/data")
    p.add_argument("--name", help="Result folder name (default: block file stem plus mode)")
    p.add_argument("--out", type=Path, default=SDTL_DIR / "results")
    p.add_argument("--mode", choices=["federated", "local"], default="federated",
                   help="local = no aggregation (baseline)")
    p.add_argument("--centralized", action="store_true", help="Run the centralized baseline instead")
    p.add_argument("--central-epochs", type=int, help="Default: rounds * epochs")
    p.add_argument("--clients", type=int, help="Use only the first N client blocks (default: all but last)")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.01, help="Local merge weight of the global model")
    p.add_argument("--beta", type=float, default=0.01, help="Global EMA weight of the new block average")
    p.add_argument("--across", choices=["average", "best"], default="average")
    p.add_argument("--run-part", choices=["full", "encoder_only", "decoder_only"], default="full")
    p.add_argument("--block-part", choices=["full", "encoder_only", "decoder_only"], default="full")
    p.add_argument("--decoder", choices=["TRANSFORMER", "GRU", "LSTM"], default="TRANSFORMER")
    p.add_argument("--non-causal", action="store_true",
                   help="DIAGNOSTIC ONLY: disable the causal mask (Transformer). Predictions then "
                        "see later stays, which leaks the label.")
    p.add_argument("--val-frac", type=float, default=0.125)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle-labels", action="store_true",
                   help="Permute labels (leakage check: test AUROC should be near 0.5)")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()

    path = a.blocks or (SDTL_DIR / "data" / CASES[a.case])
    cfg = Config(
        decoder_type=a.decoder, causal=not a.non_causal, lr=a.lr, rounds=a.rounds, runs=a.runs, epochs=a.epochs,
        gamma=a.gamma, beta=a.beta, across=a.across, run_part=a.run_part,
        block_part=a.block_part, val_frac=a.val_frac, seed=a.seed, mode=a.mode,
        shuffle_labels=a.shuffle_labels, device=a.device,
    )
    tag = "centralized" if a.centralized else a.mode
    name = a.name or f"{path.stem.replace('encoded_data_dist_eicu_hf_', '')}_{tag}" + (
        "_shuffled" if a.shuffle_labels else "") + ("_noncausal" if a.non_causal else "")
    out_dir = a.out / name
    blocks = load_blocks(path)
    print(f"Blocks: {path.name} ({len(blocks)} blocks) -> {out_dir}")

    if a.centralized:
        result = run_centralized(blocks, cfg, out_dir, a.clients, a.central_epochs)
        print("\nCentralized baseline (mean over runs):")
        print(result["frame"].groupby("split")[["auroc", "auprc", "prevalence"]].mean().round(4).to_string())
        return

    summary = run_distributed(blocks, cfg, out_dir, a.clients)
    print(f"\nSelected round (validation AUPRC): {summary['selected_round'] + 1}")
    print("Pooled client test:", summary["pooled_client_test"])
    if summary["heldout_test"]:
        h = summary["heldout_test"]
        print(f"Held-out block test: AUROC {h['auroc']:.4f}  AUPRC {h['auprc']:.4f}  "
              f"prevalence {h['prevalence']:.3f}  n={int(h['n_labeled'])}")
    print(f"Results in {out_dir}")


if __name__ == "__main__":
    main()
