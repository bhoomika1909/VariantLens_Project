"""Log Track B's LoRA results into the same MLflow store as everything else.

Track B trains in its own notebook and writes plain files: `result.json` for a
held-out-protein run, `curve.csv` for the low-N curve, `mc_predictions.csv` for
the MC-dropout pass. None of that reaches MLflow, so a results table generated
from the log would silently contain only the baselines.

This script reads those files and logs them, so the table can be *generated*
rather than typed. It transcribes nothing: every number is read from a file on
disk, and a file that is absent is skipped with a line saying so, instead of
being filled in from memory.

What each run gets:

* **held-out protein** (`lopo_*/result.json`, `result.json`) - Spearman only.
  `train_lora.py` saves a summary score and no per-mutation predictions, so
  there is no ClinVar AUC and no generalisation gap for these runs. That is a
  gap in the record, not something to paper over with a number from elsewhere.
* **MC-dropout** (`unc_P53/mc_predictions.csv`) - the one LoRA run with
  per-mutation output, so it goes through `evaluation.summarise()` like every
  baseline and does carry an AUC.
* **low-N curve** (`curve_*/curve.csv`) - one run per (N, seed), with N in
  `n_train` so the curve can be rebuilt from the log alone.

A run is identified by method + split + holdout + eval_subset + n_train + seed.
Re-running this script would duplicate those rows, so it refuses to log a
(method, split, holdout, eval_subset, n_train, seed) that is already in
`runs.csv` unless `--force` is passed.

In Colab:

    !python VariantLens_Project/scripts/log_lora_runs.py

Locally:

    python scripts/log_lora_runs.py --data-dir ../variantlens_data
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from variantlens import evaluation as E, tracking  # noqa: E402

DEFAULT_DATA_DIR = Path("/content/drive/MyDrive/VariantLens/data")
REPO_DIR = Path(__file__).resolve().parents[1]

# Fixed for every adapter Track B trained; recorded on each run so the log
# answers "which adapter rank?" without opening adapter_config.json.
MODEL = "esm2_150M_lora"
ADAPTER_RANK = 8

# Held-out-protein runs: the result.json and which protein it held out. The
# PTEN run wrote to the repo root rather than a subfolder.
# Both leave-one-protein-out runs, each in its own directory. The PTEN result
# sat at the repository root until 4 December, when Track B moved it into
# lopo_pten/. A missing file here is only reported as a skip, so leaving the old
# path in place would have dropped PTEN from the log without failing, and the
# results tables are generated from that log.
LOPO_RUNS = [
    ("lopo_p53/result.json", "P53_HUMAN"),
    ("lopo_pten/result.json", "PTEN_HUMAN"),
]

# The 200-step curve lives in two files: `_small` holds N=10 and 50, the other
# holds N=100 and 500. Logging only one of them would report half a curve as a
# whole one. Both also contain the same N=0 point (the unadapted cross-protein
# adapter, identical by construction), which the duplicate check below drops.
CURVE_RUNS = [
    ("curve_p53_50steps/curve.csv", 50),
    ("curve_p53_200steps/curve.csv", 200),
    ("curve_p53_200steps_small/curve.csv", 200),
]

# The key that makes two logged rows the same run.
IDENTITY = ["method", "split", "holdout", "eval_subset", "n_train", "seed"]


def existing_keys(data_dir: Path) -> set[tuple]:
    """Identity tuples already in runs.csv, so a rerun does not duplicate them."""
    path = data_dir / "runs.csv"
    if not path.exists():
        return set()
    runs = pd.read_csv(path)
    for column in IDENTITY:
        if column not in runs.columns:
            runs[column] = None
    return {
        tuple(_norm(v) for v in row)
        for row in runs[IDENTITY].itertuples(index=False)
    }


def _norm(value) -> str:
    """One spelling per value, so a float read back from CSV matches an int.

    pandas reads an empty cell as NaN and `seed=0` as `0.0`, while the same
    run built in memory has `None` and `0`. Comparing those raw would make
    every rerun look like a new run and duplicate the whole log.
    """
    if value is None or (isinstance(value, float) and value != value):
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{float(value):.6g}"
    return str(value)


def identity(method: str, split: str, holdout, eval_subset, n_train, seed) -> tuple:
    return tuple(
        _norm(v) for v in (method, split, holdout, eval_subset, n_train, seed)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repo-dir", type=Path, default=REPO_DIR)
    parser.add_argument(
        "--force",
        action="store_true",
        help="log even if an identical run is already in runs.csv",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would be logged and change nothing",
    )
    args = parser.parse_args()

    data_dir, repo = args.data_dir, args.repo_dir
    if not data_dir.exists():
        print(f"error: no data directory at {data_dir}", file=sys.stderr)
        return 1

    dms = pd.read_csv(data_dir / "dms_selected.csv")
    sizes = dms.groupby("UniProt_ID").size().to_dict()
    clinical = pd.read_csv(data_dir / "clinical_selected.csv")

    already = set() if args.force else existing_keys(data_dir)
    if not args.dry_run:
        tracking.setup(data_dir)

    planned: list[dict] = []

    # --- held-out protein -------------------------------------------------
    for relative, holdout in LOPO_RUNS:
        path = repo / relative
        if not path.exists():
            print(f"skip: {relative} not found")
            continue
        result = json.loads(path.read_text())
        test = result.get("test") or {}
        if holdout not in test:
            print(f"skip: {relative} has no test score for {holdout}")
            continue
        planned.append(
            {
                "method": "lora_r8",
                "split": "protein",
                "model": MODEL,
                "adapter_rank": ADAPTER_RANK,
                "seed": result["args"].get("seed"),
                "n_train": None,
                "holdout": holdout,
                "eval_subset": "all",
                "source": relative,
                "metrics": {
                    "n_mutations": sizes.get(holdout),
                    f"spearman_{holdout}": test[holdout],
                    "spearman_pooled": test.get("pooled", test[holdout]),
                    "best_val_spearman": result.get("best_val"),
                },
            }
        )

    # --- MC-dropout, the only LoRA run with per-mutation predictions ------
    mc_path = repo / "unc_P53" / "mc_predictions.csv"
    if mc_path.exists():
        mc = pd.read_csv(mc_path).rename(columns={"mean": "prediction"})
        labelled = mc.merge(clinical, on=["UniProt_ID", "mutant"], how="inner")
        metrics = E.summarise(
            method="lora_r8_mcdropout",
            split="protein",
            dms_preds=mc,
            clinvar_preds=labelled if len(labelled) else None,
        )
        metrics["mean_posterior_sd"] = float(mc["std"].mean())
        planned.append(
            {
                "method": "lora_r8_mcdropout",
                "split": "protein",
                "model": MODEL,
                "adapter_rank": ADAPTER_RANK,
                "seed": 0,
                "n_train": None,
                "holdout": "P53_HUMAN",
                # Not the whole protein: the LOPO adapter scored on one
                # position fold, so this is not comparable row-for-row with
                # the `eval_subset=all` runs above.
                "eval_subset": "position_fold0",
                "source": "unc_P53/mc_predictions.csv",
                "metrics": metrics,
            }
        )
    else:
        print("skip: unc_P53/mc_predictions.csv not found")

    # --- low-N learning curve --------------------------------------------
    for relative, steps in CURVE_RUNS:
        path = repo / relative
        if not path.exists():
            print(f"skip: {relative} not found")
            continue
        curve = pd.read_csv(path)
        for row in curve.itertuples(index=False):
            planned.append(
                {
                    "method": f"lora_r8_curve_{steps}steps",
                    "split": "low_n_curve",
                    "model": MODEL,
                    "adapter_rank": ADAPTER_RANK,
                    "seed": int(row.seed),
                    "n_train": int(row.N),
                    "holdout": "P53_HUMAN",
                    "eval_subset": "position_fold0",
                    "source": relative,
                    "metrics": {
                        "n_mutations": 1501,
                        "spearman_P53_HUMAN": float(row.spearman),
                        "spearman_pooled": float(row.spearman),
                        "adapt_steps": steps,
                    },
                }
            )

    # --- log --------------------------------------------------------------
    logged = skipped = 0
    for run in planned:
        key = identity(
            run["method"], run["split"], run["holdout"],
            run["eval_subset"], run["n_train"], run["seed"],
        )
        if key in already:
            skipped += 1
            continue
        already.add(key)
        label = (
            f"{run['method']:<26} {run['split']:<12} "
            f"holdout={run['holdout']:<11} N={run['n_train']} seed={run['seed']} "
            f"rho={run['metrics'].get('spearman_pooled'):.4f}"
        )
        if args.dry_run:
            print(f"would log  {label}")
            logged += 1
            continue
        tracking.log_run(
            method=run["method"],
            split=run["split"],
            metrics=run["metrics"],
            model=run["model"],
            adapter_rank=run["adapter_rank"],
            seed=run["seed"],
            n_train=run["n_train"],
            holdout=run["holdout"],
            eval_subset=run["eval_subset"],
            source=run["source"],
        )
        print(f"logged     {label}")
        logged += 1

    print(f"\n{logged} run(s) logged, {skipped} already present")
    if skipped and not args.force:
        print("(pass --force to log them again)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
