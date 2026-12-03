"""Fit the score-to-probability mapping and measure how well calibrated it is.

Two separate jobs, deliberately not conflated:

1. **Measuring calibration.** Every variant is scored by a calibrator fit only
   on the other groups - other position folds for the in-protein question,
   other proteins for the cross-protein one. A calibrator fit on the variants
   it is then scored on looks well calibrated whatever the model does, so the
   self-fit number is not reported at all.

2. **Producing the calibrator the app ships.** That one *is* fit on everything,
   because the app scores proteins outside the training data entirely and there
   is no held-out set to respect at inference time. It goes to
   `calibrators/<method>.json` as two numbers.

Reads the prediction files committed in `predictions/`, plus `splits.csv` and
`clinical_selected.csv` from the data folder.

In Colab:

    !python VariantLens_Project/scripts/fit_calibration.py

Locally:

    python scripts/fit_calibration.py --data-dir ../variantlens_data
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from variantlens import calibration as C  # noqa: E402
from variantlens import evaluation as E  # noqa: E402

DEFAULT_DATA_DIR = Path("/content/drive/MyDrive/VariantLens/data")
REPO_DIR = Path(__file__).resolve().parents[1]

# Which grouping answers which question. A `_position` prediction file holds
# in-protein predictions, so its calibration is cross-fitted across position
# folds; a `_protein` file is already cross-protein, so it is cross-fitted
# across proteins. Zero-shot never trains, so both groupings apply to it.
GROUPINGS = {
    "position": ("position_fold", "in-protein"),
    "protein": ("UniProt_ID", "cross-protein"),
}


def load_predictions(repo: Path) -> dict[str, pd.DataFrame]:
    """Every committed prediction file, keyed by method name."""
    out = {}
    for path in sorted((repo / "predictions").glob("predictions_*.csv")):
        out[path.stem.replace("predictions_", "")] = pd.read_csv(path)
    mc = repo / "unc_P53" / "mc_predictions.csv"
    if mc.exists():
        out["lora_r8_mcdropout"] = pd.read_csv(mc).rename(columns={"mean": "prediction"})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repo-dir", type=Path, default=REPO_DIR)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out or (args.repo_dir / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    calibrator_dir = args.repo_dir / "calibrators"
    calibrator_dir.mkdir(parents=True, exist_ok=True)

    clinical = pd.read_csv(args.data_dir / "clinical_selected.csv")
    splits = pd.read_csv(args.data_dir / "splits.csv")[
        ["UniProt_ID", "mutant", "position_fold"]
    ]

    rows, reliability = [], []
    for method, preds in load_predictions(args.repo_dir).items():
        labelled = (
            preds[["UniProt_ID", "mutant", "prediction"]]
            .merge(clinical, on=["UniProt_ID", "mutant"], how="inner")
            .merge(splits, on=["UniProt_ID", "mutant"], how="left")
        )
        if labelled.empty:
            print(f"skip {method}: no labelled variants")
            continue

        # Which grouping this method's file answers. Zero-shot gets both.
        if method.startswith("zero_shot"):
            keys = ["position", "protein"]
        else:
            keys = [k for k in GROUPINGS if method.endswith(f"_{k}")]
            if not keys:
                keys = ["protein"]

        for key in keys:
            group_col, question = GROUPINGS[key]
            probs = C.cross_fitted_probabilities(labelled, group_col=group_col)
            usable = labelled.assign(probability=probs).dropna(subset=["probability"])
            if usable.empty:
                print(f"skip {method} [{question}]: nothing calibratable")
                continue

            stats = C.summarise(usable["probability"], usable["pathogenic"], args.bins)
            stats.update(
                method=method,
                question=question,
                grouped_by=group_col,
                auc=E.roc_auc(usable),
            )
            rows.append(stats)

            bins = C.reliability_bins(
                usable["probability"], usable["pathogenic"], args.bins
            )
            bins.insert(0, "question", question)
            bins.insert(0, "method", method)
            reliability.append(bins)

        # The shipping calibrator: fit on everything, for the app.
        try:
            calibrator = C.fit(labelled["prediction"], labelled["pathogenic"])
        except ValueError as e:
            print(f"no shipping calibrator for {method}: {e}")
            continue
        calibrator.save(calibrator_dir / f"{method}.json")

    if not rows:
        print("error: nothing could be calibrated", file=sys.stderr)
        return 1

    summary = pd.DataFrame(rows)[
        ["method", "question", "grouped_by", "n", "base_rate",
         "mean_predicted", "ece", "brier", "auc"]
    ].sort_values(["question", "ece"])
    summary.to_csv(out_dir / "calibration.csv", index=False)
    pd.concat(reliability, ignore_index=True).to_csv(
        out_dir / "reliability_bins.csv", index=False
    )

    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {out_dir / 'calibration.csv'}, {out_dir / 'reliability_bins.csv'}")
    print(f"calibrators in {calibrator_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
