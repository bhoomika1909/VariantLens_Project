"""Generate the shared train/test splits, once.

Run this after `notebooks/01_data_setup.ipynb` has written `dms_selected.csv`
and `clinical_selected.csv` to Drive. It writes `splits.csv` next to them;
every later notebook reads that file so all methods are scored identically.

In Colab:

    from google.colab import drive; drive.mount('/content/drive')
    !git clone https://github.com/bhoomika1909/VariantLens_Project.git
    !python VariantLens_Project/scripts/make_splits.py

Locally, point it somewhere else:

    python scripts/make_splits.py --data-dir ./data

Run it once. Regenerating it mid-project silently invalidates every result
recorded before, because the folds change.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from variantlens import splits as S  # noqa: E402

DEFAULT_DATA_DIR = Path("/content/drive/MyDrive/VariantLens/data")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--folds", type=int, default=S.N_POSITION_FOLDS)
    ap.add_argument("--seed", type=int, default=S.SPLIT_SEED)
    ap.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing splits.csv (invalidates earlier results)",
    )
    args = ap.parse_args()

    dms_path = args.data_dir / "dms_selected.csv"
    out_path = args.data_dir / "splits.csv"

    if not dms_path.exists():
        print(f"error: {dms_path} not found. Run 01_data_setup.ipynb first.")
        return 1

    if out_path.exists() and not args.force:
        existing = S.load(out_path)
        print(f"{out_path} already exists ({len(existing):,} rows). Nothing to do.")
        print("Pass --force to regenerate, but every result recorded against the")
        print("old folds becomes incomparable, so rerun all methods if you do.")
        return 0

    dms = pd.read_csv(dms_path)
    print(f"Read {len(dms):,} mutations from {dms_path.name}")

    s = S.make_splits(dms, n_position_folds=args.folds, seed=args.seed)
    S.check(s)
    S.save(s, out_path)
    print(f"Wrote {out_path} (split version {S.SPLIT_VERSION}, seed {args.seed})\n")

    print("Positions and mutations per fold:")
    print(S.summary(s).to_string(index=False))

    print("\nLeave-one-protein-out train/test sizes:")
    for protein in sorted(s["UniProt_ID"].unique()):
        train, test = S.protein_fold(dms, s, protein)
        print(f"  hold out {protein:<12} train {len(train):>6,}  test {len(test):>6,}")

    clinical_path = args.data_dir / "clinical_selected.csv"
    if clinical_path.exists():
        clinical = pd.read_csv(clinical_path)
        print(
            f"\nClinVar variants usable per position fold "
            f"(of {len(clinical)} total, the rest share a position with training data):"
        )
        for fold in range(args.folds):
            kept = S.clinvar_for_position_fold(clinical, s, fold)
            by_protein = kept.groupby("UniProt_ID").size().to_dict()
            print(f"  fold {fold}: {len(kept):>3}  {by_protein}")
        print(
            "\nPool predictions across folds before computing one ROC-AUC; "
            "per-fold AUCs here would rest on too few variants."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
