"""Check the prepared data before anything trains on it.

Notebook 01 writes three files to Drive. This script re-reads them and checks
the things that would otherwise go wrong silently — numbering that does not
match the sequence, a ClinVar label that was neither "Pathogenic" nor "Benign"
and quietly became benign, duplicated mutations, scores that were not actually
standardised.

None of these raise an error when they happen. They just produce slightly
wrong numbers that look plausible, which is the worst kind of bug to have in a
result you are about to present.

    python scripts/check_data.py                     # in Colab, reads Drive
    python scripts/check_data.py --data-dir ./data   # anywhere else

Exit code 0 means everything passed, 1 means at least one check failed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from variantlens import splits as S  # noqa: E402
from variantlens.mutations import check_against_sequence, parse_mutant  # noqa: E402

DEFAULT_DATA_DIR = Path("/content/drive/MyDrive/VariantLens/data")

# The only two verdicts ProteinGym's clinical subset should contain. Anything
# else means the label mapping in notebook 01 needs looking at, because
# `== "Pathogenic"` silently turns every unexpected value into benign.
EXPECTED_CLINVAR_LABELS = {"Pathogenic", "Benign"}

CLINICAL_FILES = {
    "P53_HUMAN": "NP_000537.3.csv",
    "PTEN_HUMAN": "NP_001291646.4.csv",
    "MSH2_HUMAN": "NP_000242.1.csv",
}


class Report:
    def __init__(self) -> None:
        self.failures = 0
        self.warnings = 0

    def ok(self, message: str) -> None:
        print(f"  PASS  {message}")

    def warn(self, message: str) -> None:
        self.warnings += 1
        print(f"  WARN  {message}")

    def fail(self, message: str) -> None:
        self.failures += 1
        print(f"  FAIL  {message}")

    def section(self, title: str) -> None:
        print(f"\n{title}")


def check_clinvar_labels(data_dir: Path, report: Report) -> None:
    """The raw verdicts must be exactly Pathogenic or Benign.

    Notebook 01 maps them with `1 if value == "Pathogenic" else 0`, so an
    unexpected value (or a missing one) becomes a benign label without any
    complaint. This is the check that would catch that.
    """
    report.section("ClinVar label values (raw files)")
    clinical_dir = data_dir / "clinical_ProteinGym_substitutions"
    if not clinical_dir.is_dir():
        report.warn(f"{clinical_dir.name}/ not found; skipping raw label check")
        return

    for protein, filename in CLINICAL_FILES.items():
        path = clinical_dir / filename
        if not path.exists():
            report.warn(f"{protein}: {filename} not found")
            continue
        frame = pd.read_csv(path)
        label_col = next(
            (c for c in ("DMS_bin_score", "label", "clinical_significance")
             if c in frame.columns),
            None,
        )
        if label_col is None:
            report.warn(f"{protein}: no recognisable label column in {filename}")
            continue

        values = set(frame[label_col].dropna().unique())
        missing = int(frame[label_col].isna().sum())
        unexpected = values - EXPECTED_CLINVAR_LABELS

        if unexpected:
            report.fail(
                f"{protein}: unexpected label value(s) {sorted(unexpected)} — "
                "these are currently being treated as benign"
            )
        if missing:
            report.fail(
                f"{protein}: {missing} row(s) have no label — "
                "these are currently being treated as benign"
            )
        if not unexpected and not missing:
            report.ok(f"{protein}: all {len(frame)} labels are Pathogenic or Benign")


def check_numbering(data_dir: Path, report: Report) -> None:
    """Every mutation must agree with its protein's sequence at its position."""
    report.section("Mutation numbering against the reference sequences")
    selected = pd.read_csv(data_dir / "selected_experiments.csv")
    sequences = dict(zip(selected["UniProt_ID"], selected["target_seq"]))

    for name in ("dms_selected.csv", "clinical_selected.csv"):
        path = data_dir / name
        if not path.exists():
            report.warn(f"{name} not found")
            continue
        frame = pd.read_csv(path)
        bad = []
        for protein, block in frame.groupby("UniProt_ID"):
            seq = sequences.get(protein)
            if seq is None:
                report.fail(f"{name}: no sequence for {protein}")
                continue
            bad += [
                (protein, m)
                for m in block["mutant"]
                if not check_against_sequence(m, seq)
            ]
        if bad:
            report.fail(f"{name}: {len(bad)} mutation(s) disagree, e.g. {bad[:3]}")
        else:
            report.ok(f"{name}: all {len(frame):,} mutations line up")


def check_duplicates(data_dir: Path, report: Report) -> None:
    report.section("Duplicate mutations")
    for name in ("dms_selected.csv", "clinical_selected.csv"):
        path = data_dir / name
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        dupes = frame.duplicated(["UniProt_ID", "mutant"]).sum()
        if dupes:
            report.fail(f"{name}: {dupes} duplicated (protein, mutant) row(s)")
        else:
            report.ok(f"{name}: no duplicates")


def check_standardisation(data_dir: Path, report: Report) -> None:
    """Standardised scores should be mean 0, sd 1 within each assay."""
    report.section("Score standardisation, per assay")
    path = data_dir / "dms_selected.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    if "DMS_score_std" not in frame.columns:
        report.fail("dms_selected.csv has no DMS_score_std column")
        return
    for assay, block in frame.groupby("DMS_id"):
        mean, sd = block["DMS_score_std"].mean(), block["DMS_score_std"].std()
        if abs(mean) > 0.01 or abs(sd - 1) > 0.01:
            report.fail(f"{assay}: mean {mean:.3f}, sd {sd:.3f} (expected 0 and 1)")
        else:
            report.ok(f"{assay}: mean {mean:.3f}, sd {sd:.3f}")


def check_class_balance(data_dir: Path, report: Report) -> None:
    """Report, rather than judge: some imbalance is a fact about the data."""
    report.section("ClinVar class balance")
    path = data_dir / "clinical_selected.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    for protein, block in frame.groupby("UniProt_ID"):
        n_pos = int((block["pathogenic"] == 1).sum())
        n_neg = int((block["pathogenic"] == 0).sum())
        line = f"{protein}: {n_pos} pathogenic, {n_neg} benign"
        if min(n_pos, n_neg) < 10:
            report.warn(f"{line} — too imbalanced for a per-protein ROC-AUC")
        else:
            report.ok(line)


def check_splits(data_dir: Path, report: Report) -> None:
    report.section("Splits")
    path = data_dir / "splits.csv"
    if not path.exists():
        report.warn("splits.csv not found; run scripts/make_splits.py")
        return
    split_table = S.load(path)
    try:
        S.check(split_table)
        report.ok("no residue position appears in more than one fold")
    except AssertionError as e:
        report.fail(str(e))

    dms_path = data_dir / "dms_selected.csv"
    if dms_path.exists():
        dms = pd.read_csv(dms_path)
        keyed = set(zip(split_table["UniProt_ID"], split_table["mutant"]))
        missing = sum(
            1 for key in zip(dms["UniProt_ID"], dms["mutant"]) if key not in keyed
        )
        if missing:
            report.fail(
                f"{missing} mutation(s) in dms_selected.csv have no fold; "
                "the splits are stale, regenerate them"
            )
        else:
            report.ok(f"all {len(dms):,} mutations have a fold")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = ap.parse_args()

    if not args.data_dir.is_dir():
        print(f"error: {args.data_dir} not found. Run 01_data_setup.ipynb first.")
        return 1

    print(f"Checking {args.data_dir}")
    report = Report()
    check_clinvar_labels(args.data_dir, report)
    check_numbering(args.data_dir, report)
    check_duplicates(args.data_dir, report)
    check_standardisation(args.data_dir, report)
    check_class_balance(args.data_dir, report)
    check_splits(args.data_dir, report)

    print(
        f"\n{report.failures} failure(s), {report.warnings} warning(s)."
        + (" Data looks sound." if not report.failures else " Fix these before training.")
    )
    return 1 if report.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
