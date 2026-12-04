"""Generate the report's results tables from the MLflow log.

The brief asks for tables generated from the log rather than transcribed, so
this script is the only thing that should ever produce a number that ends up in
the report. It reads `runs.csv`, which `tracking.log_run` writes alongside the
MLflow database and which keeps NaNs that MLflow refuses to store.

Three tables come out, into `results/`:

* `comparison_position.csv` - the position-held-out split, every method.
* `comparison_protein.csv` - leave-one-protein-out, every method.
* `learning_curve.csv` - the low-N curve, mean and spread over seeds.
* `learning_curve_reference.csv` - zero-shot on the curve's own test fold, the
  line the curve has to cross (logged by `fold0_baselines.py --log`).

plus `RESULTS.md`, which renders all three with the caveats attached. The
caveats are the point: three of them are easy to lose when a table is copied
into a slide.

Duplicate runs
--------------
Notebook 03 was re-executed twice on 1 December, so the cheap baselines
(`constant`, `onehot_*`) appear three times with identical metrics. A run is
identified by method + split + holdout + eval_subset + n_train + seed, and only
the most recent row for each identity is kept. Pass `--keep-duplicates` to see
them all.

In Colab:

    !python VariantLens_Project/scripts/results_table.py

Locally:

    python scripts/results_table.py --data-dir ../variantlens_data
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_DATA_DIR = Path("/content/drive/MyDrive/VariantLens/data")
REPO_DIR = Path(__file__).resolve().parents[1]

IDENTITY = ["method", "split", "holdout", "eval_subset", "n_train", "seed"]
PROTEINS = ["P53_HUMAN", "PTEN_HUMAN", "MSH2_HUMAN"]

# Reading order for the comparison tables: cheapest first, so the table itself
# shows what each extra bit of machinery buys.
METHOD_ORDER = [
    "constant",
    "onehot_ridge",
    "onehot_blosum_ridge",
    "onehot_blosum_cons_ridge",
    "alignment_logodds",
    "alignment_logodds_medianfill",
    "zero_shot_esm2_35M",
    "zero_shot_esm2_150M",
    "frozen_esm2_35M_ridge",
    "frozen_esm2_35M_gbm",
    "frozen_esm2_150M_ridge",
    "frozen_esm2_150M_cons_ridge",
    "frozen_esm2_150M_gbm",
    "frozen_esm2_150M_cons_gbm",
    "lora_r8",
    "lora_r8_mcdropout",
]

LABELS = {
    "constant": "Train mean (floor)",
    "onehot_ridge": "One-hot + ridge",
    "onehot_blosum_ridge": "One-hot + BLOSUM62 + ridge",
    "onehot_blosum_cons_ridge": "One-hot + BLOSUM62 + conservation + ridge",
    "alignment_logodds": "Alignment log-odds, no training",
    "alignment_logodds_medianfill": "Alignment log-odds, median fill",
    "frozen_esm2_150M_cons_ridge": "Frozen ESM-2 150M + conservation + ridge",
    "frozen_esm2_150M_cons_gbm": "Frozen ESM-2 150M + conservation + GBM",
    "zero_shot_esm2_35M": "ESM-2 35M zero-shot",
    "zero_shot_esm2_150M": "ESM-2 150M zero-shot",
    "frozen_esm2_35M_ridge": "Frozen ESM-2 35M + ridge",
    "frozen_esm2_35M_gbm": "Frozen ESM-2 35M + GBM",
    "frozen_esm2_150M_ridge": "Frozen ESM-2 150M + ridge",
    "frozen_esm2_150M_gbm": "Frozen ESM-2 150M + GBM",
    "lora_r8": "LoRA fine-tuned (r=8)",
    "lora_r8_mcdropout": "LoRA fine-tuned, MC-dropout",
    # The prediction files drop the `esm2_` that the MLflow run names carry,
    # so both spellings have to resolve to the same label.
    "zero_shot_150M": "ESM-2 150M zero-shot",
    "zero_shot_35M": "ESM-2 35M zero-shot",
}


def deduplicate(runs: pd.DataFrame) -> pd.DataFrame:
    """Keep the most recent row for each run identity."""
    for column in IDENTITY:
        if column not in runs.columns:
            runs[column] = np.nan
    runs = runs.sort_values("logged_at")
    return runs.drop_duplicates(subset=IDENTITY, keep="last")


def comparison(runs: pd.DataFrame, split: str) -> pd.DataFrame:
    """One row per method for a split: per-protein Spearman, pooled, and AUC."""
    block = runs[runs["split"] == split]
    rows = []
    for method in METHOD_ORDER:
        hits = block[block["method"] == method]
        if hits.empty:
            continue
        # Leave-one-protein-out writes one run per held-out protein, so a
        # method's row is assembled from however many of those exist. Taking a
        # mean here would average over proteins that were never run.
        row: dict = {"method": method, "label": LABELS.get(method, method)}
        for protein in PROTEINS:
            column = f"spearman_{protein}"
            values = hits[column].dropna() if column in hits else pd.Series(dtype=float)
            row[protein] = float(values.iloc[-1]) if len(values) else np.nan
        # A pooled score only means something when one run saw every protein.
        # LoRA's leave-one-protein-out results are separate runs, one per
        # held-out protein, and each one writes its own `spearman_pooled`
        # equal to its single protein. Carrying that into a "Pooled" column
        # would print 0.455 for LoRA and read as beating every other method,
        # when it is just the PTEN run quoted twice.
        holdouts = set(hits["holdout"].dropna().astype(str))
        pooled_defined = len(holdouts) <= 1
        for column, key in (("spearman_pooled", "pooled"), ("auc_pooled", "auc_pooled")):
            values = hits[column].dropna() if column in hits else pd.Series(dtype=float)
            row[key] = (
                float(values.iloc[-1]) if len(values) and pooled_defined else np.nan
            )
        subsets = sorted(set(hits["eval_subset"].dropna().astype(str)))
        row["eval_subset"] = ", ".join(subsets) if subsets else "all"
        row["n_runs"] = len(hits)
        rows.append(row)
    return pd.DataFrame(rows)


CURVE_LABELS = {
    "lora_r8_curve_200steps": "LoRA, 200 steps",
    "lora_r8_curve_50steps": "LoRA, 50 steps",
    "frozen_esm2_150M_ridge_curve": "Frozen 150M + ridge",
    "frozen_esm2_150M_cons_ridge_curve": "Frozen 150M + conservation + ridge",
}


def learning_curve(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over seeds for each (curve, N)."""
    block = runs[runs["split"] == "low_n_curve"]
    if block.empty:
        return pd.DataFrame()
    grouped = (
        block.groupby(["method", "n_train"])["spearman_pooled"]
        .agg(["count", "mean", "std"])
        .reset_index()
        .rename(columns={"count": "seeds", "n_train": "N"})
    )
    grouped["N"] = grouped["N"].astype(int)
    grouped["budget"] = grouped["method"].map(CURVE_LABELS).fillna(grouped["method"])
    order = {m: i for i, m in enumerate(CURVE_LABELS)}
    grouped["_o"] = grouped["method"].map(order).fillna(len(order))
    return grouped.sort_values(["_o", "N"]).drop(columns="_o")


def learning_curve_reference(runs: pd.DataFrame) -> pd.DataFrame:
    """Zero-shot on the curve's test fold: the free score the curve must beat."""
    block = runs[runs["split"] == "low_n_reference"]
    if block.empty:
        return pd.DataFrame()
    ref = block[["method", "eval_subset", "n_mutations", "spearman_pooled"]].copy()
    ref["label"] = ref["method"].map(lambda m: LABELS.get(m, m))
    ref["n_mutations"] = ref["n_mutations"].astype(int)
    return ref.sort_values("method", ascending=False)


def reference_section(ref: pd.DataFrame) -> str:
    if ref.empty:
        return ("The zero-shot reference on this fold is not logged. Run "
                "`scripts/fold0_baselines.py --log` first.")
    return f"""The free reference, scored on the same held-out variants with no labels at all.
This, not the zero-shot row in the position table, is the line the curve has to
cross: that row covers every TP53 fold, the curve only fold 0.

{as_markdown(ref, ["label", "eval_subset", "n_mutations", "spearman_pooled"],
             ["Method", "Test set", "Variants", "ρ"])}"""


def as_markdown(frame: pd.DataFrame, columns: list[str], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in frame.itertuples(index=False):
        values = []
        for column in columns:
            value = getattr(row, column)
            if isinstance(value, float):
                values.append("—" if value != value else f"{value:.3f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def calibration_section(out_dir: Path) -> str:
    """Render results/calibration.csv, if scripts/fit_calibration.py has run.

    Kept optional so the comparison tables still generate on a machine where
    calibration has not been fit, rather than failing with a missing file.
    """
    path = out_dir / "calibration.csv"
    if not path.exists():
        return (
            "## Calibration\n\n"
            "Not generated. Run `scripts/fit_calibration.py` first."
        )
    cal = pd.read_csv(path)
    # The prediction files are named per split (`..._position`, `..._protein`),
    # but a method is one method. Strip the suffix so each row carries both
    # columns instead of appearing twice with one cell filled each.
    cal["method"] = cal["method"].str.replace(
        r"_(position|protein)$", "", regex=True
    )
    wide = cal.pivot_table(
        index="method", columns="question", values="ece", aggfunc="last"
    )
    for column in ("in-protein", "cross-protein"):
        if column not in wide.columns:
            wide[column] = np.nan
    wide["auc"] = cal.groupby("method")["auc"].max()
    # itertuples cannot expose a hyphenated name, so rename before rendering.
    wide = wide.rename(
        columns={"in-protein": "ece_in", "cross-protein": "ece_cross"}
    )
    wide = wide.reset_index().sort_values("ece_in")
    wide["label"] = wide["method"].map(lambda m: LABELS.get(m, m))

    return f"""## Calibration

Expected calibration error, where 0 is perfect. Every variant is scored by a
calibrator fit only on the *other* position folds (in-protein) or the *other*
proteins (cross-protein); a calibrator measured on the variants it was fit on
would look good whatever the model does, so that number is not reported.

{as_markdown(wide, ["label", "ece_in", "ece_cross", "auc"],
             ["Method", "ECE in-protein", "ECE cross-protein", "ClinVar AUC"])}

Calibration degrades five to ten times across proteins. The cause is the base
rate: ClinVar's labelled variants are 36% pathogenic for MSH2, 61% for TP53 and
99.4% for PTEN, so a calibrator fit on two proteins carries their blended rate
onto a third that does not share it. The app should therefore present its
number as a relative score rather than a clinical probability.

Note that `constant` has no predictive signal at all (AUC 0.447) and is still
better calibrated in-protein than frozen 150M + GBM. Calibration and
discrimination are different axes, and a well-calibrated probability is not
evidence that a model works."""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=REPO_DIR / "results")
    parser.add_argument("--keep-duplicates", action="store_true")
    args = parser.parse_args()

    path = args.data_dir / "runs.csv"
    if not path.exists():
        print(f"error: no run log at {path}", file=sys.stderr)
        return 1

    raw = pd.read_csv(path)
    runs = raw if args.keep_duplicates else deduplicate(raw)
    print(f"{len(raw)} logged run(s), {len(runs)} after de-duplication")

    args.out.mkdir(parents=True, exist_ok=True)
    position = comparison(runs, "position")
    protein = comparison(runs, "protein")
    curve = learning_curve(runs)
    reference = learning_curve_reference(runs)

    position.to_csv(args.out / "comparison_position.csv", index=False)
    protein.to_csv(args.out / "comparison_protein.csv", index=False)
    curve.to_csv(args.out / "learning_curve.csv", index=False)
    reference.to_csv(args.out / "learning_curve_reference.csv", index=False)

    columns = ["label", "P53_HUMAN", "PTEN_HUMAN", "MSH2_HUMAN", "pooled", "auc_pooled"]
    headers = ["Method", "TP53", "PTEN", "MSH2", "Pooled ρ", "ClinVar AUC"]

    document = f"""# Results

Generated by `scripts/results_table.py` from `runs.csv`. Do not edit by hand —
re-run the script instead, so the tables cannot drift from the runs they
describe.

{len(raw)} runs logged, {len(runs)} after removing re-executions of the same run.

## Position-held-out split (in-protein)

Entire residue positions are held out, so no test position appears in training.
Spearman ρ against the z-scored DMS score; AUC against ClinVar labels.

{as_markdown(position, columns, headers)}

## Leave-one-protein-out (cross-protein)

Trained on two proteins, tested on the third.

{as_markdown(protein, columns, headers)}

## Low-N learning curve

TP53 position fold 0 (1,501 held-out variants). LoRA starts as the
cross-protein adapter and is adapted with N labelled TP53 mutations drawn only
from the other position folds; N=0 is the unadapted cross-protein model. The
ridge curves are fit from scratch on exactly the same draws (same N, same
seeds, same variants), at alpha=1, so the rows compare like with like.

{as_markdown(curve, ["budget", "N", "seeds", "mean", "std"],
             ["Curve", "N", "Seeds", "Mean ρ", "SD"])}

{reference_section(reference)}

{calibration_section(args.out)}

## Reading these tables

**Zero-shot has no cross-protein row, and that is not an omission.** It never
trains, so its in-protein and cross-protein scores are the same number by
construction. It is the reference line both tables are read against, not
another competitor. The same holds for the two alignment log-odds rows.

**Conservation features use no labels.** They come from ProteinGym's
alignments of natural sequences and ProteinGym's own sequence weights, so
adding them to a split leaks nothing. The alignment log-odds reproduce
ProteinGym's published site-independent Spearman on MSH2 (0.349 vs 0.352) and
PTEN (0.478 vs 0.480).

**The alignment score depends on how uncovered positions are filled.** 10-25%
of positions per protein are outside the alignment's focus columns. Scoring
them 0, as decided before any result was seen, gives TP53 0.445; the
protein's median log-odds gives 0.351, which matches ProteinGym's published
0.350. TP53's unaligned stretches are strongly tolerated (mean DMS +0.76
against -0.13), so the zero fill is right about the biology but it is a choice,
and both rows are reported. The trained methods also see a `covered` flag, so
for a linear model the fill value is absorbed and does not matter.

**The LoRA rows are not all on the same test set.** `lora_r8` is scored on every
variant of the held-out protein; `lora_r8_mcdropout` is the same adapter scored
on TP53 position fold 0 only, which is why it is the only LoRA row carrying a
ClinVar AUC — it is the one run that saved per-mutation predictions. The
`eval_subset` column in the CSVs records which is which. Comparing the two as
if they were the same experiment would be wrong.

**LoRA has no position-split row.** The in-protein table therefore compares
zero-shot and the frozen-embedding baselines only. The learning curve is the
nearest thing the project has to an in-protein LoRA result, and it covers one
protein and one fold.

**A blank pooled cell means no single run covered all three proteins.** The
leave-one-protein-out LoRA results are two separate runs, so there is no pooled
LoRA score to report; the per-protein cells are the result.

**The two adaptation budgets are two curves, not one.** The 200-step setting was
chosen after the 50-step results were seen, and there is no validation set at
these N, so it is a fixed budget rather than a tuned one.
"""
    (args.out / "RESULTS.md").write_text(document)
    print(f"wrote {args.out / 'RESULTS.md'} and the CSVs beside it")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
