"""ROC-AUC on the ClinVar variants in position fold 0, for every saved prediction.

Why this exists: Track B's app adapter (`final_all`) reports its ClinVar
agreement on this exact subset, because fold 0 is the one position fold it did
not take a gradient step on. Fold 0 is also its *validation* set, so that number
is not a clean held-out score and cannot be read as one. This script scores the
same variants with every method that never touched fold 0 in any capacity, so
the adapter's figure can be read against a like-for-like reference.

Per-protein AUC is the comparison that means something. The pooled column is
reported too, but a method whose scores sit on a different scale per protein is
punished by pooling even when it ranks perfectly within each one - zero-shot
drops from 0.863/0.932 to 0.764 for exactly that reason.

    python scripts/clinvar_fold0.py --data-dir ../variantlens_data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
# TP53 + MSH2 only. PTEN's fold-0 ClinVar variants are all pathogenic, so it
# carries no AUC and would only drag the pooled base rate up.
PROTEINS = ["P53_HUMAN", "MSH2_HUMAN"]

LABELS = {
    "predictions_zero_shot_150M.csv": "ESM-2 150M zero-shot",
    "predictions_zero_shot_35M.csv": "ESM-2 35M zero-shot",
    "predictions_alignment_logodds.csv": "Alignment log-odds, no training",
    "predictions_frozen_esm2_150M_ridge_position.csv": "Frozen 150M + ridge",
    "predictions_frozen_esm2_150M_gbm_position.csv": "Frozen 150M + GBM",
    "predictions_frozen_esm2_150M_cons_ridge_position.csv": "Frozen 150M + conservation + ridge",
    "predictions_frozen_esm2_150M_cons_gbm_position.csv": "Frozen 150M + conservation + GBM",
    "predictions_onehot_blosum_cons_ridge_position.csv": "One-hot + BLOSUM62 + conservation + ridge",
    "predictions_onehot_blosum_ridge_position.csv": "One-hot + BLOSUM62 + ridge",
}


def auc(labels, scores) -> float | None:
    """Scores are 'higher = better tolerated'; negate so higher = more damaging."""
    from sklearn.metrics import roc_auc_score

    if labels.nunique() < 2:
        return None
    return float(roc_auc_score(labels, -scores))


def lora_scores(frame: pd.DataFrame) -> pd.Series:
    """The app adapter's own scores, read out of the committed heatmaps."""
    grids = {
        p: pd.read_csv(REPO / "heatmaps" / f"raw_{p}.csv").set_index("position")
        for p in PROTEINS
    }
    out = []
    for row in frame.itertuples():
        grid = grids[row.UniProt_ID]
        wt, position, mutant = row.mutant[0], int(row.mutant[1:-1]), row.mutant[-1]
        # A position missing from the grid, or a wild-type letter that disagrees,
        # means the numbering drifted - drop it rather than score the wrong cell.
        ok = position in grid.index and grid.loc[position, "wt"] == wt
        out.append(float(grid.loc[position, mutant]) if ok else float("nan"))
    return pd.Series(out, index=frame.index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=REPO.parent / "variantlens_data")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "clinvar_fold0.csv")
    args = ap.parse_args()

    clinical = pd.read_csv(args.data_dir / "clinical_selected.csv")
    splits = pd.read_csv(args.data_dir / "splits.csv")[
        ["UniProt_ID", "mutant", "position_fold"]
    ]
    fold0 = clinical.merge(splits, on=["UniProt_ID", "mutant"], how="inner")
    fold0 = fold0[(fold0.position_fold == 0) & fold0.UniProt_ID.isin(PROTEINS)].copy()

    rows = []
    sources = [("LoRA final_all (fold 0 is its validation set)", lora_scores(fold0))]
    for filename, label in LABELS.items():
        path = REPO / "predictions" / filename
        if not path.exists():
            continue
        pred = pd.read_csv(path)[["UniProt_ID", "mutant", "prediction"]]
        merged = fold0.merge(pred, on=["UniProt_ID", "mutant"], how="left")
        sources.append((label, merged.set_index(fold0.index)["prediction"]))

    for label, scores in sources:
        frame = fold0.assign(score=scores).dropna(subset=["score"])
        row = {"method": label, "n": len(frame)}
        for protein in PROTEINS:
            part = frame[frame.UniProt_ID == protein]
            row[protein] = auc(part.pathogenic, part.score)
        row["pooled"] = auc(frame.pathogenic, frame.score)
        rows.append(row)

    table = pd.DataFrame(rows).sort_values("pooled", ascending=False)
    args.out.parent.mkdir(exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
