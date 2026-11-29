"""Metrics for every method, computed the same way.

Zero-shot, the baselines and LoRA all come through here, so the numbers in the
report are produced by one piece of code rather than three.

Two metrics, from the project brief:

* **Spearman ρ** between a prediction and the lab DMS score.
* **ROC-AUC** against ClinVar pathogenic/benign labels.

A sign convention, fixed once
-----------------------------
Every predictor in this project returns a score where **higher means the
mutation is better tolerated**, matching `DMS_score_std`:

* masked-marginal zero-shot is ``log P(mutant) - log P(wild type)``, so a
  damaging substitution the model dislikes scores negative;
* the regressors are trained on `DMS_score_std` directly.

ClinVar labels run the other way: ``pathogenic = 1`` means damaging. So the
pathogenicity score is the **negated** prediction. Getting this backwards
turns an AUC of 0.8 into 0.2, which looks like a modelling failure rather than
a sign error, so `roc_auc` does the negation itself and refuses to take a
pre-negated score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

# A protein needs at least this many of each ClinVar class before a per-protein
# AUC means anything. PTEN has 1 benign variant against 167 pathogenic, so it
# never clears this and is reported as unavailable rather than as a number.
MIN_PER_CLASS = 10


def spearman(y_true, y_pred) -> float:
    """Spearman ρ, NaN-safe. Returns NaN rather than raising on degenerate input."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    if ok.sum() < 3:
        return float("nan")
    if np.ptp(y_pred[ok]) == 0 or np.ptp(y_true[ok]) == 0:
        return float("nan")
    return float(spearmanr(y_true[ok], y_pred[ok]).statistic)


def spearman_by_protein(
    df: pd.DataFrame, pred_col: str = "prediction", target_col: str = "DMS_score_std"
) -> pd.DataFrame:
    """Spearman ρ per protein, plus a row pooling every protein together.

    Report the per-protein rows as the result. The pooled row is included for
    completeness but is partly a measure of telling the proteins apart, since
    the three assays measure different properties on different scales.
    """
    rows = []
    for protein, block in df.groupby("UniProt_ID", sort=True):
        rows.append(
            {
                "UniProt_ID": protein,
                "n": len(block),
                "spearman": spearman(block[target_col], block[pred_col]),
            }
        )
    rows.append(
        {
            "UniProt_ID": "ALL (pooled)",
            "n": len(df),
            "spearman": spearman(df[target_col], df[pred_col]),
        }
    )
    return pd.DataFrame(rows)


def roc_auc(
    df: pd.DataFrame,
    pred_col: str = "prediction",
    label_col: str = "pathogenic",
) -> float:
    """ROC-AUC for pathogenicity from a tolerance-scored prediction.

    `pred_col` holds the usual convention — higher means better tolerated — and
    this negates it to score pathogenicity. Do not pass an already-negated
    column; see the module docstring.
    """
    labels = np.asarray(df[label_col], dtype=float)
    scores = -np.asarray(df[pred_col], dtype=float)
    ok = np.isfinite(labels) & np.isfinite(scores)
    labels, scores = labels[ok], scores[ok]
    if len(set(labels.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def roc_auc_by_protein(
    df: pd.DataFrame,
    pred_col: str = "prediction",
    label_col: str = "pathogenic",
    min_per_class: int = MIN_PER_CLASS,
) -> pd.DataFrame:
    """ROC-AUC per protein and pooled, with too-imbalanced proteins marked.

    A protein with fewer than `min_per_class` variants in either class gets
    NaN and a reason, instead of a number that reads as a result. Report the
    pooled row with the caveat that it partly rewards separating the proteins.
    """
    rows = []
    for protein, block in df.groupby("UniProt_ID", sort=True):
        n_pos = int((block[label_col] == 1).sum())
        n_neg = int((block[label_col] == 0).sum())
        usable = min(n_pos, n_neg) >= min_per_class
        rows.append(
            {
                "UniProt_ID": protein,
                "n": len(block),
                "pathogenic": n_pos,
                "benign": n_neg,
                "roc_auc": roc_auc(block, pred_col, label_col) if usable else float("nan"),
                "note": "" if usable else f"only {min(n_pos, n_neg)} of the rarer class",
            }
        )
    rows.append(
        {
            "UniProt_ID": "ALL (pooled)",
            "n": len(df),
            "pathogenic": int((df[label_col] == 1).sum()),
            "benign": int((df[label_col] == 0).sum()),
            "roc_auc": roc_auc(df, pred_col, label_col),
            "note": "pooled across proteins; partly separability between proteins",
        }
    )
    return pd.DataFrame(rows)


def generalisation_gap(
    in_protein: pd.DataFrame,
    cross_protein: pd.DataFrame,
    pred_col: str = "prediction",
    target_col: str = "DMS_score_std",
) -> pd.DataFrame:
    """The headline honesty check: in-protein minus cross-protein Spearman.

    `in_protein` holds predictions from the position-based splits (held-out
    positions in a protein the model has labels for) and `cross_protein` the
    leave-one-protein-out predictions for the same protein.

    The brief asks for this gap to be reported whichever way it falls. A method
    that wins within a protein and loses across proteins is a result, not a bug.
    """
    a = spearman_by_protein(in_protein, pred_col, target_col).set_index("UniProt_ID")
    b = spearman_by_protein(cross_protein, pred_col, target_col).set_index("UniProt_ID")
    out = pd.DataFrame(
        {
            "in_protein": a["spearman"],
            "cross_protein": b["spearman"],
        }
    )
    out["gap"] = out["in_protein"] - out["cross_protein"]
    return out.reset_index()


def summarise(
    method: str,
    split: str,
    dms_preds: pd.DataFrame,
    clinvar_preds: pd.DataFrame | None = None,
    pred_col: str = "prediction",
    **extra,
) -> dict:
    """One flat dict of metrics for a run, ready to log to MLflow.

    `dms_preds` must already be pooled across every fold of `split`, so each
    mutation appears once with the prediction made when it was held out.
    """
    per_protein = spearman_by_protein(dms_preds, pred_col)
    metrics = {
        "method": method,
        "split": split,
        "n_mutations": len(dms_preds),
    }
    for row in per_protein.itertuples():
        key = "pooled" if row.UniProt_ID.startswith("ALL") else row.UniProt_ID
        metrics[f"spearman_{key}"] = row.spearman

    if clinvar_preds is not None and len(clinvar_preds):
        for row in roc_auc_by_protein(clinvar_preds, pred_col).itertuples():
            key = "pooled" if row.UniProt_ID.startswith("ALL") else row.UniProt_ID
            metrics[f"auc_{key}"] = row.roc_auc
        metrics["n_clinvar"] = len(clinvar_preds)

    metrics.update(extra)
    return metrics


def comparison_table(runs: list[dict]) -> pd.DataFrame:
    """Turn logged run dicts into the report's comparison table.

    Built from the log rather than typed by hand, so the table cannot drift
    from the runs it claims to describe.
    """
    df = pd.DataFrame(runs)
    front = [c for c in ("method", "split", "n_mutations") if c in df.columns]
    rest = sorted(c for c in df.columns if c not in front)
    return df[front + rest]
