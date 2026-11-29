"""Running a method across the shared folds and pooling its predictions.

Every method — zero-shot, one-hot, frozen embeddings, LoRA — is run through
here, so each one sees exactly the same folds. Track B can use these runners
for the LoRA model too; `fit_predict` is any callable with the signature

    fit_predict(train_df, test_df) -> array of predictions for test_df

Predictions are pooled across folds, so each mutation appears once, predicted
by a model that did not train on its position (or its protein). That pooled
frame is what goes to `evaluation`.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from . import splits as S

FitPredict = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def run_position_folds(
    dms: pd.DataFrame,
    splits: pd.DataFrame,
    fit_predict: FitPredict,
    n_folds: int | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Fit on each position fold's training side, predict its held-out side.

    Returns `dms` with a `prediction` column and the fold each row was
    predicted in. Every mutation is predicted exactly once.
    """
    n_folds = n_folds or int(splits["position_fold"].max()) + 1
    parts = []
    for fold in range(n_folds):
        train, test = S.position_fold(dms, splits, fold)
        preds = np.asarray(fit_predict(train, test), dtype=float)
        if len(preds) != len(test):
            raise ValueError(
                f"fold {fold}: got {len(preds)} predictions for {len(test)} rows"
            )
        out = test.copy()
        out["prediction"] = preds
        out["fold"] = fold
        parts.append(out)
        if verbose:
            print(f"  position fold {fold}: train {len(train):,}  test {len(test):,}")

    pooled = pd.concat(parts, ignore_index=True)
    if len(pooled) != len(dms):
        raise AssertionError(
            f"pooled {len(pooled)} predictions for {len(dms)} mutations"
        )
    return pooled


def run_protein_folds(
    dms: pd.DataFrame,
    splits: pd.DataFrame,
    fit_predict: FitPredict,
    verbose: bool = True,
) -> pd.DataFrame:
    """Leave-one-protein-out: train on two proteins, predict the third."""
    parts = []
    for protein in sorted(splits["UniProt_ID"].unique()):
        train, test = S.protein_fold(dms, splits, protein)
        preds = np.asarray(fit_predict(train, test), dtype=float)
        if len(preds) != len(test):
            raise ValueError(
                f"{protein}: got {len(preds)} predictions for {len(test)} rows"
            )
        out = test.copy()
        out["prediction"] = preds
        out["fold"] = protein
        parts.append(out)
        if verbose:
            print(f"  hold out {protein}: train {len(train):,}  test {len(test):,}")

    pooled = pd.concat(parts, ignore_index=True)
    if len(pooled) != len(dms):
        raise AssertionError(
            f"pooled {len(pooled)} predictions for {len(dms)} mutations"
        )
    return pooled


def attach_clinvar_predictions(
    clinical: pd.DataFrame,
    dms_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Join pooled predictions onto the ClinVar table.

    Only variants that also appear in the lab data get a prediction here, which
    is most of them for the assays we chose. Variants with no prediction are
    dropped and the count is reported, rather than being silently scored as
    zero.

    For a within-protein evaluation, pass `clinical` through
    `splits.clinvar_for_position_fold` *first*, fold by fold, or this will
    happily score variants whose position the model trained on.
    """
    key = ["UniProt_ID", "mutant"]
    preds = dms_predictions[key + ["prediction"]].drop_duplicates(key)
    merged = clinical.merge(preds, on=key, how="left")
    missing = int(merged["prediction"].isna().sum())
    if missing:
        print(
            f"  {missing} of {len(merged)} ClinVar variants have no lab "
            "measurement and are not scored"
        )
    return merged.dropna(subset=["prediction"]).reset_index(drop=True)
