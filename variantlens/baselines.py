"""Baseline features and estimators.

Two baselines from the brief, both scored on the same folds as everything else:

* **One-hot** — wild-type residue, mutant residue, relative position. No
  protein language model at all, so it is the floor the rest must clear.
* **Frozen embeddings** — ESM-2 run once as a fixed feature extractor, with
  ridge or gradient boosting on top. The weights never move.

`BLOSUM62` is here too, as an optional extra feature for the conservation
ablation. It costs one column and no compute, so wiring it in now keeps that
experiment cheap if the schedule allows it.

Features are built per mutation and never from the test set, so a fit_predict
built here can be handed straight to `crossval`.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .mutations import AA_TO_INDEX, AMINO_ACIDS, parse_mutant

# BLOSUM62, in its standard published row order rather than this project's
# alphabetical one, so it can be checked line by line against the NCBI table.
_B62_ORDER = "ARNDCQEGHILKMFPSTWYV"
_B62_ROWS = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""

BLOSUM62: dict[tuple[str, str], int] = {}
for _i, _line in enumerate(_B62_ROWS.strip().splitlines()):
    for _j, _value in enumerate(_line.split()):
        BLOSUM62[(_B62_ORDER[_i], _B62_ORDER[_j])] = int(_value)


def blosum62(wt: str, mt: str) -> int:
    """Substitution score for one residue swap. Higher means more conservative."""
    return BLOSUM62[(wt, mt)]


def protein_lengths(dms: pd.DataFrame) -> dict[str, int]:
    """Longest observed position per protein.

    A stand-in for the true sequence length, used only to make position a
    relative number that transfers across proteins. Pass real lengths from
    `selected_experiments.csv` when you have them; for assays that cover the
    whole protein the two agree.
    """
    positions = dms.copy()
    if "position" not in positions.columns:
        positions["position"] = [parse_mutant(m)[1] for m in positions["mutant"]]
    return positions.groupby("UniProt_ID")["position"].max().to_dict()


def onehot_features(
    df: pd.DataFrame,
    lengths: dict[str, int],
    with_blosum: bool = False,
) -> np.ndarray:
    """Wild-type one-hot, mutant one-hot, relative position, optional BLOSUM62.

    Deliberately carries no information about *which* protein a mutation is in,
    so the same feature space works for leave-one-protein-out. Absolute
    position is excluded for the same reason: position 175 means nothing in
    common across three different proteins.
    """
    n_aa = len(AMINO_ACIDS)
    width = 2 * n_aa + 1 + (1 if with_blosum else 0)
    out = np.zeros((len(df), width), dtype=np.float32)

    for row, mutant in enumerate(df["mutant"]):
        wt, pos, mt = parse_mutant(mutant)
        out[row, AA_TO_INDEX[wt]] = 1.0
        out[row, n_aa + AA_TO_INDEX[mt]] = 1.0
        length = lengths.get(df["UniProt_ID"].iloc[row], 1) or 1
        out[row, 2 * n_aa] = pos / length
        if with_blosum:
            out[row, 2 * n_aa + 1] = blosum62(wt, mt) / 4.0  # roughly unit scale

    return out


def embedding_features(
    df: pd.DataFrame,
    embeddings: dict[tuple[str, str], np.ndarray],
) -> np.ndarray:
    """Look up precomputed per-mutation embeddings.

    `embeddings` maps ``(UniProt_ID, mutant)`` to a vector, normally the
    mutant-minus-wild-type difference at the mutated position. Computing them
    is a separate, cacheable step: ESM-2 runs once over the data, the vectors
    go to Drive, and every fold reads them from there.
    """
    missing = [
        (p, m)
        for p, m in zip(df["UniProt_ID"], df["mutant"])
        if (p, m) not in embeddings
    ]
    if missing:
        raise KeyError(
            f"{len(missing)} mutation(s) have no cached embedding, "
            f"e.g. {missing[0]}. Recompute the cache for this data."
        )
    return np.stack(
        [embeddings[(p, m)] for p, m in zip(df["UniProt_ID"], df["mutant"])]
    ).astype(np.float32)


def ridge(
    feature_fn: Callable[[pd.DataFrame], np.ndarray],
    alpha: float = 1.0,
    target: str = "DMS_score_std",
):
    """A fit_predict closure for `crossval`, backed by ridge regression."""
    from sklearn.linear_model import Ridge

    def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        model = Ridge(alpha=alpha)
        model.fit(feature_fn(train), train[target].to_numpy())
        return model.predict(feature_fn(test))

    return fit_predict


def gbm(
    feature_fn: Callable[[pd.DataFrame], np.ndarray],
    target: str = "DMS_score_std",
    seed: int = 0,
    **kwargs,
):
    """A fit_predict closure backed by gradient boosting."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        model = HistGradientBoostingRegressor(random_state=seed, **kwargs)
        model.fit(feature_fn(train), train[target].to_numpy())
        return model.predict(feature_fn(test))

    return fit_predict


def constant(target: str = "DMS_score_std"):
    """Predict the training mean for everything.

    The true floor. Its Spearman is undefined, which is the point: any method
    that cannot clearly beat this is not doing anything.
    """

    def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        return np.full(len(test), float(train[target].mean()))

    return fit_predict
