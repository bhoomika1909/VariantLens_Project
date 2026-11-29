"""Tests for metrics, cross-validation runners and baseline features.

The sign convention is the thing most likely to be got wrong silently, so it
gets the most attention here: a flipped sign turns an AUC of 0.85 into 0.15,
which reads as a broken model rather than a broken line of code.

Run with `pytest` or `python tests/test_evaluation.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from variantlens import baselines as B  # noqa: E402
from variantlens import crossval as CV  # noqa: E402
from variantlens import evaluation as E  # noqa: E402
from variantlens import splits as S  # noqa: E402
from variantlens.mutations import AMINO_ACIDS  # noqa: E402

PROTEINS = {"P53_HUMAN": 393, "PTEN_HUMAN": 403, "MSH2_HUMAN": 934}


def synthetic_dms(seed: int = 0) -> pd.DataFrame:
    """Lab data where the true score is a learnable function of the mutation.

    Score depends on BLOSUM62 and on the mutant residue, plus noise, so a
    one-hot ridge should recover a clear positive Spearman while a constant
    predictor should not.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for protein, length in PROTEINS.items():
        for pos in range(1, length + 1, 3):
            wt = AMINO_ACIDS[pos % 20]
            for mt in AMINO_ACIDS[:6]:
                if mt == wt:
                    continue
                signal = 0.4 * B.blosum62(wt, mt) - 0.3 * AMINO_ACIDS.index(mt)
                rows.append(
                    {
                        "UniProt_ID": protein,
                        "mutant": f"{wt}{pos}{mt}",
                        "DMS_score_std": signal + rng.normal(0, 1.0),
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- metrics

def test_spearman_is_nan_on_degenerate_input():
    assert np.isnan(E.spearman([1, 2, 3], [5, 5, 5]))
    assert np.isnan(E.spearman([1], [1]))


def test_spearman_sign():
    y = [1.0, 2.0, 3.0, 4.0]
    assert E.spearman(y, y) == 1.0
    assert E.spearman(y, [-v for v in y]) == -1.0


def test_roc_auc_follows_the_tolerance_convention():
    """prediction high = tolerated, so pathogenic variants must score low."""
    df = pd.DataFrame(
        {
            "UniProt_ID": ["P53_HUMAN"] * 100,
            "pathogenic": [1] * 50 + [0] * 50,
            # Damaging variants get low (negative) tolerance scores.
            "prediction": list(np.linspace(-3, -1, 50)) + list(np.linspace(1, 3, 50)),
        }
    )
    auc = E.roc_auc(df)
    assert auc > 0.99, f"expected ~1.0, got {auc}; sign convention is inverted"


def test_roc_auc_is_nan_with_one_class():
    df = pd.DataFrame({"pathogenic": [1, 1, 1], "prediction": [0.1, 0.2, 0.3]})
    assert np.isnan(E.roc_auc(df))


def test_imbalanced_protein_is_marked_not_scored():
    """PTEN has 1 benign variant against 167 pathogenic; refuse to report it."""
    df = pd.DataFrame(
        {
            "UniProt_ID": ["PTEN_HUMAN"] * 40 + ["P53_HUMAN"] * 40,
            "pathogenic": [1] * 39 + [0] * 1 + [1] * 20 + [0] * 20,
            "prediction": list(np.random.default_rng(0).normal(size=80)),
        }
    )
    table = E.roc_auc_by_protein(df).set_index("UniProt_ID")
    assert np.isnan(table.loc["PTEN_HUMAN", "roc_auc"])
    assert "rarer class" in table.loc["PTEN_HUMAN", "note"]
    assert not np.isnan(table.loc["P53_HUMAN", "roc_auc"])


def test_generalisation_gap_arithmetic():
    base = {"UniProt_ID": ["P53_HUMAN"] * 20}
    y = list(np.linspace(0, 1, 20))
    in_protein = pd.DataFrame({**base, "DMS_score_std": y, "prediction": y})
    cross = pd.DataFrame({**base, "DMS_score_std": y, "prediction": y[::-1]})
    gap = E.generalisation_gap(in_protein, cross).set_index("UniProt_ID")
    assert gap.loc["P53_HUMAN", "in_protein"] == 1.0
    assert gap.loc["P53_HUMAN", "cross_protein"] == -1.0
    assert gap.loc["P53_HUMAN", "gap"] == 2.0


def test_summarise_is_flat_and_loggable():
    dms = synthetic_dms()
    dms["prediction"] = dms["DMS_score_std"]
    out = E.summarise("test_method", "position", dms)
    assert out["method"] == "test_method"
    assert out["spearman_P53_HUMAN"] > 0.9
    for key, value in out.items():
        assert isinstance(value, (str, int, float)), f"{key} is not loggable"


# ---------------------------------------------------------------- crossval

def test_position_folds_predict_each_mutation_exactly_once():
    dms = synthetic_dms()
    s = S.make_splits(dms)
    pooled = CV.run_position_folds(dms, s, B.constant(), verbose=False)
    assert len(pooled) == len(dms)
    assert not pooled.duplicated(["UniProt_ID", "mutant"]).any()


def test_fit_predict_never_sees_a_test_position_in_training():
    """Guards the runner itself, not just the split table."""
    dms = synthetic_dms()
    s = S.make_splits(dms)
    seen = []

    def spy(train, test):
        tr = set(zip(train["UniProt_ID"], train["position"]))
        te = set(zip(test["UniProt_ID"], test["position"]))
        seen.append(tr & te)
        return np.zeros(len(test))

    CV.run_position_folds(dms, s, spy, verbose=False)
    assert all(not overlap for overlap in seen), "a test position was in training"


def test_protein_folds_hold_out_whole_proteins():
    dms = synthetic_dms()
    s = S.make_splits(dms)
    seen = []

    def spy(train, test):
        seen.append((set(train["UniProt_ID"]), set(test["UniProt_ID"])))
        return np.zeros(len(test))

    pooled = CV.run_protein_folds(dms, s, spy, verbose=False)
    assert len(pooled) == len(dms)
    for train_proteins, test_proteins in seen:
        assert not (train_proteins & test_proteins)


def test_wrong_prediction_count_is_rejected():
    dms = synthetic_dms()
    s = S.make_splits(dms)
    try:
        CV.run_position_folds(dms, s, lambda tr, te: np.zeros(3), verbose=False)
    except ValueError as e:
        assert "predictions for" in str(e)
    else:
        raise AssertionError("accepted a wrong-length prediction array")


# ---------------------------------------------------------------- baselines

def test_blosum62_matches_known_values():
    assert B.blosum62("A", "A") == 4
    assert B.blosum62("W", "W") == 11
    assert B.blosum62("C", "C") == 9
    assert B.blosum62("R", "K") == 2
    assert B.blosum62("W", "D") == -4


def test_blosum62_is_symmetric_and_complete():
    for a in AMINO_ACIDS:
        for b in AMINO_ACIDS:
            assert B.blosum62(a, b) == B.blosum62(b, a), f"{a}/{b} asymmetric"


def test_onehot_features_shape_and_content():
    dms = synthetic_dms().head(5)
    lengths = B.protein_lengths(dms)
    X = B.onehot_features(dms, lengths)
    assert X.shape == (5, 41)
    # exactly one wild-type and one mutant residue set per row
    assert (X[:, :20].sum(axis=1) == 1).all()
    assert (X[:, 20:40].sum(axis=1) == 1).all()
    assert ((X[:, 40] >= 0) & (X[:, 40] <= 1)).all()

    X_blosum = B.onehot_features(dms, lengths, with_blosum=True)
    assert X_blosum.shape == (5, 42)


def test_onehot_carries_no_protein_identity():
    """Features must transfer across proteins, so nothing may name the protein."""
    dms = synthetic_dms()
    lengths = B.protein_lengths(dms)
    same_mutation = pd.DataFrame(
        {
            "UniProt_ID": ["P53_HUMAN", "PTEN_HUMAN"],
            "mutant": ["A100C", "A100C"],
        }
    )
    X = B.onehot_features(same_mutation, {"P53_HUMAN": 400, "PTEN_HUMAN": 400})
    assert np.allclose(X[0], X[1]), "features differ by protein alone"


def test_ridge_beats_constant_within_a_protein():
    """End to end: splits, runner, ridge, metrics."""
    dms = synthetic_dms()
    s = S.make_splits(dms)
    lengths = B.protein_lengths(dms)

    def features(df):
        return B.onehot_features(df, lengths, with_blosum=False)

    ridge_preds = CV.run_position_folds(dms, s, B.ridge(features), verbose=False)
    flat_preds = CV.run_position_folds(dms, s, B.constant(), verbose=False)

    ridge_rho = E.spearman(ridge_preds["DMS_score_std"], ridge_preds["prediction"])
    assert ridge_rho > 0.3, f"ridge learned nothing: rho={ridge_rho}"

    # The constant baseline predicts each fold's training mean, so pooled
    # predictions take a handful of near-identical values rather than one.
    # Spearman is therefore defined but must be indistinguishable from zero.
    flat_rho = E.spearman(flat_preds["DMS_score_std"], flat_preds["prediction"])
    assert np.isnan(flat_rho) or abs(flat_rho) < 0.05, (
        f"constant baseline should carry no signal, got rho={flat_rho}"
    )


def test_missing_embedding_is_an_error():
    dms = synthetic_dms().head(3)
    try:
        B.embedding_features(dms, {})
    except KeyError as e:
        assert "cached embedding" in str(e)
    else:
        raise AssertionError("accepted an empty embedding cache")


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print("\nall passed" if not failures else f"\n{failures} failure(s)")
    sys.exit(1 if failures else 0)
