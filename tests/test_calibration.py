"""Tests for the score-to-probability mapping.

The sign convention gets the most attention, for the reason the module itself
gives: a flipped mapping produces no error anywhere. The app would report a
pathogenic variant as benign with high confidence, and every number downstream
would still look like a number. Everything else here is arithmetic that can be
checked by hand.

Run with `pytest` or `python tests/test_calibration.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from variantlens import calibration as C  # noqa: E402


def separable(n: int = 200, seed: int = 0):
    """Tolerance-scored predictions where pathogenic variants score lower."""
    rng = np.random.default_rng(seed)
    benign = rng.normal(1.0, 0.5, n)
    pathogenic = rng.normal(-1.0, 0.5, n)
    scores = np.concatenate([benign, pathogenic])
    labels = np.concatenate([np.zeros(n), np.ones(n)])
    return scores, labels


# --- the one that matters ------------------------------------------------

def test_lower_score_means_higher_pathogenicity():
    """A worse-tolerated variant must come out *more* likely pathogenic."""
    scores, labels = separable()
    calibrator = C.fit(scores, labels)
    damaging = calibrator.probability([-2.0])[0]
    tolerated = calibrator.probability([2.0])[0]
    assert damaging > tolerated, (
        f"sign is inverted: score -2.0 gave P={damaging:.3f} but "
        f"score +2.0 gave P={tolerated:.3f}"
    )
    assert damaging > 0.5 > tolerated


def test_probability_is_monotonic_decreasing_in_score():
    scores, labels = separable()
    calibrator = C.fit(scores, labels)
    probs = calibrator.probability(np.linspace(-3, 3, 50))
    assert np.all(np.diff(probs) < 0)


def test_probabilities_stay_in_unit_interval():
    scores, labels = separable()
    calibrator = C.fit(scores, labels)
    probs = calibrator.probability(np.linspace(-500, 500, 200))
    assert probs.min() >= 0.0 and probs.max() <= 1.0


# --- refusing to fit nonsense -------------------------------------------

def test_fit_refuses_when_a_class_is_too_small():
    """PTEN has one benign variant; that must not produce a calibrator."""
    scores = np.concatenate([np.array([1.0]), np.full(167, -1.0)])
    labels = np.concatenate([np.array([0.0]), np.ones(167)])
    with pytest.raises(ValueError, match="at least"):
        C.fit(scores, labels)


def test_fit_ignores_non_finite_rows():
    scores, labels = separable(50)
    scores = np.append(scores, [np.nan, np.inf])
    labels = np.append(labels, [1.0, 0.0])
    calibrator = C.fit(scores, labels)
    assert calibrator.n_fit == 100


# --- calibration metrics -------------------------------------------------

def test_ece_is_zero_for_a_perfectly_calibrated_predictor():
    """Predict the base rate for everyone: badly ranked, perfectly calibrated."""
    labels = np.array([1.0] * 30 + [0.0] * 70)
    probs = np.full(100, 0.30)
    assert C.expected_calibration_error(probs, labels) == pytest.approx(0.0, abs=1e-9)


def test_ece_catches_overconfidence():
    """Claim 0.99 on a set that is 50% pathogenic; ECE must be about 0.49."""
    labels = np.array([1.0] * 50 + [0.0] * 50)
    probs = np.full(100, 0.99)
    assert C.expected_calibration_error(probs, labels) == pytest.approx(0.49, abs=1e-9)


def test_reliability_bins_drop_empty_bins_and_keep_every_row():
    labels = np.array([1.0] * 30 + [0.0] * 70)
    probs = np.full(100, 0.30)
    bins = C.reliability_bins(probs, labels, n_bins=10)
    assert len(bins) == 1          # everything lands in one bin
    assert bins["n"].sum() == 100  # and nothing was dropped


def test_reliability_bins_place_the_endpoints():
    probs = np.array([0.0, 1.0])
    labels = np.array([0.0, 1.0])
    bins = C.reliability_bins(probs, labels, n_bins=10)
    assert bins["n"].sum() == 2
    assert set(bins["bin"]) == {1, 10}


def test_brier_and_base_rate():
    labels = np.array([1.0, 1.0, 0.0, 0.0])
    probs = np.array([1.0, 1.0, 0.0, 0.0])
    out = C.summarise(probs, labels)
    assert out["brier"] == pytest.approx(0.0)
    assert out["base_rate"] == pytest.approx(0.5)
    assert out["n"] == 4


# --- the leakage guard ---------------------------------------------------

def test_cross_fitting_never_scores_a_group_with_its_own_calibrator():
    """Each group's probabilities must come from a fit that excluded it.

    Built so the groups disagree: group B has the opposite relationship to
    group A, so a calibrator fit on A alone gets B wrong. If cross-fitting
    leaked, B's probabilities would look right.
    """
    rng = np.random.default_rng(0)
    rows = []
    for group, shift in (("A", 0.0), ("B", 6.0)):
        for _ in range(80):
            label = rng.integers(0, 2)
            score = rng.normal(1.0 if label == 0 else -1.0, 0.4) + shift
            rows.append({"group": group, "prediction": score, "pathogenic": float(label)})
    df = pd.DataFrame(rows)

    cross = C.cross_fitted_probabilities(df, group_col="group")
    assert cross.notna().all()

    self_fit = C.fit(df["prediction"], df["pathogenic"]).probability(df["prediction"])
    # The shifted group is scored by a calibrator that never saw the shift, so
    # cross-fitted calibration must be clearly worse than the self-fit.
    cross_ece = C.expected_calibration_error(cross, df["pathogenic"])
    self_ece = C.expected_calibration_error(self_fit, df["pathogenic"])
    assert cross_ece > self_ece


def test_cross_fitting_returns_nan_for_an_unfittable_complement():
    """Two groups, benign variants only in one: the other cannot be calibrated."""
    df = pd.DataFrame(
        {
            "group": ["A"] * 40 + ["B"] * 40,
            "prediction": list(np.linspace(-2, 2, 40)) * 2,
            # Group A holds every benign variant, so holding out B leaves a
            # fittable set, but holding out A leaves pathogenic variants only.
            "pathogenic": [0.0] * 20 + [1.0] * 20 + [1.0] * 40,
        }
    )
    cross = C.cross_fitted_probabilities(df, group_col="group")
    assert cross[df["group"] == "A"].isna().all()
    assert cross[df["group"] == "B"].notna().all()


# --- persistence ---------------------------------------------------------

def test_save_and_load_roundtrip(tmp_path):
    scores, labels = separable()
    calibrator = C.fit(scores, labels)
    path = calibrator.save(tmp_path / "calibrator.json")
    loaded = C.PlattCalibrator.load(path)
    probe = np.linspace(-3, 3, 20)
    assert np.allclose(calibrator.probability(probe), loaded.probability(probe))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
