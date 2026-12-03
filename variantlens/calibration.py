"""Turn a predicted fitness score into a pathogenicity probability.

Every model in this project predicts on the z-scored DMS scale, where **higher
means the mutation is better tolerated**. The app's contract promises something
different:

    "score": float,   # 0-1, higher = more damaging

Those are opposite directions on incomparable scales, and nothing bridged them
until this module. Getting the bridge wrong is not a visible failure: the app
would show a confident number with the sign inverted, calling pathogenic
variants benign, and no error would be raised anywhere.

The mapping
-----------
Platt scaling: a logistic regression on the single predicted score, fit against
ClinVar pathogenic/benign labels.

    P(pathogenic) = sigmoid(a * (-score) + b)

Two parameters. It is the simplest thing that can work, it is monotonic, and it
can be explained in one line of a presentation. Isotonic regression would fit
the training labels better and is the usual alternative, but with 725 labelled
variants - 168 of them PTEN, of which exactly one is benign - it would mostly
fit noise.

The negation is applied here, once, for the same reason `evaluation.roc_auc`
applies it internally: callers pass the project's usual tolerance-scored
prediction and never have to remember which way round it goes.

Leakage
-------
A calibrator fit on the variants it is then scored on will look well calibrated
whatever the model does. `cross_fitted_probabilities` is the honest version:
each variant is scored by a calibrator fit only on the *other* groups, where a
group is a position fold or a protein. Report that, not a self-fit.

For the app, fit on everything (`fit`) and ship the two parameters - the app
scores proteins that are not in the training data at all, so there is no
held-out set to respect at inference time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# A fit below this many of either class is refused rather than returned. PTEN
# alone has one benign variant, which is enough to produce a confident, useless
# calibrator.
MIN_PER_CLASS = 10


@dataclass
class PlattCalibrator:
    """Two numbers and the convention they assume.

    `slope` and `intercept` apply to the **negated** score, so a larger
    `slope` means a worse-tolerated variant is called pathogenic more
    confidently.
    """

    slope: float
    intercept: float
    n_fit: int = 0
    n_pathogenic: int = 0

    def probability(self, scores) -> np.ndarray:
        """P(pathogenic) for tolerance-scored predictions. Higher = more damaging."""
        from scipy.special import expit

        x = -np.asarray(scores, dtype=float)
        # expit rather than 1/(1+exp(-z)): the explicit form overflows for
        # |z| beyond about 700 and warns, even though the limit is correct.
        return np.asarray(expit(self.slope * x + self.intercept), dtype=float)

    def to_dict(self) -> dict:
        return {
            "slope": self.slope,
            "intercept": self.intercept,
            "n_fit": self.n_fit,
            "n_pathogenic": self.n_pathogenic,
            "convention": "P(pathogenic) = sigmoid(slope * (-score) + intercept)",
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=1))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "PlattCalibrator":
        data = json.loads(Path(path).read_text())
        return cls(
            slope=float(data["slope"]),
            intercept=float(data["intercept"]),
            n_fit=int(data.get("n_fit", 0)),
            n_pathogenic=int(data.get("n_pathogenic", 0)),
        )


def fit(scores, labels, min_per_class: int = MIN_PER_CLASS) -> PlattCalibrator:
    """Fit Platt scaling. `scores` are tolerance-scored; `labels` are 1=pathogenic."""
    from sklearn.linear_model import LogisticRegression

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=float)
    ok = np.isfinite(scores) & np.isfinite(labels)
    scores, labels = scores[ok], labels[ok]

    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if min(n_pos, n_neg) < min_per_class:
        raise ValueError(
            f"need at least {min_per_class} of each class to calibrate; "
            f"got {n_pos} pathogenic and {n_neg} benign"
        )

    model = LogisticRegression()
    model.fit((-scores).reshape(-1, 1), labels)
    return PlattCalibrator(
        slope=float(model.coef_[0][0]),
        intercept=float(model.intercept_[0]),
        n_fit=len(scores),
        n_pathogenic=n_pos,
    )


def cross_fitted_probabilities(
    df: pd.DataFrame,
    group_col: str,
    score_col: str = "prediction",
    label_col: str = "pathogenic",
    min_per_class: int = MIN_PER_CLASS,
) -> pd.Series:
    """Probabilities where each group is scored by a calibrator fit on the others.

    `group_col` is `position_fold` for the in-protein question and
    `UniProt_ID` for the cross-protein one. A group whose complement has too
    few of either class gets NaN rather than a number, which is what happens
    when PTEN is the only protein left holding benign variants.
    """
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for group in df[group_col].dropna().unique():
        held_out = df[group_col] == group
        train = df[~held_out]
        try:
            calibrator = fit(train[score_col], train[label_col], min_per_class)
        except ValueError:
            continue
        out.loc[held_out] = calibrator.probability(df.loc[held_out, score_col])
    return out


def reliability_bins(probabilities, labels, n_bins: int = 10) -> pd.DataFrame:
    """Predicted probability against observed frequency, in equal-width bins.

    The report's calibration plot reads straight off this: `mean_predicted`
    on one axis, `observed` on the other, a diagonal for perfect calibration.
    Empty bins are dropped rather than shown as zero, which would draw a
    misleading point at the origin.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=float)
    ok = np.isfinite(probabilities) & np.isfinite(labels)
    probabilities, labels = probabilities[ok], labels[ok]

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # `right=True` with a nudge on the left edge so 0.0 lands in bin 1 and 1.0
    # in bin n, rather than either falling outside.
    index = np.clip(np.digitize(probabilities, edges[1:-1], right=True), 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        mask = index == b
        if not mask.any():
            continue
        rows.append(
            {
                "bin": b + 1,
                "lower": edges[b],
                "upper": edges[b + 1],
                "n": int(mask.sum()),
                "mean_predicted": float(probabilities[mask].mean()),
                "observed": float(labels[mask].mean()),
                "gap": float(labels[mask].mean() - probabilities[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(probabilities, labels, n_bins: int = 10) -> float:
    """ECE: average |predicted - observed| over bins, weighted by bin size.

    0 is perfect. A model that is accurate but overconfident scores badly here,
    which is the point - the app shows this number to a user as a probability.
    """
    bins = reliability_bins(probabilities, labels, n_bins)
    if bins.empty:
        return float("nan")
    weights = bins["n"] / bins["n"].sum()
    return float((weights * bins["gap"].abs()).sum())


def summarise(probabilities, labels, n_bins: int = 10) -> dict:
    """ECE, Brier score and base rate, ready to log next to the other metrics."""
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=float)
    ok = np.isfinite(probabilities) & np.isfinite(labels)
    probabilities, labels = probabilities[ok], labels[ok]
    if not len(probabilities):
        return {"n": 0, "ece": float("nan"), "brier": float("nan")}
    return {
        "n": int(len(probabilities)),
        "ece": expected_calibration_error(probabilities, labels, n_bins),
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "base_rate": float(labels.mean()),
        "mean_predicted": float(probabilities.mean()),
    }
