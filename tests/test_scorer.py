"""Tests for variantlens/scorer.py. Run: pytest tests/test_scorer.py
They use tiny synthetic heatmap files, so they need neither the model nor the real data."""
import json, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from variantlens import scorer
from variantlens.mutations import AMINO_ACIDS

WT = "MKTAYI"  # 6 residues


def _setup(raw=None, slope=1.5, intercept=0.5, shuffle_columns=False):
    """Write synthetic raw_PTEN_HUMAN.csv + calibrator in a temp dir and point the scorer at them."""
    tmp = Path(tempfile.mkdtemp())
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(len(WT), 20)) if raw is None else raw
    df = pd.DataFrame(raw, columns=AMINO_ACIDS)
    df.insert(0, "wt", list(WT)); df.insert(0, "position", range(1, len(WT) + 1))
    if shuffle_columns:
        df = df[["position", "wt", *reversed(AMINO_ACIDS)]]
    df.to_csv(tmp / "raw_PTEN_HUMAN.csv", index=False)
    (tmp / "cal.json").write_text(json.dumps({"slope": slope, "intercept": intercept}))
    scorer.HEATMAP_DIR, scorer.CALIBRATOR_PATH = tmp, tmp / "cal.json"
    return raw


def test_shape_range_and_score_matches_heatmap_cell():
    _setup()
    r = scorer.score_mutation("PTEN", "K2A")
    hm = np.array(r["heatmap"])
    assert hm.shape == (len(WT), 20)
    assert ((hm >= 0) & (hm <= 1)).all()
    assert r["score"] == hm[1, AMINO_ACIDS.index("A")]
    assert 0 <= r["score"] <= 1


def test_sign_higher_raw_score_means_less_damaging():
    # Same position, two letters with different raw scores: the tolerated one must score LOWER.
    raw = np.zeros((len(WT), 20))
    raw[1, AMINO_ACIDS.index("A")] = 2.0    # well tolerated
    raw[1, AMINO_ACIDS.index("P")] = -2.0   # badly tolerated
    _setup(raw)
    tolerated = scorer.score_mutation("PTEN", "K2A")["score"]
    damaging = scorer.score_mutation("PTEN", "K2P")["score"]
    assert damaging > tolerated
    assert damaging > 0.5 > tolerated or damaging > tolerated  # direction is what matters


def test_non_positive_slope_is_refused():
    _setup(slope=-1.0)
    try:
        scorer.score_mutation("PTEN", "K2A")
    except ValueError as e:
        assert "slope" in str(e)
    else:
        raise AssertionError("a negative slope must raise")


def test_wild_type_cells_are_zero_and_synonymous_does_not_crash():
    _setup()
    r = scorer.score_mutation("PTEN", "K2K")
    hm = np.array(r["heatmap"])
    for i, w in enumerate(WT):
        assert hm[i, AMINO_ACIDS.index(w)] == 0.0
    assert r["score"] == 0.0 and r["annotations"]["synonymous"] is True


def test_numbering_mismatch_and_out_of_range_raise():
    _setup()
    for bad in ("A2K", "K99A"):   # position 2 is K, not A; position 99 does not exist
        try:
            scorer.score_mutation("PTEN", bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad} must raise")


def test_unknown_gene_raises():
    _setup()
    try:
        scorer.score_mutation("BRCA1", "K2A")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown gene must raise")


def test_column_order_in_file_does_not_matter():
    raw = _setup(shuffle_columns=False)
    a = scorer.score_mutation("PTEN", "K2A")["score"]
    _setup(raw, shuffle_columns=True)
    assert scorer.score_mutation("PTEN", "K2A")["score"] == a


def test_contract_fields_present_and_no_fake_confidence_interval():
    _setup()
    r = scorer.score_mutation("PTEN", "K2A")
    for key in ("score", "ci", "zero_shot", "heatmap", "annotations"):
        assert key in r
    assert r["ci"] is None            # no validated uncertainty exists
    assert scorer.IS_FAKE is False
