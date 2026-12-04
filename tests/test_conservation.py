"""Conservation features on a tiny hand-made alignment, where every answer can be checked by eye."""

import numpy as np
import pandas as pd
import pytest

from variantlens import conservation as C

# Query "MKLv": M, K, L are focus columns; lower-case v is not. Column 3 (L) is
# gapped in two of four rows, so it fails the 0.3 gap rule too. The last
# sequence holds an X and is dropped, as ProteinGym drops it.
A2M = """>Q/1-4
MKLv
>s1
MKLV
>s2
MR-V
>s3
MK-A
>s4
MXLV
"""


@pytest.fixture
def files(tmp_path):
    a2m = tmp_path / "toy.a2m"
    a2m.write_text(A2M)
    w = tmp_path / "toy.npy"
    np.save(w, np.ones(4))  # Q, s1, s2, s3 survive the filter
    return a2m, w


def test_filter_focus_and_positions(files):
    codes, w, positions = C.load_alignment(*files)
    assert codes.shape == (4, 2)          # four sequences, columns M and K
    assert list(positions) == [1, 2]      # L fails the gap rule, v is lower case


def test_weight_count_mismatch_is_refused(files, tmp_path):
    bad = tmp_path / "bad.npy"
    np.save(bad, np.ones(5))
    with pytest.raises(ValueError, match="refusing to guess"):
        C.load_alignment(files[0], bad)


def test_conserved_column_and_log_odds_sign(files):
    codes, w, positions = C.load_alignment(*files)
    prof = C.site_profile(codes, w, positions)
    # Column 1 is M in every row: the most conserved column in the alignment.
    assert prof.loc[0, "conservation"] > prof.loc[1, "conservation"]

    dms = pd.DataFrame({"UniProt_ID": ["T"] * 3, "mutant": ["M1A", "K2R", "L3P"]})
    feats = C.mutation_features(dms, {"T": prof}, {"T": "MKLV"})
    by = feats.set_index("mutant")
    assert by.loc["M1A", "log_odds"] < 0          # A never seen where M always is
    assert by.loc["K2R", "log_odds"] < 0          # R seen, but less often than K
    assert by.loc["M1A", "log_odds"] < by.loc["K2R", "log_odds"]
    # Position 3 is uncovered: no evidence, median conservation, flagged.
    assert by.loc["L3P", "covered"] == 0 and by.loc["L3P", "log_odds"] == 0
    assert by.loc["L3P", "conservation"] == pytest.approx(prof["conservation"].median())


def test_wild_type_mismatch_is_caught(files):
    codes, w, positions = C.load_alignment(*files)
    prof = C.site_profile(codes, w, positions)
    dms = pd.DataFrame({"UniProt_ID": ["T"], "mutant": ["A1M"]})
    with pytest.raises(ValueError, match="sequence has M"):
        C.mutation_features(dms, {"T": prof}, {"T": "MKLV"})
