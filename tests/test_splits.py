"""Tests for the splits, which are the part of this project most likely to be
quietly wrong. Run with `pytest` or `python tests/test_splits.py`.

These use synthetic data shaped like `dms_selected.csv` so they run anywhere,
with no Drive mount and no downloads.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from variantlens import splits as S  # noqa: E402
from variantlens.mutations import AMINO_ACIDS  # noqa: E402

PROTEINS = {"P53_HUMAN": 393, "PTEN_HUMAN": 403, "MSH2_HUMAN": 934}


def fake_dms(proteins=PROTEINS, per_position=19) -> pd.DataFrame:
    """A lab table with every protein mutated at every position."""
    rows = []
    for protein, length in proteins.items():
        for pos in range(1, length + 1):
            wt = AMINO_ACIDS[pos % 20]
            for mt in AMINO_ACIDS[:per_position]:
                if mt == wt:
                    continue
                rows.append(
                    {
                        "UniProt_ID": protein,
                        "mutant": f"{wt}{pos}{mt}",
                        "DMS_score_std": 0.0,
                    }
                )
    return pd.DataFrame(rows)


def fake_clinvar(proteins=PROTEINS, every=10) -> pd.DataFrame:
    rows = []
    for protein, length in proteins.items():
        for pos in range(1, length + 1, every):
            wt = AMINO_ACIDS[pos % 20]
            mt = AMINO_ACIDS[(pos + 5) % 20]
            rows.append(
                {
                    "UniProt_ID": protein,
                    "mutant": f"{wt}{pos}{mt}",
                    "pathogenic": pos % 3 == 0,
                }
            )
    return pd.DataFrame(rows)


def test_no_position_spans_two_folds():
    """The whole point of a position split."""
    s = S.make_splits(fake_dms())
    S.check(s)
    per_position = s.groupby(["UniProt_ID", "position"])["position_fold"].nunique()
    assert (per_position == 1).all()


def test_position_fold_train_and_test_share_no_position():
    dms = fake_dms()
    s = S.make_splits(dms)
    for fold in range(S.N_POSITION_FOLDS):
        train, test = S.position_fold(dms, s, fold)
        assert len(train) + len(test) == len(dms)
        for protein in PROTEINS:
            tr = set(train[train["UniProt_ID"] == protein]["position"])
            te = set(test[test["UniProt_ID"] == protein]["position"])
            assert not (tr & te), f"fold {fold}, {protein}: positions in both sides"


def test_every_fold_contains_every_protein():
    """Folds are assigned within each protein, so no fold is protein-free."""
    s = S.make_splits(fake_dms())
    for fold in range(S.N_POSITION_FOLDS):
        present = set(s[s["position_fold"] == fold]["UniProt_ID"])
        assert present == set(PROTEINS)


def test_folds_are_roughly_equal():
    s = S.make_splits(fake_dms())
    for protein, length in PROTEINS.items():
        block = s[s["UniProt_ID"] == protein]
        sizes = block.groupby("position_fold")["position"].nunique()
        assert sizes.max() - sizes.min() <= 1, f"{protein}: uneven folds {dict(sizes)}"
        assert sizes.sum() == length


def test_leave_one_protein_out():
    dms = fake_dms()
    s = S.make_splits(dms)
    for protein in PROTEINS:
        train, test = S.protein_fold(dms, s, protein)
        assert set(test["UniProt_ID"]) == {protein}
        assert protein not in set(train["UniProt_ID"])
        assert len(train) + len(test) == len(dms)


def test_splits_are_reproducible_across_processes():
    """crc32, not hash(): the seed must not depend on PYTHONHASHSEED."""
    import subprocess

    code = (
        "import sys; sys.path.insert(0, %r);"
        "sys.path.insert(0, %r);"
        "from tests.test_splits import fake_dms;"
        "from variantlens import splits as S;"
        "s = S.make_splits(fake_dms());"
        "print(int(__import__('zlib').crc32(s['position_fold'].to_numpy().tobytes())))"
        % (str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]))
    )
    root = str(Path(__file__).resolve().parents[1])
    fingerprints = set()
    for seed in ("0", "1", "random"):
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=root,
            env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"},
        )
        assert out.returncode == 0, out.stderr
        fingerprints.add(out.stdout.strip())
    assert len(fingerprints) == 1, "fold assignment changed between processes"


def test_clinvar_restricted_to_held_out_positions():
    """The leakage guard: within-protein ClinVar must avoid trained positions."""
    dms = fake_dms()
    s = S.make_splits(dms)
    clinical = fake_clinvar()

    seen = 0
    for fold in range(S.N_POSITION_FOLDS):
        kept = S.clinvar_for_position_fold(clinical, s, fold)
        seen += len(kept)
        train, _ = S.position_fold(dms, s, fold)
        trained = {
            (p, pos) for p, pos in zip(train["UniProt_ID"], train["position"])
        }
        overlap = [
            (p, pos)
            for p, pos in zip(kept["UniProt_ID"], kept["position"])
            if (p, pos) in trained
        ]
        assert not overlap, f"fold {fold}: {len(overlap)} ClinVar variants leaked"

    # Across all folds every variant is scored exactly once, so pooling the
    # predictions gives one ROC-AUC over the whole clinical set.
    assert seen == len(clinical)


def test_missing_mutation_is_an_error_not_a_silent_drop():
    dms = fake_dms()
    s = S.make_splits(dms)
    extra = pd.concat(
        [dms, pd.DataFrame([{"UniProt_ID": "P53_HUMAN", "mutant": "A1C"}])],
        ignore_index=True,
    )
    try:
        S.position_fold(extra, s, 0)
    except ValueError as e:
        assert "no fold assigned" in str(e)
    else:
        raise AssertionError("silently dropped a mutation with no fold")


def test_save_and_load_roundtrip(tmp_path=None):
    import tempfile

    tmp = Path(tmp_path or tempfile.mkdtemp())
    s = S.make_splits(fake_dms())
    path = S.save(s, tmp / "splits.csv")
    back = S.load(path)
    assert len(back) == len(s)
    assert (back["position_fold"].to_numpy() == s["position_fold"].to_numpy()).all()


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
