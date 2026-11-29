"""Tests for the frozen-embedding extraction.

These use a stub standing in for ESM-2, so they run in a second and need no
download. The stub returns a deterministic vector per (residue, position),
which is enough to check the mechanics: that the mutated position is the one
being read, that a substitution actually changes the vector, and that bad
numbering is refused before any compute happens.

The real model is exercised separately; what can go wrong here is indexing,
not arithmetic.

Run with `pytest` or `python tests/test_embeddings.py`.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from variantlens import embeddings as EM  # noqa: E402
from variantlens.mutations import AA_TO_INDEX  # noqa: E402

DIM = 8
WT = "MKTAYIAKQRQISFVKSHFSRQ"


class StubTokenizer:
    """Mimics just enough of the HF tokenizer interface."""

    mask_token = "<mask>"

    def __call__(self, sequences, return_tensors=None, padding=None):
        rows = [s.split(" ") for s in sequences]
        width = max(len(r) for r in rows) + 2  # <cls> and <eos>
        ids = torch.zeros((len(rows), width), dtype=torch.long)
        for i, residues in enumerate(rows):
            for j, aa in enumerate(residues):
                ids[i, j + 1] = AA_TO_INDEX.get(aa, 0) + 1
        return _Batch({"input_ids": ids})


class _Batch(dict):
    def to(self, device):
        return self


class StubModel:
    """Returns a hidden state determined by the residue and its position."""

    def __call__(self, input_ids=None, **kwargs):
        batch, width = input_ids.shape
        states = torch.zeros((batch, width, DIM))
        for i in range(batch):
            for j in range(width):
                token = int(input_ids[i, j])
                states[i, j, 0] = token
                states[i, j, 1] = j
                states[i, j, 2] = token * j
        return _Output(states)


class _Output:
    def __init__(self, states):
        self.last_hidden_state = states


def _extract(mutants, mode="difference"):
    return EM.extract(
        "TEST", WT, mutants, StubTokenizer(), StubModel(), "cpu",
        mode=mode, verbose=False,
    )


def test_difference_is_zero_only_where_nothing_changed():
    """A real substitution must move the vector at its own position."""
    out = _extract(["M1A"])
    vector = out[("TEST", "M1A")].astype(np.float32)
    assert np.abs(vector).sum() > 0, "substitution produced an all-zero difference"


def test_distinct_substitutions_give_distinct_vectors():
    out = _extract(["A4C", "A4D", "A4E"])
    vectors = np.stack([out[("TEST", m)] for m in ("A4C", "A4D", "A4E")])
    assert len(np.unique(vectors, axis=0)) == 3


def test_reads_the_mutated_position_not_a_fixed_one():
    """Two mutations to the same residue at different positions must differ."""
    out = _extract(["K2A", "A4C"])
    assert not np.allclose(out[("TEST", "K2A")], out[("TEST", "A4C")])


def test_wt_marginal_depends_on_position_only():
    """Same position, different substitution: identical, by design."""
    out = _extract(["A4C", "A4D"], mode="wt_marginal")
    assert np.allclose(out[("TEST", "A4C")], out[("TEST", "A4D")])
    other = _extract(["K2A"], mode="wt_marginal")
    assert not np.allclose(out[("TEST", "A4C")], other[("TEST", "K2A")])


def test_bad_numbering_is_refused_before_compute():
    try:
        _extract(["W1A"])  # position 1 is M, not W
    except ValueError as e:
        assert "disagree with the TEST sequence" in str(e)
    else:
        raise AssertionError("accepted a mutation that contradicts the sequence")


def test_out_of_range_position_is_refused():
    try:
        _extract([f"M{len(WT) + 50}A"])
    except ValueError as e:
        assert "disagree" in str(e)
    else:
        raise AssertionError("accepted a position past the end of the sequence")


def test_unknown_mode_is_refused():
    try:
        _extract(["M1A"], mode="mean_pooled")
    except ValueError as e:
        assert "mode must be one of" in str(e)
    else:
        raise AssertionError("accepted an unknown mode")


def test_batching_does_not_change_results():
    mutants = ["M1A", "K2A", "T3A", "A4C", "Y5A", "I6A", "A7C"]
    one = EM.extract("TEST", WT, mutants, StubTokenizer(), StubModel(), "cpu",
                     batch_size=1, verbose=False)
    many = EM.extract("TEST", WT, mutants, StubTokenizer(), StubModel(), "cpu",
                      batch_size=4, verbose=False)
    for m in mutants:
        assert np.allclose(one[("TEST", m)], many[("TEST", m)]), f"{m} differs"


def test_save_load_roundtrip():
    out = _extract(["M1A", "K2A"])
    with tempfile.TemporaryDirectory() as tmp:
        path = EM.save(out, Path(tmp) / "emb.npz")
        back = EM.load(path)
    assert set(back) == set(out)
    for key in out:
        assert np.allclose(back[key], out[key])


def test_dimension_reports_width():
    out = _extract(["M1A"])
    assert EM.dimension(out) == DIM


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
