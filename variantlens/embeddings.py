"""Frozen ESM-2 embeddings for the feature-extraction baseline.

The weights never move here. ESM-2 runs once over the data, the vectors are
cached to Drive, and every fold reads them from the cache. That is what makes
this a *frozen* baseline rather than a slow fine-tune, and it is why the cache
matters: Colab sessions die, and recomputing is the expensive part.

Two ways to turn a substitution into a vector:

``difference`` (default)
    ``h_mutant[pos] - h_wild_type[pos]`` — the model's contextual
    representation of the mutated site, before and after the swap. This is
    what the October proposal promised. It costs one forward pass per
    mutation, so roughly 31k passes over the full dataset.

``wt_marginal``
    ``h_wild_type[pos]`` alone, with the substitution identity supplied
    separately by the one-hot features. One forward pass *per protein*
    instead of per mutation, so it finishes in seconds. Useful when a session
    is about to time out, and an honest ablation in its own right: does
    knowing the site matter more than modelling the swap?

Both are per-residue representations at the mutated position rather than
mean-pooled over the sequence. Mean pooling washes out a single substitution
in a 400-residue protein, which is the usual reason this baseline comes out
looking artificially weak.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .mutations import parse_mutant

MODES = ("difference", "wt_marginal")


@torch.no_grad()
def _hidden_states(
    sequences: list[str], tokenizer, model, device: str
) -> torch.Tensor:
    """Per-residue hidden states for a batch of equal-length sequences."""
    encoded = tokenizer(
        [" ".join(list(s)) for s in sequences], return_tensors="pt", padding=True
    ).to(device)
    out = model(**encoded)
    # EsmModel exposes last_hidden_state; EsmForMaskedLM hides the encoder one
    # layer down, so accept either and fail loudly on anything else.
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state.float().cpu()
    if hasattr(out, "hidden_states") and out.hidden_states:
        return out.hidden_states[-1].float().cpu()
    raise TypeError(
        "model returned no hidden states; load it with head='encoder'"
    )


def extract(
    protein: str,
    wild_type: str,
    mutants: list[str],
    tokenizer,
    model,
    device: str,
    mode: str = "difference",
    batch_size: int = 8,
    verbose: bool = True,
) -> dict[tuple[str, str], np.ndarray]:
    """Embeddings for one protein's mutations, keyed by (protein, mutant).

    `wild_type` is the protein's reference sequence; every mutant string must
    agree with it at its own position, which is checked before any compute
    happens rather than after twenty minutes of it.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    parsed = [parse_mutant(m) for m in mutants]
    bad = [
        m
        for m, (wt, pos, _) in zip(mutants, parsed)
        if not (1 <= pos <= len(wild_type)) or wild_type[pos - 1] != wt
    ]
    if bad:
        raise ValueError(
            f"{len(bad)} mutant(s) disagree with the {protein} sequence, "
            f"e.g. {bad[0]}. The numbering is off; fix that before embedding."
        )

    wt_states = _hidden_states([wild_type], tokenizer, model, device)[0]

    if mode == "wt_marginal":
        # One pass, already done. Index +1 skips the <cls> token.
        return {
            (protein, m): wt_states[pos].numpy().astype(np.float16)
            for m, (_, pos, _) in zip(mutants, parsed)
        }

    out: dict[tuple[str, str], np.ndarray] = {}
    for start in range(0, len(mutants), batch_size):
        chunk = mutants[start : start + batch_size]
        chunk_parsed = parsed[start : start + batch_size]

        sequences = []
        for _, pos, mt in chunk_parsed:
            seq = list(wild_type)
            seq[pos - 1] = mt
            sequences.append("".join(seq))

        states = _hidden_states(sequences, tokenizer, model, device)
        for row, (m, (_, pos, _)) in enumerate(zip(chunk, chunk_parsed)):
            delta = states[row, pos] - wt_states[pos]
            out[(protein, m)] = delta.numpy().astype(np.float16)

        if verbose and start and start % (batch_size * 50) == 0:
            print(f"    {start:,} / {len(mutants):,}")

    return out


def save(cache: dict[tuple[str, str], np.ndarray], path: str | Path) -> Path:
    """Write an embedding cache to a single .npz.

    Keys are stored as ``protein|mutant`` strings, since npz keys must be
    strings. float16 halves the file for no measurable loss on this task.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = {f"{protein}|{mutant}": vec for (protein, mutant), vec in cache.items()}
    np.savez_compressed(path, **flat)
    return path


def load(path: str | Path) -> dict[tuple[str, str], np.ndarray]:
    """Read a cache written by `save`."""
    with np.load(path) as data:
        out = {}
        for key in data.files:
            protein, mutant = key.split("|", 1)
            out[(protein, mutant)] = data[key]
    return out


def dimension(cache: dict[tuple[str, str], np.ndarray]) -> int:
    """Embedding width, for a sanity check against the model size."""
    if not cache:
        raise ValueError("empty cache")
    return len(next(iter(cache.values())))
