"""Parsing of mutation strings such as "R175H".

Every notebook needs this, so it lives in one place. ProteinGym writes single
substitutions as <wild-type><1-based position><mutant>, e.g. "R175H".
Multi-mutants are written with a colon ("A10B:C20D") and are out of scope.
"""

from __future__ import annotations

# The 20 standard amino acids, in the fixed order used by every heatmap column
# and one-hot encoding in this project. Do not reorder: saved arrays depend on it.
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

AA_TO_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


def parse_mutant(mutant: str) -> tuple[str, int, str]:
    """Split "R175H" into ("R", 175, "H").

    Raises ValueError on multi-mutants or anything that does not parse, rather
    than returning something plausible but wrong.
    """
    m = mutant.strip()
    if ":" in m:
        raise ValueError(f"multi-mutant not supported: {mutant!r}")
    if len(m) < 3:
        raise ValueError(f"cannot parse mutant: {mutant!r}")
    wt, pos_str, mt = m[0], m[1:-1], m[-1]
    if wt not in AA_TO_INDEX or mt not in AA_TO_INDEX:
        raise ValueError(f"unknown amino acid in mutant: {mutant!r}")
    if not pos_str.isdigit():
        raise ValueError(f"cannot parse position in mutant: {mutant!r}")
    return wt, int(pos_str), mt


def position_of(mutant: str) -> int:
    """The 1-based residue position of a single substitution."""
    return parse_mutant(mutant)[1]


def positions_of(mutants) -> list[int]:
    """Vectorised `position_of` for a column of mutant strings."""
    return [position_of(m) for m in mutants]


def check_against_sequence(mutant: str, sequence: str) -> bool:
    """True if `sequence` really has the wild-type residue at that position.

    Use this whenever mutations and a sequence come from different sources, for
    example ClinVar variants against the ProteinGym target sequence. A silent
    numbering offset is one of the easiest ways to get wrong results that still
    look reasonable.
    """
    wt, pos, _ = parse_mutant(mutant)
    if not 1 <= pos <= len(sequence):
        return False
    return sequence[pos - 1] == wt
