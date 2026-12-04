"""Conservation features from the multiple sequence alignments ProteinGym ships.

An alignment lines up thousands of natural relatives of a protein, one per row.
Reading down one column shows which amino acids evolution has allowed at that
position. Two numbers come out of it per mutation:

* ``conservation`` - how fixed the position is, 1 minus the normalised Shannon
  entropy of its column. 1 means one amino acid everywhere, 0 means all twenty
  equally often. It is the same for every substitution at a position.
* ``log_odds`` - log f(mutant) minus log f(wild type) in that column. Negative
  means relatives almost never carry the new residue where the protein carries
  the old one. This is a classic site-independent score and needs no labels.

Both come from natural sequences only, never from DMS or ClinVar labels, so
they can be used on every split without leaking anything.

Choices made here, each one stated so it can be defended:

* **Sequence weights are ProteinGym's own** (theta = 0.2). Near-duplicate
  sequences would otherwise dominate a column. The weights cover the sequences
  that survive ProteinGym's filter, which drops any sequence holding a letter
  outside the twenty amino acids; `load_alignment` applies the same filter and
  refuses to continue unless the counts match exactly.
* **Focus columns** are the query's upper-case positions whose gap fraction is
  at most 0.3 - ProteinGym's rule, and it reproduces their published coverage
  (`MSA_num_cov`) exactly. Positions outside them are *uncovered*.
* **Pseudocount of 1** on every amino acid, so an unseen residue has a finite
  log frequency. Gaps are not counted as a residue.
* **Uncovered positions** get ``covered = 0``, ``log_odds = 0`` (no evidence
  either way) and the protein's median conservation. All three fills use the
  alignment alone, never labels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .mutations import AMINO_ACIDS, parse_mutant

GAP = len(AMINO_ACIDS)  # code 20
FOCUS_MAX_GAP_FRACTION = 0.3
PSEUDOCOUNT = 1.0


def read_a2m(path: str | Path) -> tuple[list[str], dict[str, str]]:
    """Names in first-seen order, and the last sequence seen under each name."""
    order: list[str] = []
    seqs: dict[str, str] = {}
    name, buf = None, []

    def flush():
        if name is None:
            return
        if name not in seqs:
            order.append(name)
        seqs[name] = "".join(buf)

    with open(path) as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith(">"):
                flush()
                name, buf = line[1:], []
            else:
                buf.append(line.strip())
    flush()
    return order, seqs


def load_alignment(a2m: str | Path, weights: str | Path):
    """Encoded focus columns, sequence weights, and the residue number of each column.

    Returns ``(codes, w, positions)`` where ``codes`` is sequences x focus
    columns of integers 0-19 (amino acids, this project's alphabetical order)
    or 20 (gap).
    """
    order, seqs = read_a2m(a2m)
    query_name = order[0]
    query = seqs[query_name].replace(".", "-")

    # Residue number of the query's first character, from a header like
    # "P53_HUMAN/1-393". Default 1 if the header carries no range.
    start = 1
    if "/" in query_name:
        start = int(query_name.rsplit("/", 1)[1].split("-")[0])

    table = np.array(
        [list(seqs[n].replace(".", "-").upper()) for n in order], dtype="<U1"
    )
    if table.shape[1] != len(query):
        raise ValueError(f"{a2m}: rows are not all the length of the query")

    gap_fraction = (table == "-").mean(axis=0)
    focus = np.array([c.isupper() for c in query]) & (
        gap_fraction <= FOCUS_MAX_GAP_FRACTION
    )

    valid = np.isin(table, list(AMINO_ACIDS) + ["-"])
    keep = valid.all(axis=1)
    w = np.load(weights, allow_pickle=False)
    if int(keep.sum()) != len(w):
        raise ValueError(
            f"{a2m}: {int(keep.sum())} sequences survive the filter but "
            f"{Path(weights).name} has {len(w)} weights; refusing to guess the order"
        )

    lookup = {aa: i for i, aa in enumerate(AMINO_ACIDS)} | {"-": GAP}
    kept = table[keep][:, focus]
    codes = np.vectorize(lookup.__getitem__, otypes=[np.uint8])(kept)

    # The query has no gaps in its own row, so column i is residue start + i.
    residue = np.cumsum([c != "-" for c in query]) - 1 + start
    return codes, w.astype(float), residue[focus]


def site_profile(codes: np.ndarray, w: np.ndarray, positions: np.ndarray) -> pd.DataFrame:
    """Weighted amino-acid frequencies and conservation, one row per focus column."""
    n_aa = len(AMINO_ACIDS)
    rows = []
    for j, pos in enumerate(positions):
        counts = np.bincount(codes[:, j], weights=w, minlength=n_aa + 1)[:n_aa]
        freq = (counts + PSEUDOCOUNT) / (counts.sum() + PSEUDOCOUNT * n_aa)
        entropy = -(freq * np.log(freq)).sum()
        row = {"position": int(pos), "conservation": 1.0 - entropy / np.log(n_aa)}
        row.update({f"f_{aa}": f for aa, f in zip(AMINO_ACIDS, freq)})
        rows.append(row)
    return pd.DataFrame(rows)


def mutation_features(
    dms: pd.DataFrame,
    profiles: dict[str, pd.DataFrame],
    sequences: dict[str, str],
) -> pd.DataFrame:
    """``conservation``, ``log_odds`` and ``covered`` for every mutation in `dms`."""
    out = []
    for protein, block in dms.groupby("UniProt_ID", sort=False):
        prof = profiles[protein].set_index("position")
        fill = float(prof["conservation"].median())
        seq = sequences[protein]
        for mutant in block["mutant"]:
            wt, pos, mt = parse_mutant(mutant)
            if seq[pos - 1] != wt:
                raise ValueError(f"{protein} {mutant}: sequence has {seq[pos - 1]} at {pos}")
            if pos in prof.index:
                r = prof.loc[pos]
                out.append((protein, mutant, float(r["conservation"]),
                            float(np.log(r[f"f_{mt}"]) - np.log(r[f"f_{wt}"])), 1))
            else:
                out.append((protein, mutant, fill, 0.0, 0))
    return pd.DataFrame(out, columns=["UniProt_ID", "mutant", "conservation", "log_odds", "covered"])


def feature_matrix(df: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    """The three conservation columns for `df`, in its row order.

    ``log_odds`` is divided by 4 to sit on roughly the same scale as the other
    features, the same treatment BLOSUM62 gets in `baselines.onehot_features`.
    """
    key = ["UniProt_ID", "mutant"]
    merged = df[key].merge(table, on=key, how="left")
    if merged["conservation"].isna().any():
        missing = merged[merged["conservation"].isna()].iloc[0]
        raise KeyError(f"no conservation features for {missing.UniProt_ID} {missing.mutant}")
    return np.column_stack(
        [merged["conservation"], merged["log_odds"] / 4.0, merged["covered"]]
    ).astype(np.float32)
