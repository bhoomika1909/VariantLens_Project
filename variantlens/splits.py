"""Train/test splits for VariantLens.

Data leakage is the main threat to this project. A random split over mutations
puts the same residue position in both train and test: the model sees 18 of the
19 substitutions at position 175, then is asked about the 19th. That inflates
every number and invalidates the comparison between methods.

Two split schemes, both leakage-safe:

* **Position-based** — whole residue positions are held out. Measures "how well
  do we do at positions this model has never seen, in a protein it knows?"
* **Leave-one-protein-out** — train on two proteins, test on the third.
  Measures "does any of this transfer to a protein we have no labels for?"

The splits are generated once, saved to Drive, and read by every notebook, so
zero-shot, the baselines and LoRA are all scored on identical splits. Build the
splits once and never regenerate them mid-project: a different fold assignment
makes every result recorded before it incomparable.

Typical use:

    from variantlens import splits
    s = splits.make_splits(dms_df)              # once, in notebook 01
    splits.save(s, DATA_DIR / "splits.csv")

    s = splits.load(DATA_DIR / "splits.csv")    # in every later notebook
    train, test = splits.position_fold(dms_df, s, fold=0)
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .mutations import position_of

# Bumped whenever the fold assignment changes in a way that makes old runs
# incomparable. Logged to MLflow alongside every result.
SPLIT_VERSION = 1

N_POSITION_FOLDS = 5
SPLIT_SEED = 0

_KEY = ["UniProt_ID", "mutant"]


def make_splits(
    dms: pd.DataFrame,
    n_position_folds: int = N_POSITION_FOLDS,
    seed: int = SPLIT_SEED,
) -> pd.DataFrame:
    """Assign every mutation a position fold and a protein fold.

    Parameters
    ----------
    dms:
        The combined lab table (`dms_selected.csv`), with at least the columns
        `UniProt_ID` and `mutant`.
    n_position_folds:
        Number of folds for the position-based split.
    seed:
        Seed for the position shuffle. Changing it reshuffles every fold.

    Returns
    -------
    One row per mutation with columns:

    ``UniProt_ID``, ``mutant``, ``position``, ``position_fold``, ``protein_fold``.

    ``position_fold`` is an integer in ``[0, n_position_folds)``. Folds are
    assigned *within each protein*, so every fold contains all three proteins
    and roughly a fifth of each one's positions. ``protein_fold`` is just the
    protein name, which is the fold that gets held out for
    leave-one-protein-out.
    """
    missing = [c for c in _KEY if c not in dms.columns]
    if missing:
        raise ValueError(f"dms table is missing column(s): {missing}")

    out = dms[_KEY].copy()
    out["position"] = [position_of(m) for m in out["mutant"]]

    if out.duplicated(_KEY).any():
        n = int(out.duplicated(_KEY).sum())
        raise ValueError(
            f"{n} duplicated (UniProt_ID, mutant) rows in the lab table. "
            "Splits must be one row per mutation; de-duplicate first."
        )

    out["position_fold"] = -1
    for protein, block in out.groupby("UniProt_ID", sort=True):
        positions = np.sort(block["position"].unique())
        # Seed per protein so adding or removing a protein does not reshuffle
        # the folds of the others. crc32, not hash(): Python randomises string
        # hashing per process, which would give different folds on every run.
        rng = np.random.default_rng([seed, zlib.crc32(protein.encode())])
        shuffled = rng.permutation(positions)
        # Round-robin rather than array_split: equal fold sizes even when the
        # number of positions does not divide evenly.
        fold_of = {p: i % n_position_folds for i, p in enumerate(shuffled)}
        out.loc[block.index, "position_fold"] = block["position"].map(fold_of)

    out["protein_fold"] = out["UniProt_ID"]

    if (out["position_fold"] < 0).any():
        raise AssertionError("some mutations were left without a position fold")
    return out.reset_index(drop=True)


def position_fold(
    dms: pd.DataFrame, splits: pd.DataFrame, fold: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/test for one position fold, pooled across all proteins.

    The test set is every mutation at a position assigned to `fold`; the train
    set is everything else. No position appears in both.
    """
    merged = _attach(dms, splits)
    test_mask = merged["position_fold"] == fold
    return _strip(merged[~test_mask]), _strip(merged[test_mask])


def protein_fold(
    dms: pd.DataFrame, splits: pd.DataFrame, protein: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/test for leave-one-protein-out: `protein` is held out entirely."""
    merged = _attach(dms, splits)
    if protein not in set(merged["protein_fold"]):
        raise ValueError(
            f"unknown protein {protein!r}; have {sorted(set(merged['protein_fold']))}"
        )
    test_mask = merged["protein_fold"] == protein
    return _strip(merged[~test_mask]), _strip(merged[test_mask])


def held_out_positions(splits: pd.DataFrame, fold: int) -> dict[str, set[int]]:
    """The positions held out by a position fold, per protein."""
    test = splits[splits["position_fold"] == fold]
    return {
        protein: set(block["position"])
        for protein, block in test.groupby("UniProt_ID", sort=True)
    }


def clinvar_for_position_fold(
    clinical: pd.DataFrame, splits: pd.DataFrame, fold: int
) -> pd.DataFrame:
    """ClinVar variants that are safe to score for a within-protein fold.

    This is a leakage guard, and it is easy to skip by accident.

    The TP53 assay (Giacomelli 2018) measures every possible single
    substitution, so almost every TP53 ClinVar variant *also* has a lab score in
    the training table. A model trained on TP53 lab data and then scored on all
    TP53 ClinVar variants is partly being asked to recall a measurement it was
    trained on, and the ROC-AUC that comes out is not a measure of
    generalisation.

    Keeping only the variants at held-out positions fixes that. It costs
    roughly four fifths of the clinical variants per fold, so pool the
    predictions across all folds before computing a single ROC-AUC rather than
    computing one AUC per fold on a handful of variants.

    Leave-one-protein-out needs no such guard: the held-out protein contributes
    no training labels at all, so use the whole clinical table for that protein.
    """
    kept = held_out_positions(splits, fold)
    out = clinical.copy()
    out["position"] = [position_of(m) for m in out["mutant"]]
    mask = [
        pos in kept.get(protein, set())
        for protein, pos in zip(out["UniProt_ID"], out["position"])
    ]
    return out[mask].reset_index(drop=True)


def summary(splits: pd.DataFrame) -> pd.DataFrame:
    """Mutations and positions per protein per fold, to eyeball before training."""
    rows = []
    for (protein, fold), block in splits.groupby(
        ["UniProt_ID", "position_fold"], sort=True
    ):
        rows.append(
            {
                "UniProt_ID": protein,
                "position_fold": fold,
                "mutations": len(block),
                "positions": block["position"].nunique(),
            }
        )
    return pd.DataFrame(rows)


def check(splits: pd.DataFrame) -> None:
    """Raise if the splits leak. Call this once after generating them.

    Checks that no residue position appears in two different position folds,
    which is the specific failure that would silently inflate every result.
    """
    per_position = splits.groupby(["UniProt_ID", "position"])["position_fold"].nunique()
    bad = per_position[per_position > 1]
    if len(bad):
        raise AssertionError(
            f"{len(bad)} position(s) appear in more than one fold, e.g. {bad.index[0]}"
        )


def save(splits: pd.DataFrame, path: str | Path) -> Path:
    """Write splits to CSV, with the version recorded in the file."""
    path = Path(path)
    out = splits.copy()
    out["split_version"] = SPLIT_VERSION
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path


def load(path: str | Path) -> pd.DataFrame:
    """Read splits back, warning loudly if they were made by another version."""
    splits = pd.read_csv(path)
    if "split_version" in splits.columns:
        found = set(splits["split_version"].unique())
        if found != {SPLIT_VERSION}:
            raise ValueError(
                f"{path} was written by split version {found}, but this code is "
                f"version {SPLIT_VERSION}. Results across versions are not "
                "comparable; regenerate the splits and rerun every method."
            )
    return splits


def _attach(dms: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Left-join fold labels onto the lab table, refusing to drop rows silently."""
    cols = _KEY + ["position", "position_fold", "protein_fold"]
    merged = dms.merge(splits[cols], on=_KEY, how="left", suffixes=("", "_split"))
    if merged["position_fold"].isna().any():
        n = int(merged["position_fold"].isna().sum())
        raise ValueError(
            f"{n} mutation(s) have no fold assigned. The splits file and the lab "
            "table have drifted apart; regenerate the splits."
        )
    if len(merged) != len(dms):
        raise AssertionError("join changed the row count; duplicated keys in splits")
    return merged


def _strip(df: pd.DataFrame) -> pd.DataFrame:
    return df.reset_index(drop=True)
