"""The REAL scoring function, behind the same signature as variantlens/contract.py.

    score_mutation(gene: str, mutation: str) -> dict

How it works: the LoRA model (ESM-2 150M + the all-protein adapter `final_all`,
256-residue windows) was run ONCE over every possible substitution in TP53, PTEN
and MSH2 (scripts/precompute_heatmaps.py). The raw scores live in
heatmaps/raw_<UniProt_ID>.csv. This module only looks them up and converts them
to the contract's 0-1 "higher = more damaging" scale with a Platt calibrator
(calibrators/final_all_platt.json, made by scripts/fit_final_calibrator.py).
No torch is needed at run time, so the app starts fast and deploys anywhere.

SIGN: raw model scores are on the z-scored DMS scale, where HIGHER = BETTER
TOLERATED. The contract's score is the opposite. The calibrator's convention is
P(damaging) = sigmoid(slope * (-raw) + intercept) with slope > 0. Pass raw scores
exactly as stored; the negation happens in `_damage` and nowhere else.

What is NOT provided (and why):
  ci          None. The only uncertainty method tried (MC dropout) did not track
              error on held-out TP53, so no confidence interval is claimed.
  zero_shot   None. No ESM-2 masked-marginal value is stored for the app.
  region      None. No UniProt region lookup is done here.
The score is a RELATIVE ranking score, not a clinical probability: calibration
collapses across proteins (see calibrators/README.md).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .mutations import AA_TO_INDEX, AMINO_ACIDS, parse_mutant

IS_FAKE = False

_ROOT = Path(__file__).resolve().parents[1]
HEATMAP_DIR = _ROOT / "heatmaps"
CALIBRATOR_PATH = _ROOT / "calibrators" / "final_all_platt.json"

_PROTEIN_ID = {"TP53": "P53_HUMAN", "PTEN": "PTEN_HUMAN", "MSH2": "MSH2_HUMAN"}
_UNIPROT = {"TP53": "P04637", "PTEN": "P60484", "MSH2": "P43246"}

_SOURCE = (
    "VariantLens LoRA (ESM-2 150M, all-protein adapter final_all, 256-residue "
    "windows); Platt-calibrated relative score, not a clinical probability"
)


@lru_cache(maxsize=None)
def _load_raw(protein_id: str, directory: str):
    """Raw scores as an (L, 20) array in AMINO_ACIDS order, plus the wild-type string."""
    path = Path(directory) / f"raw_{protein_id}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/precompute_heatmaps.py and commit heatmaps/."
        )
    df = pd.read_csv(path)
    needed = ["position", "wt", *AMINO_ACIDS]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    if list(df["position"]) != list(range(1, len(df) + 1)):
        raise ValueError(f"{path.name}: positions must run 1..{len(df)} with no gaps")
    # Select by NAME so the column order in the file cannot silently matter.
    raw = df[AMINO_ACIDS].to_numpy(dtype=float)
    return raw, "".join(df["wt"].astype(str))


@lru_cache(maxsize=None)
def _load_calibrator(path: str) -> tuple[float, float]:
    cal = json.loads(Path(path).read_text())
    slope, intercept = float(cal["slope"]), float(cal["intercept"])
    if slope <= 0:
        raise ValueError(
            f"calibrator slope must be positive (got {slope}): raw scores are "
            "'higher = better tolerated', so a non-positive slope would report "
            "damaging variants as harmless"
        )
    return slope, intercept


def _damage(raw: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    """P(damaging) = sigmoid(slope * (-raw) + intercept). The ONLY place the sign flips."""
    z = np.clip(slope * (-np.asarray(raw, dtype=float)) + intercept, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def score_mutation(gene: str, mutation: str) -> dict:
    wt, pos, mt = parse_mutant(mutation)

    gene = gene.upper()
    if gene not in _PROTEIN_ID:
        raise ValueError(f"unsupported gene {gene!r}; choose from {sorted(_PROTEIN_ID)}")

    raw, wts = _load_raw(_PROTEIN_ID[gene], str(HEATMAP_DIR))
    length = len(wts)
    if not 1 <= pos <= length:
        raise ValueError(
            f"position {pos} is outside {gene} (1-{length}); "
            "check the mutation or the gene name"
        )
    if wts[pos - 1] != wt:
        raise ValueError(
            f"{mutation}: {gene} has {wts[pos - 1]} at position {pos}, not {wt} "
            "(numbering mismatch)"
        )

    slope, intercept = _load_calibrator(str(CALIBRATOR_PATH))
    damage = _damage(raw, slope, intercept)
    # The unmutated residue is not a substitution: show it as harmless (0), as the
    # fake contract did, so the heatmap has a visible diagonal.
    for i, w in enumerate(wts):
        damage[i, AA_TO_INDEX[w]] = 0.0

    mt_idx = AA_TO_INDEX[mt]
    score = float(damage[pos - 1, mt_idx])  # identical to the heatmap cell by construction

    return {
        "score": score,
        "ci": None,
        "zero_shot": None,
        "raw_score": float(raw[pos - 1, mt_idx]),  # z-scored fitness, higher = tolerated
        "heatmap": damage.tolist(),
        "annotations": {
            "gene": gene,
            "mutation": mutation,
            "wild_type_aa": wt,
            "position": pos,
            "mutant_aa": mt,
            "protein_length": length,
            "region": None,
            "uniprot_id": _UNIPROT[gene],
            "synonymous": mt == wt,
            "source": _SOURCE,
        },
    }
