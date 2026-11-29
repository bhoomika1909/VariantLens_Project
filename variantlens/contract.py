"""The contract between the app (Track C) and the models (Track B).

This is the **fake** implementation. It returns well-formed, deterministic
nonsense so Track C can build the whole Streamlit interface — heatmap, 3D view,
report — before any model is trained. Track B replaces `score_mutation` with
the real thing behind the same signature.

Agreed on day one. Do not change the signature without telling the other two
tracks: the app is written against it and so is the evaluation code.

    score_mutation(gene: str, mutation: str) -> dict
    # -> {
    #      "score": float,                # 0-1, higher = more damaging
    #      "ci": [float, float],           # ensemble confidence interval
    #      "zero_shot": float,             # raw ESM-2 masked-marginal log-ratio
    #      "heatmap": list[list[float]],   # positions x 20 amino acids
    #      "annotations": dict,            # UniProt region, domain, etc.
    #    }
"""

from __future__ import annotations

import zlib

import numpy as np

from .mutations import AMINO_ACIDS, parse_mutant

# Lengths of the three proteins in scope, so the fake heatmap has the right
# shape for the app's axes. The real implementation reads these from UniProt.
PROTEIN_LENGTHS = {"TP53": 393, "PTEN": 403, "MSH2": 934}

IS_FAKE = True


def score_mutation(gene: str, mutation: str) -> dict:
    """Fake implementation of the scoring contract.

    Deterministic: the same (gene, mutation) always gives the same numbers, so
    the app's output does not jitter between reruns while Track C builds it.

    **These numbers mean nothing.** Nothing produced by this function belongs
    in the report or the presentation.
    """
    wt, pos, mt = parse_mutant(mutation)

    gene = gene.upper()
    length = PROTEIN_LENGTHS.get(gene, 400)
    if not 1 <= pos <= length:
        raise ValueError(
            f"position {pos} is outside {gene} (1-{length}); "
            "check the mutation or the gene name"
        )

    seed = zlib.crc32(f"{gene}:{mutation}".encode())
    rng = np.random.default_rng(seed)

    score = float(rng.beta(2, 2))
    half_width = float(rng.uniform(0.03, 0.12))
    ci = [max(0.0, score - half_width), min(1.0, score + half_width)]
    # Zero-shot is a log-ratio: negative means the model prefers the wild type.
    zero_shot = float(rng.normal(-4.0 * score, 1.5))

    heatmap_rng = np.random.default_rng(zlib.crc32(gene.encode()))
    heatmap = heatmap_rng.beta(2, 3, size=(length, len(AMINO_ACIDS)))
    # The wild-type residue at each position should look tolerated; without
    # this the app's heatmap has no visible diagonal and looks like noise.
    heatmap[pos - 1, AMINO_ACIDS.index(mt)] = score

    return {
        "score": score,
        "ci": ci,
        "zero_shot": zero_shot,
        "heatmap": heatmap.tolist(),
        "annotations": {
            "gene": gene,
            "mutation": mutation,
            "wild_type_aa": wt,
            "position": pos,
            "mutant_aa": mt,
            "protein_length": length,
            "region": _fake_region(gene, pos),
            "uniprot_id": {"TP53": "P04637", "PTEN": "P60484", "MSH2": "P43246"}.get(
                gene
            ),
            "source": "FAKE — placeholder values, not a prediction",
        },
    }


def _fake_region(gene: str, pos: int) -> str:
    """A plausible-looking region label so the app has something to display."""
    if gene == "TP53":
        if pos < 94:
            return "Transactivation / proline-rich domain"
        if pos <= 292:
            return "DNA-binding domain"
        return "Tetramerisation / regulatory domain"
    if gene == "PTEN":
        return "Phosphatase domain" if pos <= 185 else "C2 domain"
    if gene == "MSH2":
        return "Mismatch repair domain"
    return "Unknown region"
