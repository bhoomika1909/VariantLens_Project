import sys
from pathlib import Path

import altair as alt                                     # draws charts (the heatmap)
import pandas as pd                                      # tables
import py3Dmol                                           # draws 3D molecules
import requests
import streamlit as st
import streamlit.components.v1 as components            # lets us embed the 3D viewer

# Let the app find the team's shared code (the "variantlens" folder, one level up)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from variantlens.scorer import score_mutation, IS_FAKE              # the REAL scorer
from variantlens.mutations import parse_mutant, AMINO_ACIDS        # AMINO_ACIDS = the 20 letters, in order

# Each protein's ID in the UniProt dictionary
UNIPROT_IDS = {"TP53": "P04637", "PTEN": "P60484", "MSH2": "P43246"}

# 3-letter amino acid names (used in AlphaFold files) -> 1-letter names
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# Full names of the 20 amino acids, for the plain-language report
AA_NAMES = {
    "A": "alanine", "R": "arginine", "N": "asparagine", "D": "aspartic acid", "C": "cysteine",
    "Q": "glutamine", "E": "glutamic acid", "G": "glycine", "H": "histidine", "I": "isoleucine",
    "L": "leucine", "K": "lysine", "M": "methionine", "F": "phenylalanine", "P": "proline",
    "S": "serine", "T": "threonine", "W": "tryptophan", "Y": "tyrosine", "V": "valine",
}

FOLDED_CUTOFF = 70          # NEW 10c: AlphaFold confidence >= 70 = "well-folded" (same rule as our error analysis)


@st.cache_data(show_spinner=False)          # remember the answer, so we ask UniProt only once per protein
def get_sequence(gene):
    """Ask UniProt for a protein's sequence."""
    url = f"https://rest.uniprot.org/uniprotkb/{UNIPROT_IDS[gene]}.fasta"
    reply = requests.get(url, timeout=20)
    reply.raise_for_status()                # stop with an error if the website failed
    lines = reply.text.strip().splitlines()
    return "".join(lines[1:])               # skip the ">" label line, glue the rest together


@st.cache_data(show_spinner=False)          # download each 3D structure only once
def get_structure(gene):
    """Ask AlphaFold for the protein's predicted 3D structure (a PDB text file)."""
    info_url = f"https://alphafold.ebi.ac.uk/api/prediction/{UNIPROT_IDS[gene]}"
    info = requests.get(info_url, timeout=20)
    info.raise_for_status()
    pdb_url = info.json()[0]["pdbUrl"]      # the API tells us where the structure file is
    pdb = requests.get(pdb_url, timeout=60)
    pdb.raise_for_status()
    return pdb.text


def ca_line(pdb_text, position):
    """NEW 10c: the AlphaFold file line for this position's central (CA) atom, or None."""
    for line in pdb_text.splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA" and int(line[22:26]) == position:
            return line
    return None


def residue_at(pdb_text, position):
    """The 1-letter amino acid AlphaFold has at a position (characters 18-20 of its CA line)."""
    line = ca_line(pdb_text, position)
    return THREE_TO_ONE.get(line[17:20]) if line else None


def plddt_at(pdb_text, position):
    """NEW 10c: AlphaFold's confidence (pLDDT, 0-100) at a position (characters 61-66 of its CA line)."""
    line = ca_line(pdb_text, position)
    return float(line[60:66]) if line else None


def sensitivity_sentence(gene, position, heatmap):
    """Compare this position's average score with every other position's average."""
    pos_means = [sum(row) / len(row) for row in heatmap]          # LOOP: each position's average (one per column)
    mine = pos_means[position - 1]                                 # this position's average
    pct = 100 * sum(m < mine for m in pos_means) / len(pos_means)  # % of positions with a LOWER average
    if pct >= 75:
        return (f"Position {position} is one of the **most sensitive** in {gene}: changes here "
                f"score higher than at {pct:.0f}% of its positions. ")
    if pct <= 25:
        return (f"Position {position} is fairly **tolerant**: changes here score lower than at "
                f"{100 - pct:.0f}% of {gene}'s positions. ")
    return (f"Position {position} is **moderately sensitive**: changes here score higher than at "
            f"{pct:.0f}% of {gene}'s positions. ")


def structure_sentence(plddt):
    """NEW 10c: folded or flexible? Flexible = where our error analysis found every model unreliable."""
    if plddt is None:
        return ""                                                  # no AlphaFold data: say nothing
    if plddt >= FOLDED_CUTOFF:
        return (f"It sits in a **well-folded** part of the protein (AlphaFold confidence {plddt:.0f}/100), "
                "where our models are most reliable. ")
    return (f"It sits in a **flexible** part of the protein (AlphaFold confidence {plddt:.0f}/100). "
            "In our tests, every model predicted mutations in flexible regions poorly, "
            "so treat this score with **extra caution**. ")


def show_structure(pdb_text, position):
    """Draw the protein as a ribbon, with a red ball at the mutated position."""
    view = py3Dmol.view(width=700, height=450)
    view.addModel(pdb_text, "pdb")
    view.setStyle({"cartoon": {"color": "lightgrey"}})                              # whole protein: grey ribbon
    view.addStyle({"resi": position}, {"sphere": {"color": "red", "radius": 1.5}})  # mutation: red ball
    view.zoomTo()
    components.html(view._make_html(), height=470)


def show_heatmap(heatmap, sequence, position, new_letter, window=15):
    """Draw positions (columns) x 20 new letters (rows), coloured by damage, around the mutation."""
    start = max(1, position - window)                    # 15 positions before (but not below 1)
    end = min(len(sequence), position + window)          # 15 positions after (but not past the end)

    rows = []
    for pos in range(start, end + 1):                    # LOOP 1: each position in the window
        for i, letter in enumerate(AMINO_ACIDS):         # LOOP 2: each of the 20 possible new letters
            rows.append({
                "position": f"{sequence[pos - 1]}{pos}",   # column label, e.g. "R175"
                "new letter": letter,
                "damage": heatmap[pos - 1][i],            # the model's score for this square
            })
    table = pd.DataFrame(rows)
    column_order = [f"{sequence[p - 1]}{p}" for p in range(start, end + 1)]

    squares = alt.Chart(table).mark_rect().encode(
        x=alt.X("position:N", sort=column_order, title="Position (original letter + number)"),
        y=alt.Y("new letter:N", sort=AMINO_ACIDS, title="New amino acid",
                axis=alt.Axis(labelOverlap=False)),      # show all 20 letters
        color=alt.Color("damage:Q", scale=alt.Scale(scheme="reds", domain=[0, 1]),
                        title="Relative impact (0–1)"),
        tooltip=["position", "new letter", alt.Tooltip("damage:Q", format=".2f")],
    )
    users_square = pd.DataFrame([{"position": f"{sequence[position - 1]}{position}", "new letter": new_letter}])
    box = alt.Chart(users_square).mark_rect(filled=False, stroke="deepskyblue", strokeWidth=3).encode(
        x=alt.X("position:N", sort=column_order),
        y=alt.Y("new letter:N", sort=AMINO_ACIDS),
    )
    st.altair_chart((squares + box).properties(height=420))


# --- Page title ---
st.title("VariantLens")
st.write("Interpretable prediction of protein mutation impact")

if IS_FAKE:                                              # False with the real scorer, so this box doesn't show
    st.warning("Demo mode: scores are placeholders, not real predictions.")

# --- Inputs ---
gene = st.selectbox("Protein", ["TP53", "PTEN", "MSH2"])
mutation = st.text_input("Mutation (e.g. R248W)", "R248W").strip().upper()

# --- When the button is clicked ---
if st.button("Analyze"):

    # 1. Read the mutation ("R248W" -> "R", 248, "W")
    try:
        old_letter, position, new_letter = parse_mutant(mutation)
    except ValueError:
        st.error("Please type a mutation like R248W: old letter, position, new letter.")
        st.stop()

    # 2. Get the real sequence from UniProt
    try:
        sequence = get_sequence(gene)
    except requests.RequestException:
        st.error("Could not reach UniProt. Check your internet connection and try again.")
        st.stop()

    # 3. Check the mutation against the real sequence
    if position > len(sequence):
        st.error(f"{gene} has only {len(sequence)} amino acids, so position {position} doesn't exist.")
        st.stop()
    real_letter = sequence[position - 1]
    if real_letter != old_letter:
        st.error(f"Position {position} in {gene} is {real_letter}, not {old_letter}.")
        st.stop()

    st.success(f"{gene} (UniProt {UNIPROT_IDS[gene]}) · {len(sequence)} amino acids · "
               f"position {position} is {real_letter} ✓")

    # 4. Score it with the REAL model (scores pre-computed by Parvathi's final_all LoRA model)
    result = score_mutation(gene, mutation)
    notes = result.get("annotations") or {}

    # Synonymous = the letter doesn't change (e.g. R175R), so there's nothing to predict
    if notes.get("synonymous"):
        st.info(f"{mutation} is synonymous: the amino acid stays {real_letter}, "
                "so no change to the protein is expected.")
        st.stop()

    score = result["score"]

    # Three levels instead of one cut-off
    if score >= 0.5:
        label = "Likely damaging"
    elif score >= 0.25:
        label = "Uncertain"
    else:
        label = "Likely tolerated"

    st.subheader(label)
    st.metric("Relative impact score (0 = tolerated, 1 = damaging)", f"{score:.2f}")
    st.caption("A relative impact score for comparing mutations, not a clinical probability of disease. "
               "Levels: ≥ 0.50 likely damaging · 0.25–0.50 uncertain · < 0.25 likely tolerated.")

    # No confidence range, because there's no validated uncertainty estimate
    if result["ci"] is not None:
        st.write(f"Confidence range: {result['ci'][0]:.2f} – {result['ci'][1]:.2f}")
    else:
        st.caption("Confidence range: not available (no validated uncertainty estimate).")

    # NEW 10c: load the AlphaFold structure NOW (the report needs its confidence; it's cached)
    try:
        pdb_text = get_structure(gene)
    except (requests.RequestException, KeyError, IndexError):
        pdb_text = None                                  # the report skips the structure sentence
    plddt = plddt_at(pdb_text, position) if pdb_text else None

    # Plain-language report: what changed + verdict + sensitivity + (NEW 10c) folded or flexible
    st.subheader("What this means")
    st.info(f"**{mutation}** changes **{AA_NAMES[old_letter]} ({old_letter})** to "
            f"**{AA_NAMES[new_letter]} ({new_letter})** at position {position} of {gene}. "
            f"VariantLens rates it **{label.lower()}** (relative impact score {score:.2f} on a 0–1 scale). "
            + sensitivity_sentence(gene, position, result["heatmap"])
            + structure_sentence(plddt)                                         # NEW 10c
            + "\n\n*This is a research tool, not medical advice.*")

    # 5. The sensitivity heatmap around the mutation (real scores)
    st.subheader("Sensitivity heatmap")
    st.caption("Each square: the relative impact of putting that letter at that position. "
               "Darker red = more damaging. Blue box = your mutation. Hover a square to see its score.")
    show_heatmap(result["heatmap"], sequence, position, new_letter)

    # 6. The 3D structure from AlphaFold (reuses the file loaded above)
    st.subheader("3D structure (AlphaFold)")
    if pdb_text is None:
        st.error("Could not load the AlphaFold structure. Try again in a moment.")
        st.stop()

    af_letter = residue_at(pdb_text, position)
    if af_letter == real_letter:
        st.caption(f"AlphaFold position {position} is {af_letter}, matching UniProt ✓  (red ball = mutation)")
    else:
        st.warning(f"AlphaFold position {position} is {af_letter}, but UniProt says {real_letter}; "
                   "the red ball may be in the wrong place.")
    show_structure(pdb_text, position)

    # Say which model produced the score
    if notes.get("source"):
        st.caption(f"Model: {notes['source']}")
