import sys
from pathlib import Path

import altair as alt                                     # NEW: draws charts (the heatmap)
import pandas as pd                                      # NEW: tables
import py3Dmol                                           # draws 3D molecules
import requests
import streamlit as st
import streamlit.components.v1 as components            # lets us embed the 3D viewer

# Let the app find the team's shared code (the "variantlens" folder, one level up)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from variantlens.contract import score_mutation, IS_FAKE
from variantlens.mutations import parse_mutant, AMINO_ACIDS   # NEW: AMINO_ACIDS = the 20 letters, in order

# Each protein's ID in the UniProt dictionary
UNIPROT_IDS = {"TP53": "P04637", "PTEN": "P60484", "MSH2": "P43246"}

# 3-letter amino acid names (used in AlphaFold files) -> 1-letter names
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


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


def residue_at(pdb_text, position):
    """The 1-letter amino acid AlphaFold has at a position (None if not found)."""
    for line in pdb_text.splitlines():
        # Each residue has one "CA" (central carbon) atom line; read its name and number
        if line.startswith("ATOM") and line[12:16].strip() == "CA" and int(line[22:26]) == position:
            return THREE_TO_ONE.get(line[17:20])
    return None


def show_structure(pdb_text, position):
    """Draw the protein as a ribbon, with a red ball at the mutated position."""
    view = py3Dmol.view(width=700, height=450)
    view.addModel(pdb_text, "pdb")
    view.setStyle({"cartoon": {"color": "lightgrey"}})                              # whole protein: grey ribbon
    view.addStyle({"resi": position}, {"sphere": {"color": "red", "radius": 1.5}})  # mutation: red ball
    view.zoomTo()
    components.html(view._make_html(), height=470)


def show_heatmap(heatmap, sequence, position, new_letter, window=15):
    """NEW: draw positions (columns) x 20 new letters (rows), coloured by damage, around the mutation."""
    start = max(1, position - window)                    # 15 positions before (but not below 1)
    end = min(len(sequence), position + window)          # 15 positions after (but not past the end)

    # Build one row per square: which position, which new letter, how damaging
    rows = []
    for pos in range(start, end + 1):                    # LOOP 1: each position in the window
        for i, letter in enumerate(AMINO_ACIDS):         # LOOP 2: each of the 20 possible new letters
            rows.append({
                "position": f"{sequence[pos - 1]}{pos}",   # column label, e.g. "R175"
                "new letter": letter,
                "damage": heatmap[pos - 1][i],            # the model's score for this square
            })
    table = pd.DataFrame(rows)
    column_order = [f"{sequence[p - 1]}{p}" for p in range(start, end + 1)]   # keep positions in order

    # Layer 1: the coloured squares
    squares = alt.Chart(table).mark_rect().encode(
        x=alt.X("position:N", sort=column_order, title="Position (original letter + number)"),
        y=alt.Y("new letter:N", sort=AMINO_ACIDS, title="New amino acid",
                axis=alt.Axis(labelOverlap=False)),      # show all 20 letters
        color=alt.Color("damage:Q", scale=alt.Scale(scheme="reds", domain=[0, 1]),
                        title="Damage (0–1)"),
        tooltip=["position", "new letter", alt.Tooltip("damage:Q", format=".2f")],   # hover to see the number
    )
    # Layer 2: a box around the user's mutation
    users_square = pd.DataFrame([{"position": f"{sequence[position - 1]}{position}", "new letter": new_letter}])
    box = alt.Chart(users_square).mark_rect(filled=False, stroke="deepskyblue", strokeWidth=3).encode(
        x=alt.X("position:N", sort=column_order),
        y=alt.Y("new letter:N", sort=AMINO_ACIDS),
    )
    st.altair_chart((squares + box).properties(height=420))


# --- Page title ---
st.title("VariantLens")
st.write("Interpretable prediction of protein mutation impact")

if IS_FAKE:
    st.warning("Demo mode: scores are placeholders, not real predictions.")

# --- Inputs ---
gene = st.selectbox("Protein", ["TP53", "PTEN", "MSH2"])
mutation = st.text_input("Mutation (e.g. R175H)", "R175H").strip().upper()

# --- When the button is clicked ---
if st.button("Analyze"):

    # 1. Read the mutation ("R175H" -> "R", 175, "H")
    try:
        old_letter, position, new_letter = parse_mutant(mutation)
    except ValueError:
        st.error("Please type a mutation like R175H: old letter, position, new letter.")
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
    real_letter = sequence[position - 1]                 # -1 because Python counts from 0
    if real_letter != old_letter:
        st.error(f"Position {position} in {gene} is {real_letter}, not {old_letter}.")
        st.stop()

    st.success(f"{gene} (UniProt {UNIPROT_IDS[gene]}) · {len(sequence)} amino acids · "
               f"position {position} is {real_letter} ✓")

    # 4. Score it (still the fake model for now)
    result = score_mutation(gene, mutation)
    score = result["score"]
    label = "Likely damaging" if score >= 0.5 else "Likely tolerated"

    st.subheader(label)
    st.metric("Impact score (0 = harmless, 1 = damaging)", f"{score:.2f}")
    st.write(f"Confidence range: {result['ci'][0]:.2f} – {result['ci'][1]:.2f}")

    # 5. NEW: the sensitivity heatmap around the mutation
    st.subheader("Sensitivity heatmap")
    st.caption("Each square: how damaging it is to put that letter at that position. "
               "Darker red = more damaging. Blue box = your mutation. Hover a square to see its score.")
    show_heatmap(result["heatmap"], sequence, position, new_letter)

    # 6. The 3D structure from AlphaFold
    st.subheader("3D structure (AlphaFold)")
    try:
        pdb_text = get_structure(gene)
    except (requests.RequestException, KeyError, IndexError):
        st.error("Could not load the AlphaFold structure. Try again in a moment.")
        st.stop()

    af_letter = residue_at(pdb_text, position)            # numbering check
    if af_letter == real_letter:
        st.caption(f"AlphaFold position {position} is {af_letter}, matching UniProt ✓  (red ball = mutation)")
    else:
        st.warning(f"AlphaFold position {position} is {af_letter}, but UniProt says {real_letter}; "
                   "the red ball may be in the wrong place.")

    show_structure(pdb_text, position)
