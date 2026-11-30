import sys
from pathlib import Path

import py3Dmol                                            # NEW: draws 3D molecules
import requests
import streamlit as st
import streamlit.components.v1 as components             # NEW: lets us embed the 3D viewer

# Let the app find the team's shared code (the "variantlens" folder, one level up)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from variantlens.contract import score_mutation, IS_FAKE
from variantlens.mutations import parse_mutant           # splits "R175H" into ("R", 175, "H")

# Each protein's ID in the UniProt dictionary
UNIPROT_IDS = {"TP53": "P04637", "PTEN": "P60484", "MSH2": "P43246"}

# NEW: 3-letter amino acid names (used in AlphaFold files) -> 1-letter names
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


@st.cache_data(show_spinner=False)          # NEW: download each 3D structure only once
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
    """NEW: the 1-letter amino acid AlphaFold has at a position (None if not found)."""
    for line in pdb_text.splitlines():
        # Each residue has one "CA" (central carbon) atom line; read its name and number
        if line.startswith("ATOM") and line[12:16].strip() == "CA" and int(line[22:26]) == position:
            return THREE_TO_ONE.get(line[17:20])
    return None


def show_structure(pdb_text, position):
    """NEW: draw the protein as a ribbon, with a red ball at the mutated position."""
    view = py3Dmol.view(width=700, height=450)
    view.addModel(pdb_text, "pdb")
    view.setStyle({"cartoon": {"color": "lightgrey"}})                        # whole protein: grey ribbon
    view.addStyle({"resi": position}, {"sphere": {"color": "red", "radius": 1.5}})  # mutation: red ball
    view.zoomTo()
    components.html(view._make_html(), height=470)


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

    # 5. NEW: show the 3D structure from AlphaFold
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
