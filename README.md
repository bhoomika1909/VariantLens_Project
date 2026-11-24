# VariantLens: Interpretable Prediction of Protein Mutation Impact

CS6140 Machine Learning – Final Project, Northeastern University

**Team:** Vasudha Jain · Parvathi Gottumukkala · Bhoomika Panday

## What this project does
A missense mutation swaps one amino acid in a protein. Some swaps are harmless; others break the protein and can cause disease.
VariantLens takes a protein and a mutation (e.g., `TP53 R175H`) and returns:
- a predicted impact score
- a per-residue sensitivity heatmap
- the mutation shown on the protein's AlphaFold 3D structure
- a plain-English report of the results

## Approach
- **Main model:** ESM-2 fine-tuned with LoRA (Parameter-Efficient Fine-Tuning)
- **Baselines:** zero-shot ESM-2, one-hot + ridge, frozen ESM-2 embeddings + ridge / gradient boosting
- **Evaluation:** Spearman correlation (DMS scores), ROC-AUC (ClinVar labels), leave-one-protein-out splits

## Data
[ProteinGym v1.3](https://github.com/OATML-Markslab/ProteinGym) deep mutational scanning experiments for TP53, PTEN and MSH2, plus ProteinGym's ClinVar clinical subset. Data is downloaded by `01_data_setup.ipynb` into Google Drive and is not stored in this repo.

## Repository structure
| Path | Contents |
|---|---|
| `notebooks/01_data_setup.ipynb` | Download and explore ProteinGym data |
| `notebooks/02_zero_shot.ipynb` | Zero-shot ESM-2 scores (coming) |
| `notebooks/03_baselines.ipynb` | One-hot and frozen-embedding baselines (coming) |
| `notebooks/04_lora.ipynb` | LoRA fine-tuning of ESM-2 (coming) |
| `notebooks/05_evaluation.ipynb` | Model comparison (coming) |
| `app/` | Streamlit app (coming) |

## How to run
Open a notebook from `notebooks/` and click **Open in Colab**. Run `01_data_setup.ipynb` first; it downloads the data into your Google Drive.

*Educational use only. Not for clinical decisions.*
