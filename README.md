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
- **Evaluation:** Spearman correlation (DMS scores), ROC-AUC (ClinVar labels)

All methods are scored on **identical splits**, generated once by
`scripts/make_splits.py` and read from `splits.csv` by every notebook:

- **Position-based** — whole residue positions are held out, so no position
  appears in both train and test. A random split over mutations would leak:
  the model would see 18 of the 19 substitutions at a position and then be
  asked about the 19th.
- **Leave-one-protein-out** — train on two proteins, test on the third.

We report the gap between in-protein and cross-protein performance either way
it comes out.

## Data
[ProteinGym v1.3](https://github.com/OATML-Markslab/ProteinGym) deep mutational scanning experiments for TP53, PTEN and MSH2, plus ProteinGym's ClinVar clinical subset. Data is downloaded by `01_data_setup.ipynb` into Google Drive and is not stored in this repo.

## Repository structure
| Path | Contents |
|---|---|
| `variantlens/` | Shared code imported by every notebook and by the app |
| `variantlens/esm.py` | ESM-2 loading (incl. 4-bit) and zero-shot scoring |
| `variantlens/splits.py` | Position-based and leave-one-protein-out splits |
| `variantlens/contract.py` | `score_mutation()` — fake for now, real model later |
| `variantlens/mutations.py` | Parsing of mutation strings such as `R175H` |
| `variantlens/evaluation.py` | Spearman, ROC-AUC, in-protein vs cross-protein gap |
| `variantlens/crossval.py` | Runs any method across the shared folds, pools predictions |
| `variantlens/baselines.py` | One-hot and frozen-embedding features, ridge / GBM, BLOSUM62 |
| `variantlens/tracking.py` | MLflow logging, one field shape for every run |
| `variantlens/embeddings.py` | Frozen ESM-2 feature extraction, cached to Drive |
| `scripts/make_splits.py` | Generates `splits.csv`; run once after notebook 01 |
| `scripts/check_data.py` | Validates the prepared data before anything trains on it |
| `tests/` | 36 tests; run each with `python tests/<file>.py` |
| `notebooks/01_data_setup.ipynb` | Download and explore ProteinGym data |
| `notebooks/02_zero_shot.ipynb` | Zero-shot ESM-2 scores |
| `notebooks/03_baselines.ipynb` | One-hot and frozen-embedding baselines |
| `notebooks/04_lora.ipynb` | LoRA fine-tuning of ESM-2 (coming) |
| `notebooks/05_evaluation.ipynb` | Model comparison (coming) |
| `app/` | Streamlit app (coming) |
| `PROMPTS.md` | Log of every AI prompt used on the project (course requirement) |

## How to run

Open a notebook from `notebooks/` and click **Open in Colab**. Run
`01_data_setup.ipynb` first; it downloads the data into your Google Drive.
Then generate the splits once:

```
!git clone https://github.com/bhoomika1909/VariantLens_Project.git
!python VariantLens_Project/scripts/make_splits.py
```

To use the shared code from a notebook:

```python
import sys; sys.path.insert(0, "VariantLens_Project")
from variantlens import esm, splits

tokenizer, model, device = esm.load_esm("35M", head="mlm")
s = splits.load(DATA_DIR / "splits.csv")
train, test = splits.position_fold(dms, s, fold=0)
```

Locally, `pip install -r requirements.txt` (bitsandbytes is CUDA-only and is
left commented out there; Track B installs it in Colab).

*Educational use only. Not for clinical decisions.*
