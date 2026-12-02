# Held-out predictions

One row per mutation per method, holding the prediction made on the fold where
that mutation was **held out**. Every file covers the same 31,476 mutations
across TP53, PTEN and MSH2.

**Merge on `UniProt_ID` + `mutant`, never by row position.** The `position`
files and the `protein` / zero-shot files are written in different row orders,
because the folds were concatenated in a different sequence. Lining two of them
up by index compares different variants and fails silently.

These are a snapshot of the runs of **30 November 2026**, committed so that
error analysis and calibration do not need the embedding caches or a GPU.
Regenerate them with `notebooks/03_baselines.ipynb` and
`notebooks/02_zero_shot.ipynb`. The authoritative run log is `mlflow.db` in the
data folder, which is not committed; `runs.csv` beside it is its text export.

## Columns

| column | meaning |
|---|---|
| `UniProt_ID` | `P53_HUMAN`, `PTEN_HUMAN` or `MSH2_HUMAN` |
| `mutant` | e.g. `R175H`, 1-based against the ProteinGym target sequence |
| `position` | residue number |
| `DMS_score_std` | the lab measurement, standardised within assay |
| `prediction` | the model's score for that mutation |

**Sign convention: higher means the mutation is better tolerated**, for both
`prediction` and `DMS_score_std`. ClinVar runs the other way, where
`pathogenic = 1` means damaging, so a pathogenicity score is the *negated*
prediction. `variantlens.evaluation.roc_auc` does that negation itself and
refuses a pre-negated column — getting it backwards turns an AUC of 0.86 into
0.14, which reads as a broken model rather than a sign error.

## Naming

`predictions_<method>_<split>.csv`, where `<split>` is:

- `position` — five folds holding out entire residue positions.
- `protein` — leave-one-protein-out: train on two proteins, test on the third.

The two zero-shot files have no split suffix. Zero-shot never trains, so the
split does not apply and one file serves both comparisons.

| method | what it is |
|---|---|
| `constant` | predicts the training mean. The floor. |
| `onehot_ridge` | one-hot wild-type and mutant amino acid |
| `onehot_blosum_ridge` | the above plus BLOSUM62 substitution score |
| `frozen_esm2_35M_ridge` / `_gbm` | ridge or gradient boosting on frozen ESM-2 35M embedding differences |
| `frozen_esm2_150M_ridge` / `_gbm` | the same on ESM-2 150M |
| `zero_shot_35M` / `zero_shot_150M` | masked-marginal log-ratio, no training |

## For ClinVar work

These files carry no labels. Merge on `UniProt_ID` + `mutant` with
`clinical_selected.csv` from the data folder, which is not committed. 717 of
the 725 clinical variants have a prediction here; the balance is 434
pathogenic to 291 benign, and PTEN has only one benign variant, so a per-protein
PTEN AUC is not meaningful. `evaluation.roc_auc_by_protein` marks it unavailable
rather than reporting a number.
