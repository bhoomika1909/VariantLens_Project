# LoRA model notes 

## Model
- Base: `facebook/esm2_t30_150M_UR50D` (ESM-2 150M).
- LoRA: rank 8, alpha 16, dropout 0.1, on the `query` and `value` projections. 614,400 trainable parameters of 148,343,001 (0.41%).
- Head: dropout 0.1 + one linear layer on the hidden state at the mutated position.
- Input: the mutant sequence, cropped to 510 residues around the mutation (`make_window` in `train_lora.py`). Token index = 0-based position in the window + 1 (CLS token).
- Output: z-scored fitness score (higher = fitter). One number per variant, no uncertainty yet.
- Training: MSE loss, AdamW (lr 1e-4), fp16 autocast, batch size 4 x 8 accumulation, gradient clipping 1.0, early stopping on validation Spearman, seed 0.

## Files
- `train_lora.py`: training. `--mode position --fold k` or `--mode protein --holdout <UniProt_ID>`.
- `learning_curve.py`: adapts a held-out-protein adapter with N labels. Imports from `train_lora.py`, so keep them in the same folder.
- `lopo_p53/`: adapter (`adapter_model.safetensors`, `adapter_config.json`), `head.pt` and `result.json`. Trained on PTEN and MSH2 only; TP53 never seen.
- `curve_p53_50steps/`, `curve_p53_200steps/`, `curve_p53_200steps_small/`: `curve.csv` (N, seed, spearman) and `draws.json` (the exact variants drawn, keyed `"N_seed"`). Draws are deterministic: the same N and seed give the same variants.

## Results
Spearman against the z-scored DMS scores. Single runs, no confidence intervals beyond the seed spread shown.

**Held-out protein (trained on PTEN + MSH2, tested on all 7,467 TP53 variants):** 0.347. Best validation Spearman 0.535 (3 epochs).

**Learning curve, TP53 position fold 0 (1,501 test variants).** Labels are drawn only from the other position folds, so no test position is seen during adaptation.

| Labels (N) | 200 steps, 3 seeds (mean, std) | 50 steps, 5 seeds (mean, std) |
|---|---|---|
| 0 | 0.309 | 0.309 |
| 10 | 0.483 (0.106) | 0.445 (0.101) |
| 50 | 0.584 (0.025) | 0.536 (0.041) |
| 100 | 0.577 (0.019) | 0.521 (0.022) |
| 500 | 0.646 (0.010) | 0.540 (0.011) |

N=0 is the cross-protein model with no TP53 labels. Different folds are not comparable: the 0.347 above uses all of TP53, the curve uses fold 0 only.

**Held-out PTEN (trained on TP53 + MSH2, tested on all PTEN variants):** 0.455. Best validation Spearman 0.602.

## App adapter (final_all/)
Trained on all three proteins, 1 epoch, 256-residue windows (--max_res 256), run on a MacBook Air (mps).
Validation Spearman 0.562 on position fold 0, which is not a held-out score.
score_mutation() must crop to 256 residues around the mutation (make_window with MAX_RES = 256), as in training.

**MC-dropout uncertainty (held-out TP53, fold 0, 10 passes):** mean SD 0.056. Spearman(SD, absolute error) -0.06; Spearman(SD, rank error) -0.04 (p = 0.09). No trend across uncertainty bins. Not usable as a confidence interval, so the app should not show one.

**App scorer (final_all, 256-residue windows):** raw scores precomputed for every substitution in TP53, PTEN and MSH2 (heatmaps/). Calibrator (calibrators/final_all_platt.json) fit on 98 ClinVar variants in position fold 0 (TP53 + MSH2): slope 4.84, intercept -0.80. ClinVar AUC on those variants: 0.92 pooled (MSH2 0.94, TP53 0.98). In-protein setting, small samples, no baseline comparison yet. R175H scores 0.44 (the assay itself places it at the 29th percentile).

## Caveats
- The 50-step and 200-step columns are different adaptation budgets. Report them as separate curves, not one.
- The 200-step setting was chosen after seeing the 50-step results, and there is no validation set at these N. Treat it as a fixed budget, not a tuned one.
- One held-out protein (TP53), one test fold, 3 to 5 seeds.
- The three assays measure different things (TP53 Nutlin fitness screen, PTEN activity, MSH2 cell fitness). Z-scoring within each assay does not make the scales equivalent, which may limit cross-protein transfer.
- Not yet evaluated: ClinVar ROC-AUC, the other held-out proteins (PTEN, MSH2), ensembles and calibration.
