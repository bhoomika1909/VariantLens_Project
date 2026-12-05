# LoRA model notes

## Model
- Base: `facebook/esm2_t30_150M_UR50D` (ESM-2 150M).
- LoRA: rank 8, alpha 16, dropout 0.1, on the `query` and `value` projections. 614,400 trainable parameters of 148,343,001 (0.41%).
- Head: dropout 0.1 + one linear layer on the hidden state at the mutated position.
- Input: the mutant sequence, cropped to a window around the mutation (`make_window` in `train_lora.py`): 510 residues for the evaluation runs, 256 for the app adapter `final_all`. Token index = 0-based position in the window + 1 (CLS token).
- Output: z-scored fitness score (higher = better tolerated). One number per variant.
- Training: MSE loss, AdamW (lr 1e-4), fp16 autocast on CUDA (fp32 on the Mac), batch size 4 x 8 accumulation, gradient clipping 1.0, early stopping on validation Spearman (patience 2), seed 0.

## Files
- `train_lora.py`: training. `--mode position --fold k`, `--mode protein --holdout <UniProt_ID>`, `--mode all` (app model). Runs on cuda, Apple mps or cpu. `--max_res` sets the window.
- `learning_curve.py`: adapts a held-out-protein adapter with N labels. Test = position fold 0 of the held-out protein; labels come from the other folds, so no test position is seen.
- `evaluate_adapter.py`: scores a saved adapter on a held-out protein or position fold without retraining.
- `uncertainty.py`: Monte Carlo dropout check.
- `plot_curve.py`: learning-curve figure and table (`figures/`).
- `scripts/precompute_heatmaps.py`: scores every substitution in TP53, PTEN, MSH2 with `final_all` (writes `heatmaps/raw_<UniProt_ID>.csv`).
- `scripts/fit_final_calibrator.py`: fits `calibrators/final_all_platt.json`.
- `variantlens/scorer.py`: the real `score_mutation()` (a lookup into `heatmaps/`, no torch needed at run time).
- Results: `lopo_p53/`, `lopo_MSH2/` (adapter + result), `pos_fold0/` to `pos_fold4/` (`result.json`), `curve_p53_*` (learning curves), `unc_P53/` (dropout check), `final_all/` (app adapter).

## Results
Spearman against the z-scored DMS scores. Single runs (seed 0) unless stated.

**Held-out protein (trained on the other two proteins, tested on all variants of the held-out one):**

| Held out | Spearman | Epochs |
|---|---|---|
| TP53 | 0.347 | 3 |
| PTEN | 0.455 | 3 |
| MSH2 | 0.343 | 2 of 3 (stopped early, best epoch val 0.626) |

**In-protein, five position folds** (all proteins in training; 1 epoch, 510-residue windows, test = about 6,300 variants per fold across the three proteins):

| | F0 | F1 | F2 | F3 | F4 | Mean ± SD | Held-out | Gap |
|---|---|---|---|---|---|---|---|---|
| Pooled | 0.561 | 0.544 | 0.549 | 0.531 | 0.535 | 0.544 ± 0.012 | n/a | n/a |
| TP53 | 0.686 | 0.522 | 0.643 | 0.585 | 0.646 | 0.617 ± 0.064 | 0.347 | +0.270 |
| PTEN | 0.506 | 0.378 | 0.527 | 0.483 | 0.483 | 0.475 ± 0.057 | 0.455 | +0.020 |
| MSH2 | 0.510 | 0.578 | 0.501 | 0.478 | 0.463 | 0.506 ± 0.044 | 0.343 | +0.163 |

The held-out scores for TP53 and MSH2 are below every in-protein fold; PTEN's held-out score is within its fold range. Fold 0 is the early test run with the same settings.

**Learning curve, TP53 position fold 0 (1,501 variants).** Labels are drawn only from the other position folds. LoRA starts from the PTEN+MSH2 adapter and adapts for 200 steps (3 seeds). Ridge baselines are Vasudha's (5 seeds, alpha = 1, N target labels only).

| Labels (N) | LoRA | Frozen 150M + ridge | + conservation + ridge |
|---|---|---|---|
| 0 | 0.309 | n/a | n/a |
| 10 | 0.483 ± 0.106 | 0.063 | 0.135 |
| 50 | 0.584 ± 0.025 | 0.216 | 0.375 |
| 100 | 0.577 ± 0.019 | 0.238 | 0.349 |
| 500 | 0.646 ± 0.010 | 0.300 | 0.414 |

Label-free baselines on the same variants: ESM-2 150M zero-shot 0.325, alignment log-odds 0.498. LoRA passes ESM zero-shot at about N=10 and alignment log-odds at about N=50. The 50-step curve (5 seeds) is a separate budget and is not merged with the above (N=10 to 500: 0.445, 0.536, 0.521, 0.540).

**Uncertainty (did not work).** MC dropout on held-out TP53 fold 0 (10 passes): mean SD 0.056; Spearman(SD, absolute error) -0.062, Spearman(SD, rank error) -0.043 (p = 0.09). Bhoomika's 3-seed ensemble (held-out TP53): ensemble Spearman 0.371 (single seeds 0.347 / 0.352 / 0.318); spread vs error -0.03. The app therefore shows no confidence interval.

**App scorer (`final_all`, 256-residue windows, 1 epoch, trained on all three proteins on a Mac).** Raw scores precomputed for every substitution (`heatmaps/`). Calibrator `calibrators/final_all_platt.json`: slope 4.84, intercept -0.80, fit on the 98 ClinVar variants in position fold 0 (TP53 + MSH2; 42 pathogenic), which `final_all` did not train on. PTEN is excluded because its fold-0 variants are all pathogenic.
- ClinVar AUC on those 98 variants: pooled 0.920 (MSH2 0.937, TP53 0.976). Training-free alignment log-odds: pooled 0.882 (MSH2 0.884, TP53 0.979). The intervals overlap (approximate 95% interval for LoRA 0.86 to 0.98), and per protein LoRA is level with simple baselines, so this is not a demonstrated improvement.
- The score is a relative impact score, not a clinical probability: calibration is poor across proteins (see `calibrators/README.md`).
- Sanity check: R248W 0.992, E388D 0.001, D393Y 0.000, R175H 0.436. The assay places R175H at the 29th percentile (z = -0.57) and the model follows it, so R175H falls under the app's 0.5 cutoff.

## Caveats
- All results are single-seed; the standard deviations above describe fold-to-fold or draw-to-draw variation, not seed variation (seed spread on held-out TP53 is about 0.03).
- Protocols differ: held-out MSH2 had 2 epochs, held-out TP53 and PTEN 3, position folds 1. Held-out scores cover all variants of one protein; fold scores cover about 6,300 variants across three proteins, so the two are not paired on identical variants.
- The learning curve is not like-for-like: LoRA starts from a model trained on about 14,700 labelled variants of the other proteins, while the ridge baselines see only the N target labels. A fairer control (ridge trained on the other proteins plus N target labels) has not been run.
- The 200-step adaptation budget was chosen after seeing the 50-step results, and there is no validation set at these N. One protein, one test fold.
- The three assays measure different things (TP53 Nutlin fitness screen, PTEN activity, MSH2 cell fitness), so part of the gap between proteins may reflect the assays and not protein novelty.
- Windows: MSH2 (934 residues) is cropped to 510 (256 for `final_all`).
- Not done: a seed ensemble of `final_all`, ClinVar evaluation of the held-out models, and a per-protein calibrator.
