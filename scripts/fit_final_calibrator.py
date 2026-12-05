"""Fit the score -> probability calibrator for the model the app actually runs (final_all).

The existing calibrators/lora_r8_mcdropout.json was fit on a DIFFERENT model (the
PTEN+MSH2 held-out adapter, 510-residue windows, 51 TP53 variants). The calibrators
README says a calibrator fit on one model's scores means nothing applied to another's,
so this fits one on final_all's own scores.

Which variants: ClinVar variants in position fold 0. final_all never trained on fold 0
(it was held out for early stopping), so its scores there are not in-sample.
PTEN is excluded by default: its fold-0 variants are all pathogenic, so they carry no
class contrast and would only shift the base rate. Use --include_pten to override.

Run from the repo root, AFTER the heatmaps are computed:
  python scripts/fit_final_calibrator.py --data data --heatmaps heatmaps
Writes calibrators/final_all_platt.json in the same format as the other calibrators:
  P(pathogenic) = sigmoid(slope * (-score) + intercept)     (score: higher = tolerated)
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from variantlens.mutations import AA_TO_INDEX, AMINO_ACIDS, parse_mutant


def auc(y, s):
    """AUC for 'higher s = positive'. Rank-based, ties handled."""
    y = np.asarray(y); n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_platt(raw, y):
    """Maximum-likelihood slope/intercept for P = sigmoid(slope * (-raw) + intercept)."""
    x = -np.asarray(raw, float); y = np.asarray(y, float)

    def nll(p):
        z = np.clip(p[0] * x + p[1], -60, 60)
        return float(np.sum(np.logaddexp(0, z) - y * z))

    res = minimize(nll, x0=[1.0, 0.0], method="BFGS")
    return float(res.x[0]), float(res.x[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--heatmaps", default="heatmaps")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--include_pten", action="store_true")
    ap.add_argument("--out", default="calibrators/final_all_platt.json")
    a = ap.parse_args()

    clin = pd.read_csv(f"{a.data}/clinical_selected.csv")
    spl = pd.read_csv(f"{a.data}/splits.csv")[["UniProt_ID", "mutant", "position_fold"]]
    d = clin.merge(spl, on=["UniProt_ID", "mutant"], how="inner")
    d = d[d.position_fold == a.fold]
    if not a.include_pten:
        d = d[d.UniProt_ID != "PTEN_HUMAN"]

    rows = []
    for pid, g in d.groupby("UniProt_ID"):
        h = pd.read_csv(f"{a.heatmaps}/raw_{pid}.csv").set_index("position")
        for r in g.itertuples():
            wt, pos, mt = parse_mutant(r.mutant)
            if h.loc[pos, "wt"] != wt:
                raise ValueError(f"{pid} {r.mutant}: heatmap has {h.loc[pos, 'wt']} at {pos} (numbering mismatch)")
            rows.append((pid, r.mutant, float(h.loc[pos, mt]), int(r.pathogenic)))
    df = pd.DataFrame(rows, columns=["UniProt_ID", "mutant", "raw", "pathogenic"])
    print(f"fold {a.fold}: {len(df)} variants, {int(df.pathogenic.sum())} pathogenic")
    print(df.groupby("UniProt_ID").pathogenic.agg(n="size", pathogenic="sum").to_string())
    if df.pathogenic.nunique() < 2:
        raise SystemExit("need both classes to fit a calibrator")

    slope, intercept = fit_platt(df.raw, df.pathogenic)
    print(f"slope {slope:.3f}  intercept {intercept:.3f}")
    if slope <= 0:
        raise SystemExit("slope <= 0: the scores point the wrong way (or carry no signal). Do not ship this.")

    df["p"] = 1 / (1 + np.exp(-np.clip(slope * (-df.raw) + intercept, -60, 60)))
    print(f"pooled AUC {auc(df.pathogenic, -df.raw):.3f}")
    for pid, g in df.groupby("UniProt_ID"):
        print(f"{pid}: AUC {auc(g.pathogenic, -g.raw):.3f}  mean predicted {g.p.mean():.2f}  observed {g.pathogenic.mean():.2f}")

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "slope": slope, "intercept": intercept,
        "n_fit": int(len(df)), "n_pathogenic": int(df.pathogenic.sum()),
        "convention": "P(pathogenic) = sigmoid(slope * (-score) + intercept)",
        "fit_on": f"final_all scores, ClinVar variants in position fold {a.fold}"
                  + (" (incl. PTEN)" if a.include_pten else " (TP53 + MSH2; PTEN excluded)"),
    }, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
