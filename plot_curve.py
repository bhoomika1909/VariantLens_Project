"""Learning-curve figure + table: LoRA (adapted with N labels) vs baselines, TP53 position fold 0.

Reads the curve.csv files from the repo (columns N, seed, spearman) and, optionally, a
baselines.csv with columns  method, N, seed, spearman  (N is the number of labels used).
Baseline conventions:
  * a method with a SINGLE N value (e.g. zero-shot, which uses no labels) is drawn as a
    dashed horizontal line;
  * a method with several N values (e.g. ridge on frozen embeddings) is drawn as a line
    with error bars, like LoRA.

Run from the repo root:
  python plot_curve.py                                   # LoRA only
  python plot_curve.py --baselines baselines.csv         # LoRA + baselines
Optionally also overlay Vasudha's repo files directly:
  python plot_curve.py --summary results/learning_curve.csv --reference results/learning_curve_reference.csv
  --summary   rows with columns method,N,mean,std (e.g. the ridge curves) -> lines with error bars
  --reference rows with columns method,spearman_pooled,label -> dashed horizontal lines (no labels needed)
Writes learning_curve.png and learning_curve_table.csv.
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_lora(dirs):
    parts = [pd.read_csv(f"{d}/curve.csv") for d in dirs]
    df = pd.concat(parts, ignore_index=True)
    # N=0 is the same deterministic run in every folder: keep one copy
    df = pd.concat([df[df.N == 0].drop_duplicates("N"), df[df.N != 0]], ignore_index=True)
    df["method"] = "LoRA (adapted with N labels)"
    return df[["method", "N", "seed", "spearman"]]


def summarize(df):
    g = df.groupby(["method", "N"]).spearman
    t = g.agg(mean="mean", std="std", n="count").reset_index()
    t["std"] = t["std"].fillna(0.0)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", nargs="+", default=["curve_p53_200steps", "curve_p53_200steps_small"],
                    help="folders with curve.csv from the SAME adaptation budget (200 steps)")
    ap.add_argument("--baselines", default="")
    ap.add_argument("--summary", default="", help="csv with method,N,mean,std[,seeds,budget]")
    ap.add_argument("--summary_methods", nargs="+",
                    default=["frozen_esm2_150M_ridge_curve", "frozen_esm2_150M_cons_ridge_curve"])
    ap.add_argument("--reference", default="", help="csv with method,spearman_pooled,label")
    ap.add_argument("--ref_methods", nargs="+", default=["zero_shot_esm2_150M", "alignment_logodds"])
    ap.add_argument("--title", default="TP53 position fold 0: Spearman vs labels from the new protein")
    ap.add_argument("--out", default="learning_curve.png")
    a = ap.parse_args()

    df = load_lora(a.curves)
    if a.baselines:
        b = pd.read_csv(a.baselines)
        missing = {"method", "N", "seed", "spearman"} - set(b.columns)
        if missing:
            raise SystemExit(f"{a.baselines} is missing columns: {sorted(missing)}")
        df = pd.concat([df, b[["method", "N", "seed", "spearman"]]], ignore_index=True)

    t = summarize(df)
    extra = []
    if a.summary:
        sm = pd.read_csv(a.summary)
        sm = sm[sm.method.isin(a.summary_methods)]
        lab = sm["budget"] if "budget" in sm.columns else sm["method"]
        extra.append(pd.DataFrame({"method": lab.values, "N": sm["N"].values, "mean": sm["mean"].values,
                                   "std": sm["std"].fillna(0).values,
                                   "n": sm["seeds"].values if "seeds" in sm.columns else np.nan}))
    if a.reference:
        rf = pd.read_csv(a.reference)
        rf = rf[rf.method.isin(a.ref_methods)]
        lab = rf["label"] if "label" in rf.columns else rf["method"]
        extra.append(pd.DataFrame({"method": lab.values, "N": 0, "mean": rf["spearman_pooled"].values,
                                   "std": 0.0, "n": 1}))
    if extra:
        t = pd.concat([t, *extra], ignore_index=True)
    t.to_csv(a.out.replace(".png", "_table.csv"), index=False)
    print(t.round(3).to_string(index=False))

    Ns = sorted(t.N.unique())
    xpos = {n: i for i, n in enumerate(Ns)}  # equally spaced: N is roughly log-scale
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (method, g) in enumerate(t.groupby("method")):
        c = colors[i % len(colors)]
        if len(g) == 1:  # label-free baseline: horizontal line
            ax.axhline(g["mean"].iloc[0], ls="--", color=c, label=f"{method} ({g['mean'].iloc[0]:.2f})")
            continue
        g = g.sort_values("N")
        x = [xpos[n] for n in g.N]
        ax.errorbar(x, g["mean"], yerr=g["std"], marker="o", capsize=3, color=c, label=method)
        pts = df[df.method == method]
        ax.scatter([xpos[n] for n in pts.N], pts.spearman, s=10, alpha=0.3, color=c)
    ax.set_xticks(range(len(Ns))); ax.set_xticklabels([str(int(n)) for n in Ns])
    ax.set_xlabel("Labelled variants from the held-out protein (N)")
    ax.set_ylabel("Spearman on fold-0 variants")
    ax.set_title(a.title, fontsize=10)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(a.out, dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
