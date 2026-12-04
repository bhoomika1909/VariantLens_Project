"""Baselines on one position fold, matched to the LoRA learning-curve draws.

The learning curve in `learning_curve.py` adapts a cross-protein LoRA adapter
with N labelled TP53 mutations and tests on TP53 position fold 0. To say
anything about where fine-tuning overtakes the alternatives, the alternatives
have to be measured on *that* fold with *those* labels, not on the five-fold
average in the baseline table. This script does that:

  1. The free scores on the fold - ESM-2 zero-shot, and the alignment's
     log-odds from `conservation_ablation.py` - for whichever have a
     predictions file. With `--log` they are written to the MLflow log as split
     `low_n_reference`, so `results_table.py` can put them under the curve as
     the lines fine-tuning has to cross.
  2. Ridge on frozen embeddings, fit on exactly the variants recorded in
     `draws.json` for each (N, seed), tested on the same held-out fold. With
     `--conservation` it runs a second time with the three conservation
     features appended: the brief's test of whether conservation moves the
     crossover. With `--log` both curves go to the log at the headline alpha.

Ridge is `Ridge(alpha=1.0)` on the raw embedding difference, matching
`variantlens.baselines.ridge`, so the numbers sit on the same scale as the
position-fold baseline table. `--alphas` sweeps additional values as a
sensitivity check; it is not a tuning step and the headline number stays at
alpha=1.0, because there is no validation set at these N and choosing an alpha
after seeing the test score would be the thing this project keeps warning about.

In Colab:

    !python VariantLens_Project/scripts/fold0_baselines.py

Locally:

    python scripts/fold0_baselines.py --data-dir ../variantlens_data
    python scripts/fold0_baselines.py --data-dir ../variantlens_data --log
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from variantlens import evaluation as E, tracking  # noqa: E402

DEFAULT_DATA_DIR = Path("/content/drive/MyDrive/VariantLens/data")
REPO_DIR = Path(__file__).resolve().parents[1]

# The draws are deterministic, so the same (N, seed) gives the same variants in
# every curve run. The 50-step directory is the superset: four values of N at
# five seeds, where the 200-step runs used seeds 0-2 only.
DEFAULT_DRAWS = REPO_DIR / "curve_p53_50steps" / "draws.json"

# Scores that use no labels at all: method name -> (model label, file).
FREE_SCORES = {
    "zero_shot_esm2_150M": ("esm2_150M", "predictions_zero_shot_150M.csv"),
    "zero_shot_esm2_35M": ("esm2_35M", "predictions_zero_shot_35M.csv"),
    "alignment_logodds": ("msa_site_independent", "predictions_alignment_logodds.csv"),
    "alignment_logodds_medianfill": (
        "msa_site_independent", "predictions_alignment_logodds_medianfill.csv"),
}


def load_fold(data_dir: Path, protein: str, fold: int):
    """The test fold and the pool of positions it may draw labels from."""
    splits = pd.read_csv(data_dir / "splits.csv")
    dms = pd.read_csv(data_dir / "dms_selected.csv")[
        ["UniProt_ID", "mutant", "DMS_score_std"]
    ]
    one = splits[splits.UniProt_ID == protein].merge(dms, on=["UniProt_ID", "mutant"])
    if one.empty:
        raise SystemExit(f"error: no rows for {protein} in splits.csv")
    test = one[one.position_fold == fold].reset_index(drop=True)
    pool = one[one.position_fold != fold].reset_index(drop=True)
    return test, pool


def zero_shot_table(data_dir: Path, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, (model, fn) in FREE_SCORES.items():
        path = data_dir / fn
        if not path.exists():
            print(f"  {method:<30} (no {fn}, skipped)")
            continue
        z = pd.read_csv(path)[["UniProt_ID", "mutant", "prediction"]]
        m = test.merge(z, on=["UniProt_ID", "mutant"], how="left")
        if m.prediction.isna().any():
            raise SystemExit(f"error: {fn} is missing scores for this fold")
        rho = E.spearman(m.DMS_score_std, m.prediction)
        print(f"  {method:<30} n={len(m)}  Spearman = {rho:.4f}")
        rows.append({"method": method, "model": model, "n": len(m), "spearman": rho})
    return pd.DataFrame(rows)


def log_zero_shot(data_dir: Path, zs: pd.DataFrame, protein: str, fold: int) -> None:
    """Record the fold's zero-shot score, so the table reads it from the log.

    A free score uses no labels at any N, so it is logged once with
    n_train=0, under its own split name rather than inside the curve.
    `results_table.py` keeps only the latest row per run identity, so running
    this twice does not count the score twice.
    """
    tracking.setup(data_dir)
    for row in zs.itertuples(index=False):
        tracking.log_run(
            method=row.method,
            split="low_n_reference",
            metrics={
                "n_mutations": int(row.n),
                f"spearman_{protein}": float(row.spearman),
                "spearman_pooled": float(row.spearman),
            },
            model=row.model,
            n_train=0,
            holdout=protein,
            eval_subset=f"position_fold{fold}",
            source="scripts/fold0_baselines.py",
        )
        print(f"  logged {row.method} on {protein} fold {fold}")


def log_ridge_curve(curve: pd.DataFrame, method: str, model: str, alpha: float,
                    protein: str, fold: int, n_test: int) -> None:
    """One run per (N, seed), at the headline alpha, beside the LoRA curve."""
    column = f"alpha_{alpha:g}"
    for row in curve.itertuples(index=False):
        rho = float(getattr(row, column))
        tracking.log_run(
            method=method,
            split="low_n_curve",
            metrics={"n_mutations": n_test, f"spearman_{protein}": rho,
                     "spearman_pooled": rho},
            model=model,
            seed=int(row.seed),
            n_train=int(row.N),
            holdout=protein,
            eval_subset=f"position_fold{fold}",
            source="scripts/fold0_baselines.py",
            ridge_alpha=alpha,
        )
    print(f"  logged {len(curve)} runs of {method}")


def ridge_curve(
    test: pd.DataFrame,
    pool: pd.DataFrame,
    feats,
    draws: dict[str, list[str]],
    alphas: list[float],
) -> pd.DataFrame:
    from sklearn.linear_model import Ridge

    X_test, y_test = feats(test), test.DMS_score_std.to_numpy()
    by_mut = pool.set_index("mutant")

    # A draw that reached into the test fold would make the whole curve
    # meaningless, so check rather than trust.
    held_out = set(test.mutant)
    for key, mutants in draws.items():
        leaked = held_out.intersection(mutants)
        if leaked:
            raise SystemExit(
                f"error: draw {key} contains {len(leaked)} test-fold variants, "
                f"e.g. {sorted(leaked)[0]}"
            )

    rows = []
    for key, mutants in sorted(draws.items(), key=lambda kv: tuple(map(int, kv[0].split("_")))):
        n, seed = (int(x) for x in key.split("_"))
        train = by_mut.loc[mutants].reset_index()
        X_tr, y_tr = feats(train), train.DMS_score_std.to_numpy()
        row = {"N": n, "seed": seed}
        for a in alphas:
            pred = Ridge(alpha=a).fit(X_tr, y_tr).predict(X_test)
            row[f"alpha_{a:g}"] = E.spearman(y_test, pred)
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(curve: pd.DataFrame, alphas: list[float]) -> pd.DataFrame:
    agg = curve.groupby("N").agg(["mean", "std"])
    out = pd.DataFrame(index=sorted(curve.N.unique()))
    out.index.name = "N"
    for a in alphas:
        c = f"alpha_{a:g}"
        out[c] = [
            f"{agg.loc[n, (c, 'mean')]:.3f} ({agg.loc[n, (c, 'std')]:.3f})"
            for n in out.index
        ]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--draws", type=Path, default=DEFAULT_DRAWS)
    ap.add_argument("--protein", default="P53_HUMAN")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument(
        "--embeddings",
        default="embeddings_150M_difference.npz",
        help="frozen-embedding cache, relative to --data-dir",
    )
    ap.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[1.0, 10.0, 100.0, 1000.0],
        help="ridge penalties; the first one is the headline number",
    )
    ap.add_argument("--out", default="fold0_ridge_curve.csv")
    ap.add_argument(
        "--log",
        action="store_true",
        help="write the free scores and the ridge curves to the MLflow log",
    )
    ap.add_argument(
        "--conservation",
        action="store_true",
        help="also run the ridge curve with conservation features appended",
    )
    args = ap.parse_args()

    if not args.data_dir.is_dir():
        print(f"error: {args.data_dir} not found. Pass --data-dir.")
        return 1
    if not args.draws.exists():
        print(f"error: {args.draws} not found.")
        return 1

    test, pool = load_fold(args.data_dir, args.protein, args.fold)
    print(
        f"{args.protein} fold {args.fold}: {len(test)} test variants, "
        f"{len(pool)} in the label pool"
    )

    print(f"\n=== zero-shot on {args.protein} fold {args.fold} ===")
    zs = zero_shot_table(args.data_dir, test)
    if args.log and not zs.empty:
        log_zero_shot(args.data_dir, zs, args.protein, args.fold)

    embeddings = args.data_dir / args.embeddings
    if not embeddings.exists():
        print(f"\nno {embeddings.name}; skipping the ridge curve")
        return 0

    draws = json.loads(args.draws.read_text())
    emb = np.load(embeddings, allow_pickle=True)

    def emb_feats(df: pd.DataFrame) -> np.ndarray:
        return np.stack(
            [emb[f"{p}|{m}"] for p, m in zip(df.UniProt_ID, df.mutant)]
        ).astype(np.float32)

    curve = ridge_curve(test, pool, emb_feats, draws, args.alphas)

    print(f"\n=== ridge on {embeddings.name}, per draw ===")
    print(curve.to_string(index=False, float_format=lambda v: f"{v:7.4f}"))

    print("\n=== mean (std) over seeds ===")
    print(summarise(curve, args.alphas).to_string())

    out_path = args.data_dir / args.out
    curve.to_csv(out_path, index=False)
    print(f"\nwrote {out_path}")

    headline = args.alphas[0]
    if args.log:
        log_ridge_curve(curve, "frozen_esm2_150M_ridge_curve", "esm2_150M_frozen",
                        headline, args.protein, args.fold, len(test))

    if args.conservation:
        from variantlens import conservation as C

        table = pd.read_csv(args.data_dir / "conservation_features.csv")

        def emb_cons_feats(df: pd.DataFrame) -> np.ndarray:
            return np.hstack([emb_feats(df), C.feature_matrix(df, table)])

        cons_curve = ridge_curve(test, pool, emb_cons_feats, draws, args.alphas)
        print("\n=== ridge on embeddings + conservation, mean (std) over seeds ===")
        print(summarise(cons_curve, args.alphas).to_string())
        cons_path = out_path.with_name(out_path.stem + "_conservation.csv")
        cons_curve.to_csv(cons_path, index=False)
        print(f"wrote {cons_path}")
        if args.log:
            log_ridge_curve(cons_curve, "frozen_esm2_150M_cons_ridge_curve",
                            "esm2_150M_frozen+conservation", headline,
                            args.protein, args.fold, len(test))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
