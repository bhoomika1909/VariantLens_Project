"""Baselines on one position fold, matched to the LoRA learning-curve draws.

The learning curve in `learning_curve.py` adapts a cross-protein LoRA adapter
with N labelled TP53 mutations and tests on TP53 position fold 0. To say
anything about where fine-tuning overtakes the alternatives, the alternatives
have to be measured on *that* fold with *those* labels, not on the five-fold
average in the baseline table. This script does that:

  1. ESM-2 zero-shot Spearman on the fold, for whichever model sizes have a
     predictions file.
  2. Ridge on frozen embeddings, fit on exactly the variants recorded in
     `draws.json` for each (N, seed), tested on the same held-out fold.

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
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from variantlens import evaluation as E  # noqa: E402

DEFAULT_DATA_DIR = Path("/content/drive/MyDrive/VariantLens/data")
REPO_DIR = Path(__file__).resolve().parents[1]

# The draws are deterministic, so the same (N, seed) gives the same variants in
# every curve run. The 50-step directory is the superset: four values of N at
# five seeds, where the 200-step runs used seeds 0-2 only.
DEFAULT_DRAWS = REPO_DIR / "curve_p53_50steps" / "draws.json"

ZERO_SHOT_FILES = {
    "150M": "predictions_zero_shot_150M.csv",
    "35M": "predictions_zero_shot_35M.csv",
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
    for tag, fn in ZERO_SHOT_FILES.items():
        path = data_dir / fn
        if not path.exists():
            print(f"  ESM-2 {tag:>4}  (no {fn}, skipped)")
            continue
        z = pd.read_csv(path)[["UniProt_ID", "mutant", "prediction"]]
        m = test.merge(z, on=["UniProt_ID", "mutant"], how="left")
        if m.prediction.isna().any():
            raise SystemExit(f"error: {fn} is missing scores for this fold")
        rho = E.spearman(m.DMS_score_std, m.prediction)
        print(f"  ESM-2 {tag:>4}  n={len(m)}  Spearman = {rho:.4f}")
        rows.append({"model": tag, "n": len(m), "spearman": rho})
    return pd.DataFrame(rows)


def ridge_curve(
    test: pd.DataFrame,
    pool: pd.DataFrame,
    embeddings: Path,
    draws: dict[str, list[str]],
    alphas: list[float],
) -> pd.DataFrame:
    from sklearn.linear_model import Ridge

    emb = np.load(embeddings, allow_pickle=True)

    def feats(df: pd.DataFrame) -> np.ndarray:
        return np.stack(
            [emb[f"{p}|{m}"] for p, m in zip(df.UniProt_ID, df.mutant)]
        ).astype(np.float32)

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
    zero_shot_table(args.data_dir, test)

    embeddings = args.data_dir / args.embeddings
    if not embeddings.exists():
        print(f"\nno {embeddings.name}; skipping the ridge curve")
        return 0

    draws = json.loads(args.draws.read_text())
    curve = ridge_curve(test, pool, embeddings, draws, args.alphas)

    print(f"\n=== ridge on {embeddings.name}, per draw ===")
    print(curve.to_string(index=False, float_format=lambda v: f"{v:7.4f}"))

    print("\n=== mean (std) over seeds ===")
    print(summarise(curve, args.alphas).to_string())

    out_path = args.data_dir / args.out
    curve.to_csv(out_path, index=False)
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
