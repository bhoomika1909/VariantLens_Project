"""Conservation feature ablation: does explicit evolutionary information help?

Committed scope item 2. Builds per-mutation conservation features from the
alignments ProteinGym ships (see `variantlens/conservation.py`), then runs:

* ``alignment_logodds`` - the alignment's log-odds on its own, no training.
  The classic "count the relatives" score, and the thing ESM-2 zero-shot has to
  beat to show the language model adds anything over an alignment. Uncovered
  positions score 0, "no evidence either way", as set in
  `variantlens/conservation.py` before any result was seen.
* ``alignment_logodds_medianfill`` - the same, with uncovered positions given
  the protein's median log-odds instead. Logged as a sensitivity check, not a
  second method: TP53's unaligned stretches are strongly tolerated, so the fill
  moves its score from 0.445 to 0.351, and the median version is the one that
  matches ProteinGym's published site-independent score for TP53 (0.350).
* ``onehot_blosum_cons_ridge`` - one-hot + BLOSUM62 + conservation, ridge.
* ``frozen_esm2_150M_cons_ridge`` / ``_cons_gbm`` - frozen ESM-2 150M
  embeddings + conservation, with the same settings as the frozen baselines in
  notebook 03 (ridge alpha=10, GBM 200 iterations, seed 0).

Every trained method runs on the shared position folds and leave-one-protein-
out, with the same ClinVar guard as notebook 03, and is logged to MLflow. Each
one's predictions are saved beside the others so calibration and error analysis
can use them.

First fetch the alignments:

    python scripts/fetch_msas.py --raw-dir ../variantlens_raw --data-dir ../variantlens_data

Then:

    python scripts/conservation_ablation.py --raw-dir ../variantlens_raw --data-dir ../variantlens_data
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from variantlens import (  # noqa: E402
    baselines as B,
    conservation as C,
    crossval as CV,
    embeddings as EM,
    evaluation as E,
    splits as S,
    tracking,
)

REPO_DIR = Path(__file__).resolve().parents[1]
METHODS = ["alignment_logodds", "alignment_logodds_medianfill", "onehot_blosum_cons_ridge",
           "frozen_esm2_150M_cons_ridge", "frozen_esm2_150M_cons_gbm"]


def build_features(raw: Path, data: Path, dms: pd.DataFrame, sequences: dict) -> pd.DataFrame:
    reference = pd.read_csv(raw / "DMS_substitutions.csv")
    selected = pd.read_csv(data / "selected_experiments.csv")
    rows = reference[reference["DMS_id"].isin(selected["DMS_id"])]

    profiles = {}
    for r in rows.itertuples():
        a2m = raw / "msa" / r.MSA_filename
        weights = raw / "msa" / f"{r.UniProt_ID}_theta_{r.MSA_theta:g}.npy"
        t0 = time.time()
        codes, w, positions = C.load_alignment(a2m, weights)
        profiles[r.UniProt_ID] = C.site_profile(codes, w, positions)
        if len(positions) != r.MSA_num_cov:
            raise SystemExit(
                f"error: {r.UniProt_ID} has {len(positions)} focus columns, "
                f"ProteinGym reports {r.MSA_num_cov}"
            )
        print(f"  {r.UniProt_ID}: {len(w):,} sequences, N_eff {w.sum():,.1f}, "
              f"{len(positions)}/{len(sequences[r.UniProt_ID])} positions covered "
              f"({time.time() - t0:.0f}s)")

    table = C.mutation_features(dms, profiles, sequences)
    cov = table.groupby("UniProt_ID")["covered"].mean()
    print("  mutations at covered positions:",
          ", ".join(f"{p} {v:.0%}" for p, v in cov.items()))
    return table


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--no-log", action="store_true", help="evaluate but do not log")
    args = ap.parse_args()
    data = args.data_dir

    dms = pd.read_csv(data / "dms_selected.csv")
    clinical = pd.read_csv(data / "clinical_selected.csv")
    selected = pd.read_csv(data / "selected_experiments.csv")
    split_table = S.load(data / "splits.csv")
    sequences = dict(zip(selected["UniProt_ID"], selected["target_seq"]))
    lengths = {p: len(s) for p, s in sequences.items()}

    print("=== conservation features ===")
    cons = build_features(args.raw_dir, data, dms, sequences)
    cons.to_csv(data / "conservation_features.csv", index=False)
    print(f"  wrote {data / 'conservation_features.csv'}")

    if not args.no_log:
        tracking.setup(data)

    def save(name: str, split_name: str, frame: pd.DataFrame) -> None:
        cols = ["UniProt_ID", "mutant", "position", "DMS_score_std", "prediction"]
        out = data / f"predictions_{name}_{split_name}.csv"
        frame[cols].to_csv(out, index=False)
        shutil.copy(out, REPO_DIR / "predictions" / out.name)

    # --- the alignment alone, no training: evaluated like zero-shot --------
    for name in ("alignment_logodds", "alignment_logodds_medianfill"):
        if name not in args.methods:
            continue
        print(f"\n=== {name} (no training) ===")
        preds = dms.merge(cons, on=["UniProt_ID", "mutant"])
        preds["prediction"] = preds["log_odds"]
        if name.endswith("medianfill"):
            # The median over covered positions only: an alignment statistic,
            # computed without labels, like the zero fill it replaces.
            med = preds[preds.covered == 1].groupby("UniProt_ID")["log_odds"].median()
            gap = preds.covered == 0
            preds.loc[gap, "prediction"] = preds.loc[gap, "UniProt_ID"].map(med)
        clin = CV.attach_clinvar_predictions(clinical, preds)
        metrics = E.summarise(name, "position", preds, clin)
        if not args.no_log:
            tracking.log_run(method=name, split="position", metrics=metrics,
                             model="msa_site_independent", n_train=0)
        per = ", ".join(f"{p.split('_')[0]} {metrics.get(f'spearman_{p}', float('nan')):.3f}"
                        for p in ("P53_HUMAN", "PTEN_HUMAN", "MSH2_HUMAN"))
        print(f"  pooled rho = {metrics['spearman_pooled']:.3f} ({per}), "
              f"ClinVar AUC = {metrics.get('auc_pooled', float('nan')):.3f}")
        # Same number on both splits by construction; one file, like zero-shot.
        cols = ["UniProt_ID", "mutant", "position", "DMS_score_std", "prediction"]
        out = data / f"predictions_{name}.csv"
        preds[cols].to_csv(out, index=False)
        shutil.copy(out, REPO_DIR / "predictions" / out.name)

    def run_method(name, fit_predict, model_label):
        """Notebook 03's run_method: both splits, ClinVar guard, log, save."""
        print(f"\n=== {name} ===")
        t0 = time.time()
        print(" position folds:")
        by_position = CV.run_position_folds(dms, split_table, fit_predict)
        print(" leave-one-protein-out:")
        by_protein = CV.run_protein_folds(dms, split_table, fit_predict)

        per_fold = []
        for fold in range(split_table["position_fold"].max() + 1):
            safe = S.clinvar_for_position_fold(clinical, split_table, fold)
            per_fold.append(CV.attach_clinvar_predictions(safe, by_position))
        clinvar_position = pd.concat(per_fold, ignore_index=True)
        clinvar_protein = CV.attach_clinvar_predictions(clinical, by_protein)

        for split_name, preds, cv in (("position", by_position, clinvar_position),
                                      ("protein", by_protein, clinvar_protein)):
            metrics = E.summarise(name, split_name, preds, cv)
            if not args.no_log:
                tracking.log_run(method=name, split=split_name, metrics=metrics,
                                 model=model_label, seed=0, n_train=len(dms))
            save(name, split_name, preds)
            print(f"  {split_name:>8}: pooled rho = {metrics['spearman_pooled']:.3f}")
        print(f"  ({(time.time() - t0) / 60:.1f} min)")

    def onehot_blosum_cons(df):
        return np.hstack([B.onehot_features(df, lengths, with_blosum=True),
                          C.feature_matrix(df, cons)])

    if "onehot_blosum_cons_ridge" in args.methods:
        run_method("onehot_blosum_cons_ridge", B.ridge(onehot_blosum_cons),
                   "onehot+blosum62+conservation")

    needs_emb = [m for m in args.methods if m.startswith("frozen")]
    if needs_emb:
        emb = EM.load(data / "embeddings_150M_difference.npz")
        print(f"\nloaded {len(emb):,} cached 150M embeddings, dim {EM.dimension(emb)}")

        def embedded_cons(df):
            return np.hstack([B.embedding_features(df, emb), C.feature_matrix(df, cons)])

        if "frozen_esm2_150M_cons_ridge" in args.methods:
            run_method("frozen_esm2_150M_cons_ridge", B.ridge(embedded_cons, alpha=10.0),
                       "esm2_150M_frozen+conservation")
        if "frozen_esm2_150M_cons_gbm" in args.methods:
            run_method("frozen_esm2_150M_cons_gbm", B.gbm(embedded_cons, seed=0, max_iter=200),
                       "esm2_150M_frozen+conservation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
