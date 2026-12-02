"""Monte Carlo dropout uncertainty for the LoRA models, plus a calibration check.

Dropout stays ON at prediction time (as it was during training). Each variant is
scored `--passes` times; the mean is the prediction and the standard deviation
is the uncertainty. The check asks: are the high-uncertainty variants the ones
the model gets wrong?

Honest calibration test (adapter never saw the test protein):
  python uncertainty.py --data data --adapter lopo_p53 --max_res 510 \
      --holdout P53_HUMAN --fold 0 --passes 10 --out runs/unc_P53
Quick check first:  add  --limit 300
Needs train_lora.py in the same folder. Works on cuda, Apple mps or cpu.
"""
import argparse, os, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import train_lora as T


def summarize(df, bins=5):
    """df has columns: DMS_score_std (truth), mean, std. Returns (overall dict, per-bin table)."""
    err = (df["mean"] - df.DMS_score_std).abs()
    out = {
        "n": len(df),
        "spearman_mean_vs_truth": float(spearmanr(df["mean"], df.DMS_score_std)[0]),
        "spearman_std_vs_abs_error": float(spearmanr(df["std"], err)[0]),
        "mean_std": float(df["std"].mean()),
    }
    q = pd.qcut(df["std"].rank(method="first"), bins, labels=False)
    rows = []
    for b in range(bins):
        g = df[q == b]
        rows.append(dict(bin=b + 1, n=len(g), mean_std=g["std"].mean(),
                         mean_abs_error=(g["mean"] - g.DMS_score_std).abs().mean(),
                         spearman=float(spearmanr(g["mean"], g.DMS_score_std)[0])))
    return out, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--adapter", required=True, help="folder with adapter files and head.pt")
    ap.add_argument("--max_res", type=int, default=510, help="MUST match the adapter's training")
    ap.add_argument("--holdout", default="P53_HUMAN")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="score only this many variants (quick check)")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", default="runs/unc")
    a = ap.parse_args()
    T.MAX_RES = a.max_res

    import torch, torch.nn as nn
    from transformers import AutoTokenizer, EsmModel
    from peft import PeftModel

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    amp = dev == "cuda"
    print("device:", dev, "| max_res:", a.max_res)

    df = T.load_data(a.data)
    test = df[(df.UniProt_ID == a.holdout) & (df.position_fold == a.fold)].reset_index(drop=True)
    if a.limit:
        test = test.sample(n=min(a.limit, len(test)), random_state=0).reset_index(drop=True)
    print("variants:", len(test))

    tok = AutoTokenizer.from_pretrained(T.MODEL)
    enc = PeftModel.from_pretrained(EsmModel.from_pretrained(T.MODEL, add_pooling_layer=False), a.adapter).to(dev)
    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(enc.config.hidden_size, 1)).to(dev)
    head.load_state_dict(torch.load(f"{a.adapter}/head.pt", map_location=dev))
    enc.train(); head.train()  # dropout ON: the point of MC dropout

    preds = np.zeros((len(test), a.passes), dtype=np.float32)
    t0 = time.time()
    for s in range(0, len(test), a.bs):
        g = test.iloc[s:s + a.bs]
        w = [T.make_window(r.seq, r.position, r.wt, r.mt) for r in g.itertuples()]
        t = tok([x[0] for x in w], return_tensors="pt", padding=True).to(dev)
        pos = torch.tensor([x[1] + 1 for x in w], device=dev)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=amp):
            for p in range(a.passes):
                h = enc(**t).last_hidden_state
                preds[s:s + len(g), p] = head(h[torch.arange(len(pos)), pos]).squeeze(-1).float().cpu().numpy()
        if (s // a.bs) % 20 == 0:
            el = time.time() - t0
            print(f"{s}/{len(test)} elapsed {el/60:.1f} min" + (f", ETA {el/s*len(test)/60:.0f} min" if s else ""), flush=True)

    res = test[["UniProt_ID", "mutant", "position", "DMS_score_std"]].copy()
    res["mean"], res["std"] = preds.mean(1), preds.std(1)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(f"{a.out}/mc_predictions.csv", index=False)
    overall, table = summarize(res)
    table.to_csv(f"{a.out}/calibration_bins.csv", index=False)
    print(overall); print(table.round(3).to_string(index=False))
    pd.Series(overall).to_json(f"{a.out}/summary.json")


if __name__ == "__main__":
    main()
