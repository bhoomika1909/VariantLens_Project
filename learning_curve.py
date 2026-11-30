"""Low-N learning curve: how many labels from a NEW protein until fine-tuning helps?

Needs the adapter from a finished leave-one-protein-out run of train_lora.py:
  python train_lora.py --mode protein --holdout P53_HUMAN --out runs/lopo_P53
Then:
  python learning_curve.py --data data --holdout P53_HUMAN --adapter runs/lopo_P53 --out runs/curve_P53

Design (position-disjoint, so no leakage through shared positions):
  test pool  = held-out protein, position_fold == 0   (never used for training)
  label pool = held-out protein, position_fold != 0   (N labels drawn from here)
N = 0 is the cross-protein model with no target labels. ESM zero-shot (masked
marginals) is a separate line from Vasudha's notebook 02.
For the ridge-on-embeddings baseline use the SAME draws: draws.json lists them.
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from train_lora import load_data, make_window, MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--holdout", default="P53_HUMAN")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--ns", type=int, nargs="+", default=[10, 50, 100, 500])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=50)  # fixed: no val set at tiny N
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", default="runs/curve")
    a = ap.parse_args()

    import torch, torch.nn as nn
    from transformers import AutoTokenizer, EsmModel
    from peft import PeftModel

    df = load_data(a.data)
    df = df[df.UniProt_ID == a.holdout].reset_index(drop=True)
    test = df[df.position_fold == 0].reset_index(drop=True)
    pool = df[df.position_fold != 0].sort_values("mutant").reset_index(drop=True)
    print(f"test {len(test)}  label pool {len(pool)}")

    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL)
    base = EsmModel.from_pretrained(MODEL, add_pooling_layer=False)
    enc = PeftModel.from_pretrained(base, a.adapter, is_trainable=True).to(dev)
    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(enc.config.hidden_size, 1)).to(dev)
    head.load_state_dict(torch.load(f"{a.adapter}/head.pt", map_location=dev))
    params = [p for p in enc.parameters() if p.requires_grad] + list(head.parameters())
    init = [p.detach().clone() for p in params]  # reset to this before every run

    def encode(g):
        w = [make_window(r.seq, r.position, r.wt, r.mt) for r in g.itertuples()]
        t = tok([x[0] for x in w], return_tensors="pt", padding=True).to(dev)
        pos = torch.tensor([x[1] + 1 for x in w], device=dev)
        y = torch.tensor(g.DMS_score_std.values, dtype=torch.float32, device=dev)
        return t, pos, y

    def forward(t, pos):
        h = enc(**t).last_hidden_state
        return head(h[torch.arange(len(pos)), pos]).squeeze(-1).float()

    def evaluate():
        enc.eval(); head.eval(); out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for s in range(0, len(test), 16):
                t, pos, _ = encode(test.iloc[s:s + 16]); out.append(forward(t, pos).cpu().numpy())
        return float(spearmanr(np.concatenate(out), test.DMS_score_std)[0])

    def reset():
        for p, i in zip(params, init):
            p.data.copy_(i)

    os.makedirs(a.out, exist_ok=True)
    rows, draws = [], {}
    reset(); rows.append(dict(N=0, seed=0, spearman=evaluate())); print(rows[-1])
    for n in a.ns:
        for seed in range(a.seeds):
            rng = np.random.RandomState(1000 * n + seed)
            idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
            draws[f"{n}_{seed}"] = pool.mutant.iloc[idx].tolist()
            sub = pool.iloc[idx]
            reset(); torch.manual_seed(seed)
            opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
            scaler = torch.amp.GradScaler("cuda")
            enc.train(); head.train()
            for _ in range(a.steps):
                b = sub.sample(n=min(a.bs, len(sub)), random_state=int(rng.randint(1 << 30)))
                t, pos, y = encode(b)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = nn.functional.mse_loss(forward(t, pos), y)
                opt.zero_grad(); scaler.scale(loss).backward()
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update()
            rows.append(dict(N=n, seed=seed, spearman=evaluate())); print(rows[-1])
            pd.DataFrame(rows).to_csv(f"{a.out}/curve.csv", index=False)  # save as we go
            json.dump(draws, open(f"{a.out}/draws.json", "w"))
    r = pd.DataFrame(rows)
    print(r.groupby("N").spearman.agg(["mean", "std", "count"]))


if __name__ == "__main__":
    main()
