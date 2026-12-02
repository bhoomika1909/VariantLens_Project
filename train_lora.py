"""LoRA fine-tuning of ESM-2 on ProteinGym DMS scores (Track B skeleton).

Reads the four CSVs in data/. REPLACE the split + evaluation bits with the
shared repo modules (splits, evaluation, leakage guard, MLflow logging) once
you've pulled them, so every method uses identical folds.

Examples (Colab):
  python train_lora.py --data data --mode position --fold 0
  python train_lora.py --data data --mode protein --holdout P53_HUMAN
  python train_lora.py --data data --mode all --fold 0 --epochs 2        # final adapter for the app
  python train_lora.py --data data --mode position --fold 0 --dry_run   # no GPU needed
"""
import argparse, json, os, random, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr

MODEL = "facebook/esm2_t30_150M_UR50D"
MAX_RES = 510  # 512 tokens minus CLS/EOS


def load_data(d):
    dms = pd.read_csv(f"{d}/dms_selected.csv")
    spl = pd.read_csv(f"{d}/splits.csv")
    seqs = pd.read_csv(f"{d}/selected_experiments.csv").set_index("UniProt_ID").target_seq
    df = dms.merge(spl, on=["UniProt_ID", "mutant", "position"])
    df["wt"], df["mt"] = df.mutant.str[0], df.mutant.str[-1]
    df["seq"] = df.UniProt_ID.map(seqs)
    bad = (df.apply(lambda r: r.seq[r.position - 1] != r.wt, axis=1)).sum()
    assert bad == 0, f"{bad} variants whose wild-type residue doesn't match the sequence"
    return df


def make_window(seq, pos, wt, mt):
    """Mutant sequence, cropped to MAX_RES around the mutation. Returns (seq, 0-based idx)."""
    i = pos - 1
    start = 0 if len(seq) <= MAX_RES else min(max(0, i - MAX_RES // 2), len(seq) - MAX_RES)
    w = seq[start:start + MAX_RES]
    j = i - start
    return w[:j] + mt + w[j + 1:], j


def split(df, a):
    """train / val (early stopping) / test. Test = held-out fold or protein."""
    if a.mode == "position":
        test = df[df.position_fold == a.fold]
        rest = df[df.position_fold != a.fold]
        val = rest[rest.position_fold == (a.fold + 1) % 5]
        train = rest[rest.position_fold != (a.fold + 1) % 5]
    elif a.mode == "all":  # final model for the app: every protein, one position fold for early stopping
        val = df[df.position_fold == a.fold]
        train = df[df.position_fold != a.fold]
        test = val.iloc[:0]  # no test set: nothing is held out for a fair score
    else:  # leave-one-protein-out; val = one position fold of the training proteins
        test = df[df.UniProt_ID == a.holdout]
        rest = df[df.UniProt_ID != a.holdout]
        val = rest[rest.position_fold == 0]
        train = rest[rest.position_fold != 0]
    return train, val, test


def report(df, pred):
    out = {}
    for p, g in df.assign(pred=pred).groupby("UniProt_ID"):
        out[p] = float(spearmanr(g.pred, g.DMS_score_std)[0])
    out["pooled"] = float(spearmanr(pred, df.DMS_score_std)[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--mode", choices=["position", "protein", "all"], default="position")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--holdout", default="P53_HUMAN")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_res", type=int, default=510, help="crop length; lower = faster on a Mac")
    ap.add_argument("--out", default="runs/lora")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()

    df = load_data(a.data)
    train, val, test = split(df, a)
    print({k: len(v) for k, v in dict(train=train, val=val, test=test).items()})
    if a.dry_run:
        ex = train.iloc[0]
        s, j = make_window(ex.seq, ex.position, ex.wt, ex.mt)
        print("example window len", len(s), "mut idx", j, s[j], "->", ex.mutant)
        return

    import torch, torch.nn as nn
    from transformers import AutoTokenizer, EsmModel
    global MAX_RES
    MAX_RES = a.max_res
    from peft import LoraConfig, get_peft_model

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    amp = dev == "cuda"  # fp16 autocast only on NVIDIA; fp32 elsewhere
    print("device:", dev)
    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = EsmModel.from_pretrained(MODEL, add_pooling_layer=False)  # fp32 weights + fp16 autocast
    enc = get_peft_model(enc, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.1,
                                         target_modules=["query", "value"]))
    enc.print_trainable_parameters()
    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(enc.config.hidden_size, 1))
    enc.to(dev); head.to(dev)

    def batches(d, shuffle):
        idx = np.random.permutation(len(d)) if shuffle else np.arange(len(d))
        for s in range(0, len(d), a.bs):
            g = d.iloc[idx[s:s + a.bs]]
            w = [make_window(r.seq, r.position, r.wt, r.mt) for r in g.itertuples()]
            t = tok([x[0] for x in w], return_tensors="pt", padding=True).to(dev)
            pos = torch.tensor([x[1] + 1 for x in w], device=dev)  # +1 for CLS
            y = torch.tensor(g.DMS_score_std.values, dtype=torch.float32, device=dev)
            yield t, pos, y

    def forward(t, pos):
        h = enc(**t).last_hidden_state
        return head(h[torch.arange(len(pos)), pos]).squeeze(-1).float()

    def predict(d):
        enc.eval(); head.eval(); out = []
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=amp):
            for t, pos, _ in batches(d, False):
                out.append(forward(t, pos).cpu().numpy())
        return np.concatenate(out)

    params = [p for p in enc.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    os.makedirs(a.out, exist_ok=True)
    best, bad_epochs = -1, 0
    best_state = [p.detach().clone() for p in params]
    for ep in range(a.epochs):
        enc.train(); head.train()
        t0, nb = time.time(), -(-len(train) // a.bs)
        for k, (t, pos, y) in enumerate(batches(train, True)):
            if k % 100 == 0:
                el = time.time() - t0
                print(f"epoch {ep} batch {k}/{nb} elapsed {el/60:.1f} min" + (f", epoch ETA {el/k*nb/60:.0f} min" if k else ""), flush=True)
            with torch.autocast(dev, dtype=torch.float16, enabled=amp):
                loss = nn.functional.mse_loss(forward(t, pos), y) / a.accum
            scaler.scale(loss).backward()
            if (k + 1) % a.accum == 0:
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad()
        v = report(val, predict(val))["pooled"]
        print(f"epoch {ep} val spearman {v:.3f}")
        if v > best:  # checkpoint to Drive-backed --out every improvement
            best, bad_epochs = v, 0
            best_state = [p.detach().clone() for p in params]
            enc.save_pretrained(a.out); torch.save(head.state_dict(), f"{a.out}/head.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= a.patience:
                break

    for p, b in zip(params, best_state):  # evaluate the best epoch, not the last
        p.data.copy_(b)
    res = {"args": vars(a), "best_val": best, "test": report(test, predict(test)) if len(test) else None}
    print(json.dumps(res, indent=1))
    json.dump(res, open(f"{a.out}/result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
