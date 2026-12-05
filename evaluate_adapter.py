"""Evaluate a SAVED adapter without retraining: Spearman on a held-out protein or a position fold.

Use it when a training run was cut off before its final test step, or to re-check an adapter.
Needs train_lora.py in the same folder. Examples (Colab or Mac):
  python evaluate_adapter.py --data data --adapter /content/drive/MyDrive/VariantLens/runs/lopo_MSH2 \
      --mode protein --holdout MSH2_HUMAN --max_res 510
  python evaluate_adapter.py --data data --adapter runs/pos_fold1 --mode position --fold 1
  python evaluate_adapter.py --data data --adapter runs/lopo_MSH2 --mode protein --holdout MSH2_HUMAN --dry_run
--max_res MUST match the adapter's training (510 for the Colab runs, 256 for final_all).
Writes eval_result.json next to the adapter (or --out).
"""
import argparse, json, time
from types import SimpleNamespace
import numpy as np
import train_lora as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--mode", choices=["position", "protein"], required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--holdout", default="P53_HUMAN")
    ap.add_argument("--max_res", type=int, default=510)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out", default="")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    T.MAX_RES = a.max_res

    df = T.load_data(a.data)
    _, _, test = T.split(df, SimpleNamespace(mode=a.mode, fold=a.fold, holdout=a.holdout))
    test = test.reset_index(drop=True)
    print("test variants:", len(test), "| proteins:", sorted(test.UniProt_ID.unique()))
    if a.dry_run:
        return

    import torch, torch.nn as nn
    from transformers import AutoTokenizer, EsmModel
    from peft import PeftModel

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    amp = dev == "cuda"
    print("device:", dev, "| max_res:", a.max_res)
    tok = AutoTokenizer.from_pretrained(T.MODEL)
    enc = PeftModel.from_pretrained(EsmModel.from_pretrained(T.MODEL, add_pooling_layer=False), a.adapter).to(dev)
    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(enc.config.hidden_size, 1)).to(dev)
    head.load_state_dict(torch.load(f"{a.adapter}/head.pt", map_location=dev))
    enc.eval(); head.eval()

    preds, t0 = [], time.time()
    for s in range(0, len(test), a.bs):
        g = test.iloc[s:s + a.bs]
        w = [T.make_window(r.seq, r.position, r.wt, r.mt) for r in g.itertuples()]
        t = tok([x[0] for x in w], return_tensors="pt", padding=True).to(dev)
        pos = torch.tensor([x[1] + 1 for x in w], device=dev)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=amp):
            h = enc(**t).last_hidden_state
            preds.append(head(h[torch.arange(len(pos)), pos]).squeeze(-1).float().cpu().numpy())
        if (s // a.bs) % 50 == 0:
            el = time.time() - t0
            print(f"{s}/{len(test)} elapsed {el/60:.1f} min" + (f", ETA {el/s*len(test)/60:.0f} min" if s else ""), flush=True)

    res = {"args": vars(a), "n": len(test), "test": T.report(test, np.concatenate(preds))}
    print(json.dumps(res, indent=1))
    json.dump(res, open(a.out or f"{a.adapter}/eval_result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
