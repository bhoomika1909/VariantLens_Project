"""Score EVERY possible substitution in each protein once, so the app only does lookups.

For each protein, writes <out>/raw_<UniProt_ID>.csv: one row per position, columns
A C D E ... (20 amino acids, alphabetical). Value = the model's fitness score for putting
that letter at that position (z-scored fitness: HIGHER = more tolerated, LOWER = more
damaging). The column for the original residue is the unmutated sequence's score.
These are RAW scores; converting them to a 0-1 damage value is a separate step.

Run on the Mac, in ~/vl with the venv active (needs train_lora.py next to it):
  python precompute_heatmaps.py --data data --adapter runs/final_all --max_res 256 --dry_run
  python precompute_heatmaps.py --data data --adapter runs/final_all --max_res 256 --only PTEN_HUMAN --limit_positions 10   # timing test
  caffeinate -i python precompute_heatmaps.py --data data --adapter runs/final_all --max_res 256 --out heatmaps
Finished proteins are skipped if you re-run, so an interruption costs little.
"""
import argparse, os, time
import numpy as np, pandas as pd
import train_lora as T

AA = "ACDEFGHIKLMNPQRSTVWY"


def build_batch(seq, pos):
    """The 20 windowed mutant sequences for one position, as (window, mutated_index) pairs."""
    wt = seq[pos - 1]
    return [T.make_window(seq, pos, wt, a) for a in AA]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--adapter", default="runs/final_all")
    ap.add_argument("--max_res", type=int, default=256, help="MUST match the adapter's training")
    ap.add_argument("--out", default="heatmaps")
    ap.add_argument("--only", default="", help="one UniProt_ID, e.g. PTEN_HUMAN")
    ap.add_argument("--limit_positions", type=int, default=0, help="timing test: first N positions only")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    T.MAX_RES = a.max_res

    seqs = pd.read_csv(f"{a.data}/selected_experiments.csv").set_index("UniProt_ID").target_seq
    if a.only:
        seqs = seqs[[a.only]]
    for pid, s in seqs.items():
        print(pid, "length", len(s), "->", len(s) * 20, "variants")
    if a.dry_run:
        pid = seqs.index[0]; s = seqs.iloc[0]
        w = build_batch(s, 175 if len(s) > 175 else 1)
        print("example: position", 175 if len(s) > 175 else 1, "window", len(w[0][0]),
              "mut idx", w[0][1], "letters", "".join(x[0][x[1]] for x in w))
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
    enc.eval(); head.eval()  # dropout OFF: deterministic scores

    os.makedirs(a.out, exist_ok=True)
    for pid, seq in seqs.items():
        path = f"{a.out}/raw_{pid}.csv"
        if os.path.exists(path) and not a.limit_positions:
            print("skip (exists):", path); continue
        L = a.limit_positions or len(seq)
        M = np.zeros((L, 20), dtype=np.float32)
        t0 = time.time()
        for p in range(1, L + 1):
            w = build_batch(seq, p)
            t = tok([x[0] for x in w], return_tensors="pt", padding=True).to(dev)
            idx = torch.tensor([x[1] + 1 for x in w], device=dev)
            with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=amp):
                h = enc(**t).last_hidden_state
                M[p - 1] = head(h[torch.arange(20), idx]).squeeze(-1).float().cpu().numpy()
            if p % 25 == 0 or p == L:
                el = time.time() - t0
                print(f"{pid} {p}/{L} elapsed {el/60:.1f} min, ETA {el/p*L/60:.1f} min", flush=True)
        df = pd.DataFrame(M, columns=list(AA)); df.insert(0, "position", range(1, L + 1))
        df.insert(1, "wt", list(seq[:L]))
        out = path if not a.limit_positions else f"{a.out}/timing_test_{pid}.csv"
        df.to_csv(out, index=False)
        print("wrote", out)


if __name__ == "__main__":
    main()
