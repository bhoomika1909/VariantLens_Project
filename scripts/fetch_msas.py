"""Fetch the three ProteinGym alignments this project uses, and their weights.

ProteinGym ships one multiple sequence alignment per assay, plus per-sequence
weights, but only inside two archives covering every assay in the benchmark:
`DMS_msa_files.zip` is about 1.5 GB. We need three files out of it, so this
script reads only those members over HTTP range requests instead of downloading
the whole archive. The server supports ranges; if it ever stops, the request
fails loudly rather than silently pulling 1.5 GB.

Which alignment belongs to which assay is read from ProteinGym's own reference
file (`DMS_substitutions.csv`, column `MSA_filename`), not typed in here.

Locally:

    python scripts/fetch_msas.py --raw-dir ../variantlens_raw --data-dir ../variantlens_data

Writes `<raw-dir>/msa/*.a2m` and `<raw-dir>/msa/*.npy`. Neither is committed.
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

BASE = "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/"
MSA_ZIP = BASE + "DMS_msa_files.zip"
WEIGHTS_ZIP = BASE + "DMS_msa_weights.zip"


class HTTPRangeFile(io.RawIOBase):
    """A read-only, seekable view of a remote file, one range request per read."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head, timeout=60) as r:
            if r.headers.get("Accept-Ranges") != "bytes":
                raise SystemExit(f"error: {url} does not support range requests")
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size or len(buffer) == 0:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            if r.status != 206:
                raise SystemExit(f"error: expected a partial response, got {r.status}")
            data = r.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def extract(url: str, wanted: dict[str, str], out_dir: Path) -> None:
    """Pull the members named in `wanted` (full path or basename) into `out_dir`."""
    remote = io.BufferedReader(HTTPRangeFile(url), buffer_size=8 * 1024 * 1024)
    with zipfile.ZipFile(remote) as archive:
        names = set(archive.namelist())
        by_base = {Path(n).name: n for n in names if not n.endswith("/")}
        for key, label in wanted.items():
            member = key if key in names else by_base.get(key)
            if member is None:
                raise SystemExit(f"error: {key} ({label}) is not in {url}")
            base = Path(member).name
            target = out_dir / base
            if target.exists():
                print(f"  have {base}")
                continue
            info = archive.getinfo(member)
            print(f"  {label}: {base} ({info.compress_size / 1e6:.1f} MB compressed)")
            with archive.open(info) as src, open(target, "wb") as dst:
                while chunk := src.read(4 * 1024 * 1024):
                    dst.write(chunk)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    args = ap.parse_args()

    reference = pd.read_csv(args.raw_dir / "DMS_substitutions.csv")
    selected = pd.read_csv(args.data_dir / "selected_experiments.csv")
    rows = reference[reference["DMS_id"].isin(selected["DMS_id"])]
    if len(rows) != len(selected):
        raise SystemExit("error: some selected assays are missing from DMS_substitutions.csv")

    out_dir = args.raw_dir / "msa"
    out_dir.mkdir(parents=True, exist_ok=True)

    msas = {r.MSA_filename: r.UniProt_ID for r in rows.itertuples()}
    print("alignments:")
    extract(MSA_ZIP, msas, out_dir)

    # The weights archive names its files after the protein and the clustering
    # threshold (column MSA_theta), not after the alignment. The same names
    # also appear under DMS_msa_weights_for_MSA_Transformer/, which is a
    # different weighting, so the full path is given. build_conservation.py
    # checks each file's length against its alignment before using it.
    weights = {}
    for r in rows.itertuples():
        weights[f"DMS_msa_weights/{r.UniProt_ID}_theta_{r.MSA_theta:g}.npy"] = r.UniProt_ID
    print("weights:")
    try:
        extract(WEIGHTS_ZIP, weights, out_dir)
    except SystemExit as err:
        # Report the names the archive does hold, so the mapping can be fixed
        # rather than guessed again.
        remote = io.BufferedReader(HTTPRangeFile(WEIGHTS_ZIP), buffer_size=1 << 20)
        with zipfile.ZipFile(remote) as archive:
            names = [n for n in archive.namelist()
                     if any(p in n for p in ("P53_HUMAN", "PTEN_HUMAN", "MSH2_HUMAN"))]
        print(err, "\n  candidates:", names, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
