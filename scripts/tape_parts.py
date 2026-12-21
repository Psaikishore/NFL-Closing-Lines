"""Split, merge or download the Kalshi trade tape.

  python scripts/tape_parts.py split                 data/raw/kalshi_trades.parquet -> release/kalshi_trades_<year>.parquet (zstd)
  python scripts/tape_parts.py merge                 data/raw/kalshi_trades_<year>.parquet -> data/raw/kalshi_trades.parquet (optional;
                                                     every script reads the parts directly through pmrisk.tape.load_trades)
  python scripts/tape_parts.py download --repo OWNER/NAME --tag TAG
                                                     fetch the parts from a GitHub release into data/raw/

GitHub allows 2 GB per release asset, so the tape is shipped as one part per season.
"""

import argparse
import sys
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmrisk import DATA_RAW, ROOT

RELEASE = ROOT / "release"
YEARS = (2025, 2026)


def split():
    src = pq.ParquetFile(DATA_RAW / "kalshi_trades.parquet")
    RELEASE.mkdir(exist_ok=True)
    writers = {}
    for i in range(src.metadata.num_row_groups):
        t = src.read_row_group(i)
        years = pc.year(t.column("created_time"))
        for y in YEARS:
            part = t.filter(pc.equal(years, y))
            if part.num_rows == 0:
                continue
            if y not in writers:
                writers[y] = pq.ParquetWriter(RELEASE / f"kalshi_trades_{y}.parquet", t.schema, compression="zstd", compression_level=9)
            writers[y].write_table(part)
        print(f"row group {i + 1}/{src.metadata.num_row_groups}", end="\r")
    for w in writers.values():
        w.close()
    for y in writers:
        p = RELEASE / f"kalshi_trades_{y}.parquet"
        print(f"\n{p.name}: {pq.ParquetFile(p).metadata.num_rows:,} rows, {p.stat().st_size / 1e9:.2f} GB")


def merge():
    parts = sorted(DATA_RAW.glob("kalshi_trades_*.parquet"))
    out = DATA_RAW / "kalshi_trades.parquet"
    writer = None
    for p in parts:
        f = pq.ParquetFile(p)
        for i in range(f.metadata.num_row_groups):
            t = f.read_row_group(i)
            if writer is None:
                writer = pq.ParquetWriter(out, t.schema, compression="zstd")
            writer.write_table(t)
    writer.close()
    print(f"wrote {out}: {pq.ParquetFile(out).metadata.num_rows:,} rows")


def download(repo: str, tag: str):
    for y in YEARS:
        name = f"kalshi_trades_{y}.parquet"
        url = f"https://github.com/{repo}/releases/download/{tag}/{name}"
        dst = DATA_RAW / name
        if dst.exists():
            print(f"{name}: already present"); continue
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dst)
        print(f"{name}: {dst.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["split", "merge", "download"])
    ap.add_argument("--repo", help="OWNER/NAME of the GitHub repository (download)")
    ap.add_argument("--tag", default="v1.0", help="release tag that carries the tape parts (download)")
    a = ap.parse_args()
    if a.action == "split":
        split()
    elif a.action == "merge":
        merge()
    else:
        if not a.repo:
            ap.error("--repo OWNER/NAME is required for download")
        download(a.repo, a.tag)
