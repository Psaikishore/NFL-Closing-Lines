"""Compare regenerated result files with a saved copy, number by number.

  python scripts/compare_results.py BASELINE_DIR [--tol 1e-6]

Walks every .json and .csv under data/processed that also exists under BASELINE_DIR, flattens it, and prints
the entries whose values differ by more than the tolerance (relative, with an absolute floor). Used to check
that run_all.sh reproduces the numbers in the report.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmrisk import DATA_PROCESSED


def flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{p}.{k}" if p else str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{p}[{i}]")
    else:
        yield p, o


def differs(a, b, tol):
    try:
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return False
        return abs(fa - fb) > tol * max(1.0, abs(fa), abs(fb))
    except (TypeError, ValueError):
        return str(a) != str(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()
    base = Path(a.baseline)
    n_files = n_diff_files = 0
    for new in sorted(DATA_PROCESSED.rglob("*")):
        if new.suffix not in (".json", ".csv") or not new.is_file():
            continue
        old = base / new.relative_to(DATA_PROCESSED)
        if not old.exists():
            continue
        n_files += 1
        if new.suffix == ".json":
            A = dict(flat(json.load(open(old)))); B = dict(flat(json.load(open(new))))
            diffs = [(k, A.get(k), B.get(k)) for k in sorted(set(A) | set(B)) if differs(A.get(k), B.get(k), a.tol)]
        else:
            try:
                da, db = pd.read_csv(old), pd.read_csv(new)
            except Exception as e:
                print(f"{new.relative_to(DATA_PROCESSED)}: could not read ({e})"); continue
            if da.shape != db.shape or list(da.columns) != list(db.columns):
                diffs = [("shape/columns", da.shape, db.shape)]
            else:
                diffs = []
                for c in da.columns:
                    for i, (x, y) in enumerate(zip(da[c], db[c])):
                        if differs(x, y, a.tol):
                            diffs.append((f"{c}[{i}]", x, y))
                            if len(diffs) > 20:
                                break
                    if len(diffs) > 20:
                        break
        if diffs:
            n_diff_files += 1
            print(f"\n{new.relative_to(DATA_PROCESSED)}: {len(diffs)} differences (showing up to 8)")
            for k, x, y in diffs[:8]:
                print(f"   {k}: {x} -> {y}")
    print(f"\n{n_files} files compared, {n_diff_files} with differences beyond tol={a.tol}")


if __name__ == "__main__":
    main()
