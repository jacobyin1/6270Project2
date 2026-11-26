"""Aggregate per-run metrics.json files into the proposal's Table 1 (mean +/- std over seeds).

Usage: python -I make_table.py --runs /shared_data0/edonson/traj_match/runs --out table1.md
"""
import argparse, glob, json, os, re
from collections import defaultdict

import numpy as np

ROWS = [("digress", "DiGress"), ("defog", "DeFoG"), ("bondedit", "Trajectory Matching: BondEdit"),
        ("atomgrow", "Trajectory Matching: AtomGrow (= primitive-only control)"),
        ("fraggrow", "Trajectory Matching: FragGrow")]
COLS = [("validity", "Validity %", 1, False), ("uniqueness", "Uniqueness %", 1, False),
        ("novelty", "Novelty %", 1, False), ("fcd", "FCD", 2, True),
        ("nspdk", "NSPDK x1e3", 1, True), ("scaf", "Scaffold", 2, False)]
# Full-data literature reference (TM paper Table 2, ZINC). NOT a matched control: those models were trained on the
# full 224,568-molecule training set for a much larger budget. Shown only as an upper bound (decision D4).
LIT = {"digress": dict(validity=95.0, fcd=3.48, nspdk=2.1, scaf=0.42),
       "defog": dict(validity=99.2, fcd=1.43, nspdk=0.8, scaf=0.59),
       "bondedit": dict(validity=98.8, fcd=1.41, nspdk=0.5, scaf=0.56),
       "atomgrow": dict(validity=98.2, fcd=1.24, nspdk=0.6, scaf=0.52),
       "fraggrow": dict(validity=98.9, fcd=1.22, nspdk=0.4, scaf=0.51)}


def fmt(vals, nd):
    if not vals:
        return "TBD"
    if len(vals) == 1:
        return f"{vals[0]:.{nd}f}"
    return f"{np.mean(vals):.{nd}f}±{np.std(vals, ddof=1):.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/shared_data0/edonson/traj_match/runs")
    ap.add_argument("--out", default="/home/edonson/traj_match/docs/table1.md")
    a = ap.parse_args()
    got = defaultdict(lambda: defaultdict(list))
    lat = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(a.runs, "*_s[0-9]", "metrics.json"))):
        m = re.match(r"(.+)_s(\d+)$", os.path.basename(os.path.dirname(p)))
        if not m:
            continue
        d = json.load(open(p))
        for k, *_ in COLS:
            if k in d and d[k] is not None:
                got[m.group(1)][k].append(d[k] * (1e3 if k == "nspdk" else 1))
        lp = glob.glob(os.path.join(os.path.dirname(p), "latency_*.json"))
        if lp:
            j = json.load(open(lp[0]))
            lat[m.group(1)].append(j["seconds"] / j["n"] * 10000)  # seconds per 10k samples
    lines = ["| Method | " + " | ".join(c[1] for c in COLS) + " | Latency s/10k | n seeds |",
             "|" + "---|" * (len(COLS) + 3)]
    for key, label in ROWS:
        cells = [fmt(got[key].get(k, []), nd) for k, _, nd, _ in COLS]
        n = max((len(v) for v in got[key].values()), default=0)
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {fmt(lat.get(key, []), 0)} | {n} |")
    lines += ["", "Full-data literature reference (TM paper Table 2) — upper bound, NOT a matched control:",
              "", "| Method | " + " | ".join(c[1] for c in COLS) + " |", "|" + "---|" * (len(COLS) + 1)]
    for key, label in ROWS:
        lines.append(f"| {label} | " + " | ".join(
            (f"{LIT[key][k]:.{nd}f}" if k in LIT[key] else "—") for k, _, nd, _ in COLS) + " |")
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
