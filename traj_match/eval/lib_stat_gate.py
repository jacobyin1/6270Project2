#!/usr/bin/env python3
"""Second gate attempt for E3/GRPO (D30). CPU-only, no GPU, no training.

Background. D15 gated GRPO on E0's proxy-reward fidelity: a 781-step proxy run had to rank action
libraries the way a full-length run does, at Spearman rho >= 0.7. It measured 0.19 WITHIN the fragment
family -- exactly the family GRPO would search -- so D23 declined to run GRPO rather than optimize a
reward the gate calls uninformative. E2's three refinement rounds then corroborated this independently:
best rewards -12.42 -> -13.95 -> -12.84, non-monotone, no progress in three rounds.

What this script tests. GRPO is not blocked by compute, it is blocked by the absence of a CHEAP reward
that correlates with full-length quality. The one candidate that would cost essentially nothing is a
STATIC statistic of the library itself -- template count, size distribution, ring content, weight
concentration, FragGrow overlap, or the mean actions/molecule a decomposition pass reports (300 molecules
on CPU, seconds). If any such statistic ranks libraries like full-length NSPDK does, it is a zero-cost
reward and the gate can be re-run against it properly.

PRE-REGISTERED, stated before looking at the output (section 6o / D30):
  * pass requires Spearman |rho| >= 0.7, the same bar as D15, computed on the FIXED-LIBRARY runs only --
    that is the regime where library contents are the only thing that varies, so the question is
    well-posed there and nowhere else;
  * AND at least 8 DISTINCT libraries in that regime.
The second condition is why I expect a fail and am saying so in advance: the fixed-library runs are
e5/{t1,t2,t3,t5,uniform} plus e9_fix_{freqdep,random}_s0, and five of those seven share one identical
library (compogrow_freq_s0's) differing only in omega temperature. That is 3 distinct libraries, not 8.
A correlation fitted on 3 points is not a gate, and reporting one as if it were would be worse than
reporting the negative. E10's six runs add distinct libraries (one per rule per seed), so this script is
written to be re-run when they land, at which point the count reaches 9.

The all-runs correlation is printed too, but it is NOT the gate: it mixes online and fixed runs, whose
5x-17x schedule effect (section 6o) dwarfs any library effect and would manufacture a correlation with
whatever statistic happens to track regime membership.
"""
import json, os, sys, glob, argparse, collections, math

R = "/shared_data0/edonson/traj_match"


def spearman(xs, ys):
    """Rank correlation, no scipy. Average ranks for ties."""
    n = len(xs)
    if n < 3:
        return None
    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        rk = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                rk[order[k]] = avg
            i = j + 1
        return rk
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return num / (dx * dy) if dx and dy else None


def parse_key(key):
    """A template key is json.dumps([[atom_types], [edges]]) (tm/compogrow.py:pattern_key via _canon).
    Edges are (j, l, order) triples over the created nodes, with -1 standing for the anchor atom.
    So the realized subgraph has size+1 nodes (created atoms plus the anchor) and len(edges) edges,
    and for a connected pattern cycles = len(edges) - (size + 1) + 1 = len(edges) - size.
    `tm/compogrow.py:template_size` is len(json.loads(key)[0]); this reproduces it and adds the edges."""
    t, e = json.loads(key)
    return len(t), len(e)


def lib_stats(path):
    L = json.load(open(path))
    keys = L["templates"] if isinstance(L, dict) else list(L)
    w = (L.get("weights") or {}) if isinstance(L, dict) else {}
    sizes, rings = [], 0
    for k in keys:
        try:
            sz, ne = parse_key(k)
        except Exception:
            sz, ne = 0, 0
        sizes.append(sz)
        if ne - sz > 0:
            rings += 1
    cnt = collections.Counter(sizes)
    n = max(1, len(keys))
    tot = sum(w.get(k, 0.0) for k in keys) or 1.0
    ps = [w.get(k, 0.0) / tot for k in keys]
    ent = -sum(p * math.log(p) for p in ps if p > 0)
    return {
        "n_templates": len(keys),
        "mean_size": sum(sizes) / n,
        "frac_size2": cnt[2] / n,
        "frac_size3": cnt[3] / n,
        "frac_size4": cnt[4] / n,
        "ring_templates": rings,
        "weight_entropy": ent,
        "weight_top1": max(ps) if ps else 0.0,
    }


# (label, run dir, library used, regime). Fixed-library arms are the gate set.
FIXED = [
    ("e5/t1",             "e5/t1",             "runs/compogrow_freq_s0/final_library.json"),
    ("e5/t2",             "e5/t2",             "runs/compogrow_freq_s0/final_library.json"),
    ("e5/t3",             "e5/t3",             "runs/compogrow_freq_s0/final_library.json"),
    ("e5/t5",             "e5/t5",             "runs/compogrow_freq_s0/final_library.json"),
    ("e5/uniform",        "e5/uniform",        "runs/e5/lib_uniform.json"),
    ("e9_fix_freqdep_s0", "e9_fix_freqdep_s0", "runs/compogrow_freqdep_s0/final_library.json"),
    ("e9_fix_random_s0",  "e9_fix_random_s0",  "runs/compogrow_random_s0/final_library.json"),
] + [(f"e10_fix_{r}_s{s}", f"e10_fix_{r}_s{s}", f"runs/compogrow_{r}_s{s}/final_library.json")
     for s in (1, 2) for r in ("freq", "freqdep", "random")]

ONLINE = [(d, d, f"runs/{d}/final_library.json") for d in
          [f"compogrow_{r}_s{s}" for r in ("freq", "freqdep", "random") for s in (0, 1, 2)] +
          [f"e8_t3_{r}_s{s}" for r in ("freq", "freqdep", "random") for s in (0, 1, 2)] +
          ["e11_early_freq_s0"]]

STATS = ["n_templates", "mean_size", "frac_size2", "frac_size3", "frac_size4",
         "ring_templates", "weight_entropy", "weight_top1", "mean_actions"]


def collect(rows):
    out = []
    for label, d, lib in rows:
        md = os.path.join(R, "runs", d, "metrics.json")
        lp = os.path.join(R, lib)
        if not (os.path.isfile(md) and os.path.isfile(lp)):
            continue
        m = json.load(open(md))
        s = lib_stats(lp)
        ts = os.path.join(R, "runs", d, "traj_stats.json")
        s["mean_actions"] = json.load(open(ts)).get("mean_actions") if os.path.isfile(ts) else None
        s["_label"] = label
        s["_libkey"] = os.path.realpath(lp)
        s["nspdk"] = m["nspdk"]
        s["fcd"] = m["fcd"]
        out.append(s)
    return out


def report(name, rows, gate=False, rho_min=0.7, min_libs=8):
    print(f"\n=== {name}: {len(rows)} runs, "
          f"{len({r['_libkey'] for r in rows})} distinct libraries ===")
    if not rows:
        print("  (none present yet)")
        return
    w = max(len(r["_label"]) for r in rows)
    hdr = "  " + "run".ljust(w) + "  " + "".join(s[:11].rjust(13) for s in STATS) + "       nspdk      fcd"
    print(hdr)
    for r in sorted(rows, key=lambda r: r["nspdk"]):
        cells = "".join(("-" if r.get(s) is None else f"{r[s]:.4g}").rjust(13) for s in STATS)
        print("  " + r["_label"].ljust(w) + "  " + cells + f"{r['nspdk']:12.5f}{r['fcd']:9.3f}")
    nlib = len({r["_libkey"] for r in rows})
    print(f"  {'statistic':>14} {'rho(nspdk)':>12} {'rho(fcd)':>10}   n")
    best = (0.0, None)
    for s in STATS:
        pairs = [(r[s], r["nspdk"], r["fcd"]) for r in rows if r.get(s) is not None]
        if len(pairs) < 3:
            print(f"  {s:>14} {'-':>12} {'-':>10}   {len(pairs)}")
            continue
        rn = spearman([p[0] for p in pairs], [p[1] for p in pairs])
        rf = spearman([p[0] for p in pairs], [p[2] for p in pairs])
        print(f"  {s:>14} {('-' if rn is None else f'{rn:+.3f}'):>12} "
              f"{('-' if rf is None else f'{rf:+.3f}'):>10}   {len(pairs)}")
        if rn is not None and abs(rn) > abs(best[0]):
            best = (rn, s)
    if gate:
        print(f"\n  PRE-REGISTERED GATE: |rho| >= {rho_min} on nspdk AND >= {min_libs} distinct libraries.")
        print(f"  best |rho| = {abs(best[0]):.3f} on '{best[1]}'; distinct libraries = {nlib}")
        ok_rho, ok_n = abs(best[0]) >= rho_min, nlib >= min_libs
        verdict = "PASS" if (ok_rho and ok_n) else "FAIL"
        why = []
        if not ok_rho:
            why.append(f"no statistic reaches |rho| {rho_min}")
        if not ok_n:
            why.append(f"only {nlib} distinct libraries, need {min_libs} -- underpowered, "
                       "a rho here would be fitted on too few points to gate a policy search")
        print(f"  VERDICT: {verdict}" + ("" if verdict == "PASS" else "  (" + "; ".join(why) + ")"))
        print("  PASS would reopen E3/GRPO with this statistic as a zero-cost reward; "
              "FAIL leaves D23 standing and is the reportable result for ablation 3.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho_min", type=float, default=0.7)
    ap.add_argument("--min_libs", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    fx, on = collect(FIXED), collect(ONLINE)
    report("FIXED-LIBRARY regime (the gate set)", fx, gate=True,
           rho_min=a.rho_min, min_libs=a.min_libs)
    report("ONLINE regime (context only, NOT the gate -- schedule dominates)", on)
    report("ALL runs pooled (NOT the gate -- regime membership confounds every statistic)", fx + on)
    if a.out:
        json.dump({"fixed": fx, "online": on}, open(a.out, "w"), indent=1, default=str)
        print(f"\nwrote {a.out}")
