"""E1 analysis: ablation 2 of proposal §5.3 (does the discovery rule matter?) plus the §6.4 interpretability
check on the libraries the three rules converge to.

Reads each run's `metrics.json`, `traj_stats.json`, `growth_log.json` and `final_library.json` and reports:

  - quality and trajectory length per rule, mean +/- sd over seeds, which is the ablation-2 table;
  - **library agreement between rules.** This is the question the quality table cannot answer: if frequency
    and random discovery converge to largely the same templates, then "the rule does not matter" means the
    search is insensitive, not that dependence is worthless. Jaccard overlap between the rules' final
    libraries separates those two readings, and is reported alongside seed-to-seed overlap *within* a rule as
    the natural scale against which cross-rule overlap should be read;
  - template size distributions, since a rule that only ever finds pairs cannot shorten trajectories much;
  - overlap with FragGrow's hand-designed ring systems (§6.4): does primitive co-occurrence rediscover
    chemistry nobody put in?
"""
import argparse, glob, json, os
from collections import Counter

RULES = ["freq", "freqdep", "random"]


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, 0
    m = sum(xs) / len(xs)
    sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0
    return m, sd, len(xs)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a or b) else None


def load(runs, rule, seed):
    d = os.path.join(runs, f"compogrow_{rule}_s{seed}")
    out = {"dir": d, "exists": os.path.isdir(d)}
    for name in ("metrics", "traj_stats", "growth_log", "final_library"):
        p = os.path.join(d, f"{name}.json")
        out[name] = json.load(open(p)) if os.path.exists(p) else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/shared_data0/edonson/traj_match/runs")
    ap.add_argument("--seeds", default="0 1 2")
    ap.add_argument("--out", default="/home/edonson/traj_match/docs/e1_ablation.json")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split()]
    R = {r: [load(a.runs, r, s) for s in seeds] for r in RULES}

    print("=== ablation 2: discovery rule ===")
    print(f"{'rule':9s} {'n':>2s} {'val %':>14s} {'FCD':>14s} {'actions/mol':>14s} {'|lib|':>7s}")
    table = {}
    for r in RULES:
        got = [x for x in R[r] if x["metrics"]]
        v = mean_sd([x["metrics"].get("validity") for x in got])
        f = mean_sd([x["metrics"].get("fcd") for x in got])
        t = mean_sd([x["traj_stats"].get("mean_actions") for x in R[r] if x["traj_stats"]])
        l = mean_sd([len(x["final_library"].get("templates", [])) for x in R[r] if x["final_library"]])
        fmt = lambda p, d=2: "-" if p[0] is None else f"{p[0]:.{d}f} ± {p[1]:.{d}f}"
        print(f"{r:9s} {len(got):2d} {fmt(v,1):>14s} {fmt(f):>14s} {fmt(t,1):>14s} {('-' if l[0] is None else f'{l[0]:.0f}'):>7s}")
        table[r] = {"n_seeds": len(got), "validity": v[:2], "fcd": f[:2], "actions": t[:2], "lib_size": l[:2]}

    print("\n=== library agreement (Jaccard on final template sets) ===")
    libs = {r: [x["final_library"]["templates"] for x in R[r] if x["final_library"]] for r in RULES}
    within = {}
    for r in RULES:
        ls = libs[r]
        ps = [jaccard(ls[i], ls[j]) for i in range(len(ls)) for j in range(i + 1, len(ls))]
        within[r] = mean_sd(ps)[0]
        print(f"  within {r:9s} ({len(ls)} seeds): {('-' if within[r] is None else f'{within[r]:.3f}')}")
    cross = {}
    for i, r1 in enumerate(RULES):
        for r2 in RULES[i + 1:]:
            ps = [jaccard(x, y) for x in libs[r1] for y in libs[r2]]
            cross[f"{r1}|{r2}"] = mean_sd(ps)[0]
            v = cross[f"{r1}|{r2}"]
            print(f"  {r1:9s} vs {r2:9s}: {('-' if v is None else f'{v:.3f}')}")
    print("  read cross-rule overlap against within-rule overlap: cross ~ within means the rule barely")
    print("  changes what is found, so a null result in the table above is search insensitivity, not")
    print("  evidence that the dependence term is worthless.")

    print("\n=== template sizes and FragGrow overlap (§6.4) ===")
    for r in RULES:
        for x in R[r]:
            if not x["final_library"]:
                continue
            ts = x["traj_stats"] or {}
            sizes = ts.get("template_sizes") or dict(
                Counter(len(json.loads(k)[0]) for k in x["final_library"]["templates"]))
            ov = ts.get("fraggrow_overlap") or {}
            print(f"  {os.path.basename(x['dir']):26s} sizes={sizes} "
                  f"fraggrow_overlap={ov.get('fraction')} ({ov.get('matching_fraggrow_ring_systems')}"
                  f"/{ov.get('templates')})")

    # dependence spread, which proves the Eq. 18 term was non-degenerate in the runs that used it
    print("\n=== dependence spread per round (freqdep only) ===")
    for x in R["freqdep"]:
        if not x["growth_log"]:
            continue
        deps = [g.get("dep") for g in x["growth_log"] if g.get("dep")]
        if not deps:
            print(f"  {os.path.basename(x['dir'])}: no dep recorded")
            continue
        print(f"  {os.path.basename(x['dir']):26s} rounds={len(deps)} "
              f"spread_min={min(d['max'] - d['min'] for d in deps):.4f} "
              f"spread_max={max(d['max'] - d['min'] for d in deps):.4f}")

    json.dump({"table": table, "within_rule_jaccard": within, "cross_rule_jaccard": cross},
              open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
