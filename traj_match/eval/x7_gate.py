"""X7 gate: does splicing FragGrow's ring systems into CompoGrow's library help?

Written and committed before any X7 run produced a number. The rule below is the one in
`scripts/x7_rings.sh`, applied mechanically here so the verdict is not a judgement call after the fact.

PAIRED DESIGN. Seed s of X7 loads the ring-spliced version of the same `compogrow_freq_s$s` library that
control seed s used, at the same T = 3, same fixed-library protocol, same 27343 steps, same 10000 samples at
200 sampling steps, same `ref test` evaluation. The ring templates are the only difference.

PARENT A -- CompoGrow (fixed T = 3 freq, the project's best configuration, 6r):
    seed 0  e5/t3            FCD 2.2532  NSPDK 0.0020134
    seed 1  e10_fix_freq_s1  FCD 2.1809  NSPDK 0.0021712
    seed 2  e10_fix_freq_s2  FCD 2.3734  NSPDK 0.0019259

PARENT B -- FragGrow (the vocabulary the ring templates were taken from):
    seed 0  fraggrow_s0      FCD 2.4328  NSPDK 0.0022045
    seed 1  fraggrow_s1      FCD 2.5906  NSPDK 0.0025046
    seed 2  fraggrow_s2      FCD 2.5036  NSPDK 0.0026469
Added to this file after the runs launched but before any X7b number was read; the rule itself is unchanged
and already said "reported against both parents". Both parents were evaluated under the identical protocol
(10000 samples, 200 sampling steps, 24887 test references, NSPDK 2000/2000); FragGrow's metrics.json predates
the `ref` field, and its n_test_ref 24887 is what identifies it as the same `ref test` evaluation.

RULE, per metric M in {FCD, NSPDK}, both lower-is-better:
    d = mean_control(M) - mean_X7(M)      positive means X7 is better
    s = pooled within-group sd (df 4)
    WIN   d >= 2s        NULL  |d| < 2s        LOSS  d <= -2s
A split verdict across the two metrics is reported as a split, not resolved by choosing a metric.

VOID unless the ring templates actually fire. `traj_stats.json` records the library's composition, not its
usage, so it cannot answer this on its own; the check is `mean_actions`, which drops only if whole ring systems
are being consumed in one action (original decomposer 17.2, ring-contracted 12.8 on the same library), together
with the direct usage measurement in `results/x7/ring_validate.json` (79 of 111 ring templates used, 10.4% of
all actions) made on this exact decomposer and library. A dead library would produce a null that says nothing
about rings, so this is checked first and separately.
"""
import json, os, sys

R = "/shared_data0/edonson/traj_match"
PARENTS = {
    "CompoGrow T=3": {
        "0": ("e5/t3", 2.253164099640969, 0.0020134101242581526),
        "1": ("e10_fix_freq_s1", 2.1809064154723217, 0.002171208251950607),
        "2": ("e10_fix_freq_s2", 2.3733586953505323, 0.0019259343231471382),
    },
    "FragGrow": {
        "0": ("fraggrow_s0", 2.4327833554595344, 0.002204455962562246),
        "1": ("fraggrow_s1", 2.5906428532876475, 0.00250455364575497),
        "2": ("fraggrow_s2", 2.5036266480360183, 0.0026468885942637632),
    },
}


def mean_sd(v):
    n = len(v)
    m = sum(v) / n
    ss = sum((x - m) ** 2 for x in v)
    return m, (ss / (n - 1)) ** 0.5 if n > 1 else 0.0, ss, n


def verdict(d, s):
    if s <= 0:
        return "UNDEFINED (zero pooled spread)"
    if d >= 2 * s:
        return "WIN"
    if d <= -2 * s:
        return "LOSS"
    return "NULL"


def main():
    rows = []
    for s in ("0", "1", "2"):
        p = f"{R}/runs/x7_rings_s{s}/metrics.json"
        if not os.path.exists(p):
            continue
        m = json.load(open(p))
        tp = f"{R}/runs/x7_rings_s{s}/traj_stats.json"
        ts = json.load(open(tp)) if os.path.exists(tp) else {}
        rows.append((s, m, ts))

    print("X7b: FragGrow's ring systems spliced into CompoGrow's library AND decomposed by contraction")
    print("     T=3, 27343 steps, max_size 6, MAX_CAND 4096, fixed library, ref test\n")
    if not rows:
        print("no X7b runs complete yet")
        return

    print(f"{'seed':<6}{'FCD':>10}{'NSPDK':>12}{'valid%':>9}{'act/mol':>10}  library")
    for s, m, ts in rows:
        print(f"{s:<6}{m['fcd']:>10.4f}{m.get('nspdk', float('nan')):>12.5f}"
              f"{m['validity']:>9.2f}{ts.get('mean_actions', float('nan')):>10.2f}"
              f"  {ts.get('library', '?')} templates")
    print()

    # VOID check first and separately: the library must actually be firing.
    acts = [ts.get("mean_actions") for _, _, ts in rows if ts.get("mean_actions") is not None]
    if not acts:
        print("VOID: no traj_stats, cannot show the library fires")
        return
    ma = sum(acts) / len(acts)
    print(f"VOID check: mean_actions {ma:.2f} across {len(acts)} seeds."
          f" Original decomposer on this library measured 17.22, ring-contracted 12.80.")
    if ma > 15.0:
        print("  -> VOID: act/mol has not dropped, so whole ring systems are not being consumed.")
        return
    print("  -> not void: the drop is only producible by whole-ring-system actions; the direct"
          " measurement in results/x7/ring_validate.json put ring usage at 10.4% of actions,"
          " 79 of 111 templates.\n")

    seeds = [s for s, _, _ in rows]
    if len(rows) < 2:
        print(f"have {len(rows)} of 3 runs -- need at least 2 before the rule applies")
        return

    splits = {}
    for pname, table in PARENTS.items():
        print(f"--- against {pname} " + "-" * (56 - len(pname)))
        for label, key in (("FCD", "fcd"), ("NSPDK", "nspdk")):
            x7 = [m[key] for _, m, _ in rows if m.get(key) is not None]
            pa = [table[s][1 if key == "fcd" else 2] for s in seeds]
            if len(x7) != len(pa):
                print(f"{label}: missing values, skipped")
                continue
            mx, sx, ssx, nx = mean_sd(x7)
            mc, sc, ssc, nc = mean_sd(pa)
            pooled = ((ssx + ssc) / (nx + nc - 2)) ** 0.5
            d = mc - mx
            v = verdict(d, pooled)
            splits[(pname, label)] = v
            print(f"{label:<7} parent {mc:.5f} +- {sc:.5f} (n {nc})   X7b {mx:.5f} +- {sx:.5f} (n {nx})")
            print(f"{'':7} d = {d:+.5f}   pooled sd = {pooled:.5f}   d/s = {d / pooled:+.2f}"
                  f"      -> {v}   (WIN >= +2.0, LOSS <= -2.0)")
        print()

    print("VERDICT per the pre-registered rule:")
    for (pname, label), v in splits.items():
        print(f"  {pname:<14} {label:<6} {v}")
    uniq = set(splits.values())
    print("  overall: " + (uniq.pop() if len(uniq) == 1 else
                           "SPLIT -- " + ", ".join(f"{p}/{l}={v}" for (p, l), v in splits.items())))
    print()
    for s, _, ts in rows:
        print(f"seed {s} traj: " + json.dumps(
            {k: ts[k] for k in ("mean_actions", "library", "template_sizes", "coverage") if k in ts}))


if __name__ == "__main__":
    main()
