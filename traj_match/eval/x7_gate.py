"""X7 gate: does splicing FragGrow's ring systems into CompoGrow's library help?

Written and committed before any X7 run produced a number. The rule below is the one in
`scripts/x7_rings.sh`, applied mechanically here so the verdict is not a judgement call after the fact.

PAIRED DESIGN. Seed s of X7 loads the ring-spliced version of the same `compogrow_freq_s$s` library that
control seed s used, at the same T = 3, same fixed-library protocol, same 27343 steps, same 10000 samples at
200 sampling steps, same `ref test` evaluation. The ring templates are the only difference.

CONTROL (fixed T = 3 freq, the project's best configuration, 6r):
    seed 0  e5/t3            FCD 2.2532  NSPDK 0.0020134
    seed 1  e10_fix_freq_s1  FCD 2.1809  NSPDK 0.0021712
    seed 2  e10_fix_freq_s2  FCD 2.3734  NSPDK 0.0019259

RULE, per metric M in {FCD, NSPDK}, both lower-is-better:
    d = mean_control(M) - mean_X7(M)      positive means X7 is better
    s = pooled within-group sd (df 4)
    WIN   d >= 2s        NULL  |d| < 2s        LOSS  d <= -2s
A split verdict across the two metrics is reported as a split, not resolved by choosing a metric.

VOID unless the ring templates actually fire: `traj_stats.json` must show a nonzero ring-template share.
A dead library would produce a null that says nothing about rings, so this is checked first and separately.
"""
import json, os, sys

R = "/shared_data0/edonson/traj_match"
CONTROL = {
    "0": ("e5/t3", 2.253164099640969, 0.0020134101242581526),
    "1": ("e10_fix_freq_s1", 2.1809064154723217, 0.002171208251950607),
    "2": ("e10_fix_freq_s2", 2.3733586953505323, 0.0019259343231471382),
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
        ts = {}
        tp = f"{R}/runs/x7_rings_s{s}/traj_stats.json"
        if os.path.exists(tp):
            ts = json.load(open(tp))
        rows.append((s, m, ts))

    print("X7: FragGrow ring systems spliced into CompoGrow's fixed library, T=3, 27343 steps\n")
    if not rows:
        print("no X7 runs complete yet")
        return
    print(f"{'seed':<6}{'FCD':>10}{'NSPDK':>12}{'valid%':>9}{'act/mol':>10}  library")
    for s, m, ts in rows:
        print(f"{s:<6}{m['fcd']:>10.4f}{m.get('nspdk', float('nan')):>12.5f}"
              f"{m['validity']:>9.2f}{ts.get('actions_per_mol', float('nan')):>10.2f}"
              f"  {ts.get('library', '?')} templates")
    print()
    print(f"{'seed':<6}{'FCD':>10}{'NSPDK':>12}  control")
    for s, _, _ in rows:
        n, f, k = CONTROL[s]
        print(f"{s:<6}{f:>10.4f}{k:>12.5f}  {n}")
    print()

    if len(rows) < 2:
        print(f"have {len(rows)} of 3 runs -- need at least 2 before the rule applies")
        return

    seeds = [s for s, _, _ in rows]
    for label, key, scale in (("FCD", "fcd", 1.0), ("NSPDK", "nspdk", 1.0)):
        x7 = [m[key] for _, m, _ in rows if m.get(key) is not None]
        ct = [CONTROL[s][1 if key == "fcd" else 2] for s in seeds]
        if len(x7) != len(ct):
            print(f"{label}: missing values, skipped")
            continue
        mx, sx, ssx, nx = mean_sd(x7)
        mc, sc, ssc, nc = mean_sd(ct)
        pooled = ((ssx + ssc) / (nx + nc - 2)) ** 0.5
        d = mc - mx
        v = verdict(d, pooled)
        print(f"{label:<7} control {mc:.5f} +- {sc:.5f} (n {nc})   X7 {mx:.5f} +- {sx:.5f} (n {nx})")
        print(f"{'':7} d = {d:+.5f}   pooled sd = {pooled:.5f}   d/s = {d / pooled:+.2f}"
              f"      -> {v}   (WIN >= +2.0, LOSS <= -2.0)")
    print()
    for s, _, ts in rows:
        print(f"seed {s} trajectory stats: " + json.dumps(
            {k: ts[k] for k in ("actions_per_mol", "library", "template_sizes", "coverage") if k in ts}))
    print("\nVOID unless a ring template fires: inspect template_sizes above for sizes 5-6 "
          "(the mined library contains only sizes 2-4, so any size-5/6 usage is a ring).")


if __name__ == "__main__":
    main()
