"""Apply the pre-registered seed-noise decision rule of scripts/e12_noise.sh (Section 6s, gate X1).

Variance decomposition. E2 scored 33 LLM-proposed libraries at one seed each, observing sd(FCD) = 1.582.
That observed spread is the sum of a library effect and seed noise:

    var(observed) = var(library) + var(seed)

This estimates var(seed) from repeat scorings of ONE library at seeds {0,1,2,3} -- seed 0 being E2's own
run -- and reports the fraction of E2's across-library variance attributable to the library:

    f = 1 - var(seed) / 1.582^2

Verdicts, fixed in the launcher's docstring before any of these runs existed:
    f >= 0.75  PASS       library signal >= 3x noise; the E2 ranking carries information
    f <= 0.25  FAIL       the ranking is mostly seed noise; D23 confirmed from a third direction
    otherwise  AMBIGUOUS  reported as such, not rounded to either verdict

n = 4 is a weak variance estimate and the rule is coarse on purpose. A 95% chi-square interval on sd is
printed alongside so the verdict is never read as more precise than it is.
"""
import json, os, glob, math, statistics as st

R = "/shared_data0/edonson/traj_match"
LIB_SD = 1.582          # sd(FCD) across E2's 33 scored libraries (Section 6s)
E2_SEED0 = dict(seed=0, fcd=10.360686255574002, validity=66.85, scaf=0.48514550880178836,
                src="e2/round1 id 0 (the same library, E2's own run)")

def load(path, seed, src):
    m = json.load(open(path))
    return dict(seed=seed, fcd=m["fcd"], validity=m["validity"], scaf=m["scaf"], src=src)

def main():
    rows = [E2_SEED0]
    for d in sorted(glob.glob(os.path.join(R, "runs/e12_noise/s*"))):
        f = os.path.join(d, "metrics.json")
        if os.path.exists(f):
            rows.append(load(f, int(os.path.basename(d)[1:]), os.path.relpath(d, R)))
    print("Repeat scorings of e2/round1/lib0 (21 admitted templates, 13 supported), T = 1, 781 steps")
    print("%-5s %9s %9s %9s  %s" % ("seed", "FCD", "valid%", "scaf", "source"))
    for r in rows:
        print("%-5d %9.4f %9.2f %9.4f  %s" % (r["seed"], r["fcd"], r["validity"], r["scaf"], r["src"]))
    n = len(rows)
    if n < 3:
        print("\nonly %d scorings present -- need at least 3 before the rule is applied" % n)
        return
    fcd = [r["fcd"] for r in rows]
    s = st.stdev(fcd)                     # sample sd, n-1
    f = 1.0 - (s * s) / (LIB_SD ** 2)
    verdict = "PASS" if f >= 0.75 else ("FAIL" if f <= 0.25 else "AMBIGUOUS")
    print("\nn = %d   mean FCD %.4f   seed sd %.4f   range %.4f" % (n, st.mean(fcd), s, max(fcd) - min(fcd)))
    print("across-library sd (E2, n=33)   %.4f" % LIB_SD)
    print("signal-to-noise  sd_lib/sd_seed = %.2f" % (LIB_SD / s if s else float("inf")))
    print("f = 1 - var_seed/var_obs       = %+.3f" % f)
    # chi-square 95% interval on sd for df = n-1, table values for df 2..5
    CHI = {2: (0.0506, 7.378), 3: (0.216, 9.348), 4: (0.484, 11.143), 5: (0.831, 12.833)}
    df = n - 1
    if df in CHI:
        lo, hi = CHI[df]
        sl, sh = s * math.sqrt(df / hi), s * math.sqrt(df / lo)
        fl, fh = 1.0 - (sh * sh) / LIB_SD ** 2, 1.0 - (sl * sl) / LIB_SD ** 2
        print("95%% CI on seed sd          [%.4f, %.4f]  =>  f in [%+.3f, %+.3f]" % (sl, sh, fl, fh))
        if (fl >= 0.75) != (fh >= 0.75) or (fl <= 0.25) != (fh <= 0.25):
            print("    NOTE: the interval straddles a verdict boundary -- the point verdict is not robust at n = %d" % n)
    print("\nVERDICT: %s" % verdict)

if __name__ == "__main__":
    main()
