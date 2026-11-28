"""Apply the pre-registered decision rule of scripts/e13_noise3k.sh (gate X6, Section 6u).

E12 showed the 781-step proxy cannot rank libraries. This asks whether 3000 steps can, and unlike E12 it
measures BOTH halves of "can":

    noise        s = pooled within-library sd of FCD over three seeds
    signal       d = |mean_A - mean_B|, the separation between a 13-template library and a 1-template one

Low noise alone is not enough -- an instrument can be perfectly reproducible and still score every library
the same. So the rule is stated on the ratio, fixed in the launcher's docstring before any run existed:

    d >= 2*s   PASS        resolves a 13x vocabulary difference; proxy-scored search is defensible here
    d <= 1*s   FAIL        still blind; Idea 1's negative is budget-independent
    otherwise  AMBIGUOUS   reported as such, not rounded

Context reported alongside but NOT part of the rule: pooled s against E12's 2.92 at 781 steps, and whether
mean FCD improved over the 781-step runs at all (3.84x the training should help; if it does not, something
other than budget is wrong).
"""
import json, os, glob, math, statistics as st

R = "/shared_data0/edonson/traj_match"
E12_SD = 2.9204          # seed sd at 781 steps, Section 6t
E12_MEAN_A = 11.6486     # mean FCD of library A at 781 steps over seeds 0-3
LIBS = {"A": "e2/round1/lib0 (13 templates)", "B": "e2/round2/lib1 (1 template)"}

def main():
    got = {}
    for L in ("A", "B"):
        vals = []
        for d in sorted(glob.glob(os.path.join(R, "runs/e13_noise3k/%s_s*" % L))):
            f = os.path.join(d, "metrics.json")
            if os.path.exists(f):
                m = json.load(open(f))
                vals.append((int(d.rsplit("_s", 1)[1]), m["fcd"], m["validity"]))
        got[L] = sorted(vals)

    print("3000-step proxy, --ema 0.999 (5.0% initialisation retained, matching the full runs' 6.5%)\n")
    print("%-4s %-34s %6s %10s %10s" % ("lib", "which", "seed", "FCD", "valid%"))
    for L in ("A", "B"):
        for s, f, v in got[L]:
            print("%-4s %-34s %6d %10.4f %10.2f" % (L, LIBS[L], s, f, v))
    nA, nB = len(got["A"]), len(got["B"])
    if nA < 2 or nB < 2:
        print("\nhave A:%d B:%d of 3 each -- need at least 2 per library before the rule applies" % (nA, nB))
        return

    a = [f for _, f, _ in got["A"]]; b = [f for _, f, _ in got["B"]]
    mA, mB = st.mean(a), st.mean(b)
    sA, sB = st.stdev(a), st.stdev(b)
    # pooled within-library sd
    s = math.sqrt(((nA - 1) * sA ** 2 + (nB - 1) * sB ** 2) / (nA + nB - 2))
    d = abs(mA - mB)
    ratio = d / s if s else float("inf")
    verdict = "PASS" if ratio >= 2.0 else ("FAIL" if ratio <= 1.0 else "AMBIGUOUS")

    print("\n  library A (13 tmpl)  n %d  mean %8.4f  sd %7.4f" % (nA, mA, sA))
    print("  library B ( 1 tmpl)  n %d  mean %8.4f  sd %7.4f" % (nB, mB, sB))
    print("  pooled within-library sd  s = %.4f" % s)
    print("  between-library sep       d = %.4f" % d)
    print("  d / s                       = %.2f      (PASS >= 2.0, FAIL <= 1.0)" % ratio)
    print("\n  context, not part of the rule:")
    print("    s at 3000 steps %.4f  vs  %.4f at 781 steps  ->  %s" % (
        s, E12_SD, "%.2fx quieter" % (E12_SD / s) if s and s < E12_SD else "no quieter"))
    print("    library A mean FCD %.4f at 3000 steps vs %.4f at 781  ->  %s" % (
        mA, E12_MEAN_A, "improved" if mA < E12_MEAN_A else "DID NOT IMPROVE (investigate before reading d/s)"))
    print("\n  VERDICT: %s" % verdict)
    if verdict == "PASS":
        print("  => a proxy-scored action-space search is defensible at 3000 steps. X5 (relaxing max_size,")
        print("     the experiment the LLM-primitive hypothesis actually needs) can be scored at this budget.")
    elif verdict == "FAIL":
        print("  => no affordable proxy budget resolves libraries. Idea 1's negative is budget-independent.")

if __name__ == "__main__":
    main()
