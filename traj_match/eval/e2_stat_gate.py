"""Section 6s: re-run the GRPO cheap-reward gate inside the LLM-proposed library space, and compare that
space against the miner-discovered one. Zero GPU; reads only files already on disk.

Three analyses, all reported by main():

  1. SUMMARY   the 33 scored E2 libraries, their proxy quality, and the spread across them.
  2. GATE      Spearman rho of each library statistic against quality, with the same pre-registered bar
               (|rho| >= 0.7) the CompoGrow gate used in Section 6p. Correlations are taken against FCD
               ALONE, not against E2's reward: `Q = -(FCD + 10*(1 - validity/100))` (tm/e2_reward.py:21)
               has validity inside it, so correlating validity against Q is partly definitional and
               inflates rho from +0.594 to +0.779. Only the FCD column is quotable.
  3. OVERLAP   exact template-set comparison between the LLM-proposed libraries and the miner-discovered
               ones, on the canonical key json.dumps([[atom_types],[edges]]). This is what showed the LLM
               proposes a 55%-overlapping, 3.7x smaller SUBSET of the miner's space rather than a
               different space, which is why Section 6s Claim A's interpretation was revised.

Spearman is hand-rolled so this runs under the login node's system python3 with no scipy.
"""
import json, glob, os, statistics as st

R = "/shared_data0/edonson/traj_match"
BAR = 0.7

def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
        a = (i + j) / 2.0 + 1
        for k in range(i, j + 1): r[o[k]] = a
        i = j + 1
    return r

def spearman(x, y):
    rx, ry = rank(x), rank(y); mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0

def load_rows():
    rows = []
    for rnd in (0, 1, 2):
        p = os.path.join(R, "e2", "round%d" % rnd, "scores.json")
        if not os.path.exists(p): continue
        for e in json.load(open(p)):
            if e.get("quality") is None: continue       # R_FAIL: never scored
            sup = e.get("support") or {}
            vals = list(sup.values()); sizes = e.get("sizes") or {}
            tot = sum(sizes.values()) or 1
            rows.append(dict(
                rnd=rnd, id=e["id"], q=e["quality"], fcd=e["metrics"]["fcd"],
                validity=e["metrics"]["validity"], scaf=e["metrics"]["scaf"],
                n_admitted=e["n_admitted"], n_supported=e["n_supported"],
                mean_support=(sum(vals) / len(vals) if vals else 0.0),
                max_support=(max(vals) if vals else 0.0),
                frac_supported=(len([v for v in vals if v > 0]) / len(vals) if vals else 0.0),
                mean_tmpl_size=sum(int(k) * v for k, v in sizes.items()) / tot,
                n_templates=tot, actions_per_mol=e["mean_actions"]))
    return rows

def templates(path):
    L = json.load(open(path))
    if isinstance(L, dict):
        t = L.get("templates") or L.get("library") or []
        return set(t.keys()) if isinstance(t, dict) else set(t)
    return set(L)

def key_shape(k):
    """A canonical template key is json.dumps([[atom_types],[edges]]); cycles = len(edges) - len(atoms)."""
    a, e = json.loads(k)
    return len(a), len(e) - len(a)

def main():
    rows = load_rows()
    print("=" * 78)
    print("1. THE 33 SCORED LLM-PROPOSED LIBRARIES")
    print("=" * 78)
    for k in ("q", "fcd", "validity", "actions_per_mol"):
        v = [r[k] for r in rows]
        print("  %-16s n %2d  mean %9.4f  sd %7.4f  min %9.4f  max %9.4f"
              % (k, len(v), st.mean(v), st.pstdev(v), min(v), max(v)))
    fcd = [r["fcd"] for r in rows]
    print("  FCD spread: %.3f / %.3f = %.2fx" % (max(fcd), min(fcd), max(fcd) / min(fcd)))
    print("\n  per round (quality higher = better):")
    for rnd in (0, 1, 2):
        s = [r for r in rows if r["rnd"] == rnd]
        if not s: continue
        print("    round %d  n %2d  FCD mean %7.4f sd %6.4f  best %7.4f" % (
            rnd, len(s), st.mean([x["fcd"] for x in s]), st.pstdev([x["fcd"] for x in s]),
            min(x["fcd"] for x in s)))
    print("  NOTE (Section 6t): per-run seed sd is 2.92 FCD, larger than the across-library sd above, so")
    print("  none of these spreads or round differences is resolvable. Reported for the record only.")

    print("\n" + "=" * 78)
    print("2. THE CHEAP-REWARD GATE, RE-RUN IN THE LLM SPACE (bar |rho| >= %.1f)" % BAR)
    print("=" * 78)
    negfcd = [-r["fcd"] for r in rows]          # orient so higher = better, like quality
    STATIC = ["n_admitted", "n_supported", "mean_support", "max_support", "frac_supported",
              "mean_tmpl_size", "n_templates"]
    print("  %-18s %-24s %8s" % ("statistic", "kind", "rho"))
    for k in STATIC:
        r = spearman([x[k] for x in rows], negfcd)
        print("  %-18s %-24s %+8.3f %s" % (k, "static (library text)", r, "<-- PASSES" if abs(r) >= BAR else ""))
    for k, kind in (("actions_per_mol", "cheap (no training)"), ("validity", "needs the run"),
                    ("scaf", "needs the run")):
        r = spearman([x[k] for x in rows], negfcd)
        print("  %-18s %-24s %+8.3f %s" % (k, kind, r, "<-- PASSES" if abs(r) >= BAR else ""))
    best = max(STATIC, key=lambda k: abs(spearman([x[k] for x in rows], negfcd)))
    print("\n  best STATIC statistic: %s at rho %+.3f  (CompoGrow's best was n_templates at 0.408)"
          % (best, spearman([x[best] for x in rows], negfcd)))
    print("  circularity check: validity vs quality %+.3f, but vs FCD alone %+.3f -- quote the latter"
          % (spearman([x["validity"] for x in rows], [x["q"] for x in rows]),
             spearman([x["validity"] for x in rows], negfcd)))
    print("\n  sign stability across rounds (the test the CompoGrow gate failed):")
    for k in STATIC + ["actions_per_mol"]:
        rs = []
        for rnd in (0, 1, 2):
            s = [x for x in rows if x["rnd"] == rnd]
            if len(s) >= 5: rs.append(spearman([x[k] for x in s], [-x["fcd"] for x in s]))
        flips = not (all(r > 0 for r in rs) or all(r < 0 for r in rs))
        print("    %-18s %s   %s" % (k, " ".join("%+.3f" % r for r in rs), "FLIPS" if flips else "same"))

    print("\n" + "=" * 78)
    print("3. IS THE LLM SPACE ACTUALLY A DIFFERENT SPACE?")
    print("=" * 78)
    mined = {}
    for rule in ("freq", "freqdep", "random"):
        for s in (0, 1, 2):
            p = os.path.join(R, "runs", "compogrow_%s_s%d" % (rule, s), "final_library.json")
            if os.path.exists(p): mined["%s_s%d" % (rule, s)] = templates(p)
    if not mined:
        print("  no miner libraries found -- skipping"); return
    allmined = set().union(*mined.values())
    perlib, allllm = [], set()
    for rnd in (0, 1, 2):
        for p in sorted(glob.glob(os.path.join(R, "e2", "round%d" % rnd, "lib*.json"))):
            T = templates(p); allllm |= T
            if T: perlib.append(len(T & allmined) / len(T))
    print("  miner-discovered : %3d distinct templates over %d libraries (mean |lib| %.0f)"
          % (len(allmined), len(mined), st.mean([len(v) for v in mined.values()])))
    print("  LLM-proposed     : %3d distinct templates over %d libraries" % (len(allllm), len(perlib)))
    inter = allllm & allmined
    print("  LLM templates the miner also finds : %d/%d = %.1f%%"
          % (len(inter), len(allllm), 100 * len(inter) / max(len(allllm), 1)))
    print("  miner templates the LLM proposes   : %d/%d = %.1f%%"
          % (len(inter), len(allmined), 100 * len(inter) / max(len(allmined), 1)))
    print("  per-library share of an LLM library inside the mined space: mean %.1f%% median %.1f%%"
          % (100 * st.mean(perlib), 100 * st.median(perlib)))
    def profile(S):
        sz, rings = {}, 0
        for k in S:
            try: n, c = key_shape(k)
            except Exception: continue
            sz[n] = sz.get(n, 0) + 1
            if c > 0: rings += 1
        t = sum(sz.values()) or 1
        return {k: round(v / t, 3) for k, v in sorted(sz.items())}, rings
    pm, rm = profile(allmined); pl, rl = profile(allllm)
    print("  size profile  miner %s   LLM %s" % (pm, pl))
    print("  ring-bearing  miner %d/%d (%.1f%%)   LLM %d/%d (%.1f%%)"
          % (rm, len(allmined), 100 * rm / max(len(allmined), 1),
             rl, len(allllm), 100 * rl / max(len(allllm), 1)))
    print("\n  => the LLM proposes a SUBSET of the miner's space, not a different one. The admissibility")
    print("     filter (chiefly max_size = 4) is what holds them together; see Section 6s for the")
    print("     rejection breakdown and X5, the experiment that would relax it.")

if __name__ == "__main__":
    main()
