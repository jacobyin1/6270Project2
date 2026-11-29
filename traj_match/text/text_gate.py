"""Apply the gate pre-registered in docs/baseline_decisions.md §7c, mechanically. Written before any full run.

    python text_gate.py <ds>      reads runs/<ds>_{tok,hand,mined}_s{0,1,2}/metrics.json
"""
import json, math, os, sys

R = "/shared_data0/edonson/traj_match/text/runs"
LOW, ALL = (8, 16, 32), (4, 8, 16, 32, 64, 128, 256)


def load(ds, space):
    out = []
    for s in (0, 1, 2):
        p = f"{R}/{ds}_{space}_s{s}/metrics.json"
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


def ms(v):
    n = len(v); m = sum(v) / n; ss = sum((x - m) ** 2 for x in v)
    return m, ss, n


def compare(A, B, nfe, key="gen_ppl", log=True):
    """d = mean(A) - mean(B) on log metric; positive means B (the challenger) is better."""
    f = (lambda x: math.log(x)) if log else (lambda x: x)
    a = [f(r["by_nfe"][str(nfe)][key]) for r in A if str(nfe) in r["by_nfe"]]
    b = [f(r["by_nfe"][str(nfe)][key]) for r in B if str(nfe) in r["by_nfe"]]
    if len(a) < 2 or len(b) < 2:
        return None
    ma, ssa, na = ms(a); mb, ssb, nb = ms(b)
    s = math.sqrt((ssa + ssb) / (na + nb - 2))
    d = ma - mb
    v = "UNDEFINED" if s == 0 else ("WIN" if d >= 2 * s else "LOSS" if d <= -2 * s else "NULL")
    return {"d": d, "s": s, "ds": d / s if s else float("nan"), "v": v, "ppl_a": math.exp(ma), "ppl_b": math.exp(mb)}


def guards(runs, ref_entropy, name):
    ok = True
    for r in runs:
        for nfe in LOW:
            m = r["by_nfe"].get(str(nfe))
            if not m:
                continue
            share = m.get("usage", {}).get("template_share")
            if share is not None and share < 0.01:
                print(f"  VOID {name}: template share {share:.4f} < 1% at NFE {nfe}"); ok = False
            if m["entropy"] < ref_entropy - 0.15:
                print(f"  DEGENERATE {name}: entropy {m['entropy']:.3f} vs reference {ref_entropy:.3f} at NFE {nfe}"); ok = False
    return ok


def verdict_line(A, B, label):
    res = {n: compare(A, B, n) for n in ALL}
    print(f"\n{label}   (log gen-PPL, d = challenger advantage, rule WIN d >= 2s)")
    print(f"  {'NFE':>4} {'base PPL':>10} {'chal PPL':>10} {'d':>8} {'s':>7} {'d/s':>7}  verdict")
    for n in ALL:
        r = res[n]
        if r:
            print(f"  {n:>4} {r['ppl_a']:>10.1f} {r['ppl_b']:>10.1f} {r['d']:>+8.4f} {r['s']:>7.4f} {r['ds']:>+7.2f}  {r['v']}")
    wins = sum(1 for n in LOW if res[n] and res[n]["v"] == "WIN")
    loss = [n for n in ALL if res[n] and res[n]["v"] == "LOSS"]
    v = "EFFICIENCY WIN" if wins >= 2 and not loss else ("LOSS at NFE %s" % loss if loss else "NULL")
    print(f"  -> {v}   (WIN at {wins}/3 of NFE {LOW}; LOSS at {loss or 'none'})")
    return v


def main():
    ds = sys.argv[1]
    tok, hand, mined = load(ds, "tok"), load(ds, "hand"), load(ds, "mined")
    print(f"{ds}: seeds complete  tok {len(tok)}  hand {len(hand)}  mined {len(mined)}")
    if not tok:
        return
    ref_ent = tok[0]["reference_test"]["entropy"]
    print(f"reference test: gen-PPL {tok[0]['reference_test']['gen_ppl']:.1f}, entropy {ref_ent:.3f}, "
          f"mean_len {tok[0]['reference_test']['mean_len']:.1f}")
    for runs, name in ((mined, "mined"), (hand, "hand")):
        if runs:
            print(f"guards {name}:", "PASS" if guards(runs, ref_ent, name) else "FAIL (see above)")
    if mined:
        verdict_line(tok, mined, "PRIMARY  CompoInsert-mined vs TokenInsert")
    if hand:
        verdict_line(tok, hand, "secondary RuleInsert-hand vs TokenInsert")
    if hand and mined:
        verdict_line(hand, mined, "secondary CompoInsert-mined vs RuleInsert-hand")
    print("\nwall-clock ms/sentence (same A100) and adjacent-repeat rate, seed means:")
    print(f"  {'NFE':>4}  " + "  ".join(f"{n:>18}" for n in ("tok", "hand", "mined")))
    for n in ALL:
        cells = []
        for runs in (tok, hand, mined):
            v = [r["by_nfe"][str(n)] for r in runs if str(n) in r["by_nfe"]]
            if v:
                cells.append("%7.2f ms  %5.3f" % (sum(x.get("ms_per_sentence", float("nan")) for x in v) / len(v),
                                                 sum(x["adj_repeat"] for x in v) / len(v)))
            else:
                cells.append(" " * 18)
        print(f"  {n:>4}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
