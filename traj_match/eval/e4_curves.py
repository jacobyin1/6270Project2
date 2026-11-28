#!/usr/bin/env python3
"""E4 collector: quality-compute curves plus two-stage cost accounting (proposal section 6.3, ablation 5).

Two separate deliverables, kept separate on purpose.

(1) QUALITY vs SAMPLING COMPUTE. One row per (arm, NFE) from metrics_2000_s<N>.json, with measured
    wall-clock from latency_2000_s<N>.json. NFE is --sample_steps. All curve points are at n=2000 samples,
    so curve FCDs are NOT comparable with the n=10000 figures in the main table; only within-curve and
    across-arm-at-equal-NFE comparisons are valid, and the header says so.

(2) DISCOVERY-COST ACCOUNTING. This is where CompoGrow has to pay honestly. Its headline numbers come from
    the two-stage protocol (section 6j): run online discovery to obtain a library, THEN retrain from scratch
    with that library held fixed. Stage one is a full-length training run whose only output is the library,
    so the method's true cost is two training runs, not one. FragGrow's library build is a CPU pass over the
    training graphs (fraggrow.build_library, cached in data/zinc) and costs no GPU time at all.
    Training seconds come from the paired timestamps sub.sh writes to logs/<tag>.start and logs/<tag>.end.

    Break-even volume answers: if the better method also samples faster per molecule, how many molecules
    must be generated before the sampling saving repays the extra training? If the better method samples
    SLOWER -- which is the live possibility here, since CompoGrow runs 17.15 actions/molecule against
    FragGrow's 9.9 -- there is no break-even at any volume and the script says so rather than reporting a
    negative number as though it were a threshold.
"""
import json, os, glob, argparse, collections

R = "/shared_data0/edonson/traj_match"
LOGS = os.path.join(R, "logs")

ARMS = [
    ("CompoGrow freq fixed T=3", "e5/t3",            "e5-t3"),
    ("CompoGrow random fixed T=3", "e9_fix_random_s0", "e9-fix-random-s0"),
    ("CompoGrow freq online T=3", "e8_t3_freq_s0",  "e8-t3-freq-s0"),
    ("FragGrow",                 "fraggrow_s0",      "fraggrow_s0"),
    ("AtomGrow",                 "atomgrow_s0",      "atomgrow_s0"),
    ("BondEdit",                 "bondedit_s0",      "bondedit_s0"),
]
# Stage-one (discovery) run each two-stage arm depends on, and its cost owner.
STAGE1 = {
    "e5/t3":            ("compogrow_freq_s0",   "e1-freq-s0"),
    "e9_fix_random_s0": ("compogrow_random_s0", "e1-random-s0"),
}


def train_seconds(tag):
    """sub.sh appends a unix timestamp to <tag>.start on each (re)start and to <tag>.end on each clean
    finish. Preemption restarts a run, so there can be several starts; the last start/end pair that is
    ordered correctly is the one that produced the checkpoint. Sum of all attempts is also reported, since
    preempted GPU time was really spent."""
    sp, ep = os.path.join(LOGS, f"{tag}.start"), os.path.join(LOGS, f"{tag}.end")
    if not (os.path.isfile(sp) and os.path.isfile(ep)):
        return None, None
    st = [int(x) for x in open(sp).read().split() if x.strip().isdigit()]
    en = [int(x) for x in open(ep).read().split() if x.strip().isdigit()]
    if not st or not en:
        return None, None
    final = None
    for e in reversed(en):
        cand = [s for s in st if s < e]
        if cand:
            final = e - max(cand)
            break
    total = 0
    for e in en:
        cand = [s for s in st if s < e]
        if cand:
            total += e - max(cand)
    return final, total


def curve(dirname, n):
    out = {}
    for mp in sorted(glob.glob(os.path.join(R, "runs", dirname, f"metrics_{n}_s*.json"))):
        nfe = int(os.path.basename(mp).rsplit("_s", 1)[1].split(".")[0])
        m = json.load(open(mp))
        lp = os.path.join(R, "runs", dirname, f"latency_{n}_s{nfe}.json")
        lat = json.load(open(lp))["seconds"] if os.path.isfile(lp) else None
        out[nfe] = {"fcd": m["fcd"], "nspdk": m["nspdk"], "validity": m["validity"],
                    "uniqueness": m.get("uniqueness"), "seconds": lat,
                    "ms_per_mol": (lat / n * 1000) if lat else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--target_fcd", type=float, default=None,
                    help="quality target for NFE-to-target; default = worst arm's best FCD, so every arm "
                         "can actually reach it and the comparison is not vacuous")
    ap.add_argument("--out", default=os.path.join("/home/edonson/traj_match/docs", "e4_curves.json"))
    a = ap.parse_args()

    data = {label: curve(d, a.n) for label, d, _ in ARMS}
    present = {k: v for k, v in data.items() if v}
    if not present:
        print(f"no metrics_{a.n}_s*.json found yet; E4 has not produced any curve points")
        return

    print(f"=== E4 quality-compute curves, n={a.n} samples per point ===")
    print("NOTE: n=2000, so these FCDs are not interchangeable with the n=10000 main-table values.")
    nfes = sorted({n for v in present.values() for n in v})
    for metric in ("fcd", "nspdk"):
        print(f"\n-- {metric.upper()} vs NFE --")
        print("  " + "arm".ljust(28) + "".join(str(n).rjust(11) for n in nfes))
        for label in present:
            row = "".join((f"{present[label][n][metric]:.4g}" if n in present[label] else "-").rjust(11)
                          for n in nfes)
            print("  " + label.ljust(28) + row)
    print("\n-- sampling wall-clock, ms per molecule --")
    print("  " + "arm".ljust(28) + "".join(str(n).rjust(11) for n in nfes))
    for label in present:
        row = "".join((f"{present[label][n]['ms_per_mol']:.1f}"
                       if n in present[label] and present[label][n]['ms_per_mol'] else "-").rjust(11)
                      for n in nfes)
        print("  " + label.ljust(28) + row)

    # NFE to reach a shared quality target.
    best = {k: min(p["fcd"] for p in v.values()) for k, v in present.items()}
    target = a.target_fcd if a.target_fcd is not None else max(best.values())
    print(f"\n-- NFE to reach FCD <= {target:.3f} (the worst arm's best, so every arm can reach it) --")
    reach = {}
    for label, v in present.items():
        hit = [n for n in sorted(v) if v[n]["fcd"] <= target]
        reach[label] = hit[0] if hit else None
        print(f"  {label.ljust(28)} {'never' if not hit else hit[0]}")

    # Two-stage cost accounting.
    print("\n=== two-stage cost accounting (D30) ===")
    print("  Stage 1 = online discovery run, GPU, output is the library only.")
    print("  Stage 2 = retraining with that library held fixed. FragGrow's library build is CPU-only.")
    cost = {}
    for label, d, tag in ARMS:
        if not data.get(label):
            continue
        s2, s2t = train_seconds(tag)
        s1 = s1t = 0
        s1name = "-"
        if d in STAGE1:
            s1name, s1tag = STAGE1[d]
            s1, s1t = train_seconds(s1tag)
            s1, s1t = (s1 or 0), (s1t or 0)
        tot = (s2 or 0) + s1
        cost[label] = tot
        print(f"  {label.ljust(28)} stage1={s1/3600:6.2f} h ({s1name})  stage2="
              f"{(s2 or 0)/3600:6.2f} h  TOTAL={tot/3600:6.2f} GPU-h"
              + ("" if not s1t and not s2t else
                 f"   [incl. preempted attempts: {((s1t or 0)+(s2t or 0))/3600:.2f} h]"))

    # Break-even against FragGrow.
    base = "FragGrow"
    if base in cost and base in present:
        print(f"\n-- break-even generation volume against {base} --")
        for label in present:
            if label == base:
                continue
            nf = reach.get(label) or reach.get(base)
            nb = reach.get(base)
            if not nf or not nb:
                print(f"  {label.ljust(28)} cannot compute: one arm never reaches the target")
                continue
            pa = present[label].get(nf, {}).get("ms_per_mol")
            pb = present[base].get(nb, {}).get("ms_per_mol")
            if not pa or not pb:
                print(f"  {label.ljust(28)} cannot compute: missing latency")
                continue
            dtrain = cost[label] - cost[base]
            saving = (pb - pa) / 1000.0
            if saving <= 0:
                print(f"  {label.ljust(28)} NO BREAK-EVEN AT ANY VOLUME: it samples "
                      f"{-saving*1000:.1f} ms/molecule SLOWER at its NFE-to-target "
                      f"({pa:.1f} vs {pb:.1f} ms) and costs {dtrain/3600:+.2f} GPU-h more to train. "
                      f"It is dominated on compute; any claim for it must rest on quality alone.")
            elif dtrain <= 0:
                print(f"  {label.ljust(28)} dominates: cheaper to train ({dtrain/3600:+.2f} GPU-h) "
                      f"and {saving*1000:.1f} ms/molecule faster. Break-even at volume 0.")
            else:
                print(f"  {label.ljust(28)} break-even at {dtrain/saving:,.0f} molecules "
                      f"({dtrain/3600:+.2f} GPU-h extra training repaid at "
                      f"{saving*1000:.1f} ms/molecule saved)")

    json.dump({"n": a.n, "curves": data, "cost_seconds": cost, "target_fcd": target,
               "nfe_to_target": reach}, open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
