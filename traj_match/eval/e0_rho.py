"""E0 gate statistic (decision D15): does the cheap proxy reward rank action vocabularies the way a longer
reference run does?

For each vocabulary the quality read is the same functional the search would optimize,
`Q = -(FCD + 10 * invalid_fraction)` on the iteration split (D21), so the gate measures the fidelity of the
*reward*, not of some other metric. Spearman rho between the proxy ranking and the reference ranking decides
whether the GRPO arm runs:

  rho >= 0.7   proxy reward usable            -> run E3 (GRPO)
  0.4 - 0.7    coarse filtering only          -> feedback refinement without policy updates
  rho < 0.4    reward is noise                -> drop the RL arm and report it (proposal sec 5.5)

Also reported, because the thresholds alone would hide the failure mode D15 was written about:
  - rho between proxy quality and mean trajectory length. If the proxy ranking is explained by trajectory
    length, a high rho against the reference means only that *both* budgets favour short trajectories, not
    that the proxy detects vocabulary quality. That makes the gate's own conclusion conditional, so it is
    printed next to it rather than buried.
  - the same two statistics restricted to the FragGrow variants, which all have ~10 actions per molecule.
    This is the subpopulation the discovery experiments actually search over -- composite vocabularies of
    similar trajectory length -- so it is the figure that tells us whether the proxy can rank vocabularies
    that the length confound cannot separate.
  - top-1 and top-3 agreement, which is what a search actually consumes.
"""
import argparse, glob, json, os


def rank(xs):
    """Average ranks, ascending; ties share the mean rank."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    n = len(a)
    if n < 3:
        return None
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    return num / (da * db) if da and db else None


def quality(run):
    mp = os.path.join(run, "metrics.json")
    if not os.path.exists(mp):
        return None, None
    m = json.load(open(mp))
    if m.get("fcd") is None or not m.get("n_generated"):
        return None, None
    q = -(float(m["fcd"]) + 10.0 * (1.0 - m.get("validity", 0.0) / 100.0))
    tp = os.path.join(run, "traj_stats.json")
    act = json.load(open(tp)).get("mean_actions") if os.path.exists(tp) else None
    return q, act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/shared_data0/edonson/traj_match/runs")
    ap.add_argument("--out", default="/home/edonson/traj_match/docs/e0_gate.json")
    a = ap.parse_args()
    variants = sorted(os.path.basename(p.rstrip("/")).replace("e0_proxy_", "")
                      for p in glob.glob(os.path.join(a.runs, "e0_proxy_*")))
    rows, missing = [], []
    for v in variants:
        qp, ap_ = quality(os.path.join(a.runs, f"e0_proxy_{v}"))
        qr, ar = quality(os.path.join(a.runs, f"e0_ref_{v}"))
        if qp is None or qr is None:
            missing.append((v, qp is None, qr is None))
            continue
        rows.append({"variant": v, "q_proxy": round(qp, 4), "q_ref": round(qr, 4),
                     "actions": ap_ or ar})
    print(f"{'variant':18s} {'Q_proxy':>9s} {'Q_ref':>9s} {'actions':>8s}")
    for r in sorted(rows, key=lambda r: -r["q_ref"]):
        print(f"{r['variant']:18s} {r['q_proxy']:9.3f} {r['q_ref']:9.3f} "
              f"{(r['actions'] if r['actions'] is not None else float('nan')):8.1f}")
    for v, p_, r_ in missing:
        print(f"{v:18s} MISSING {'proxy ' if p_ else ''}{'ref' if r_ else ''}")
    if len(rows) < 3:
        print(f"\nonly {len(rows)} paired variants -- cannot compute rho yet")
        return
    rho = spearman([r["q_proxy"] for r in rows], [r["q_ref"] for r in rows])
    acts = [r["actions"] for r in rows]
    rho_len = (spearman([r["q_proxy"] for r in rows], [-x for x in acts])
               if all(x is not None for x in acts) else None)
    by_p = [r["variant"] for r in sorted(rows, key=lambda r: -r["q_proxy"])]
    by_r = [r["variant"] for r in sorted(rows, key=lambda r: -r["q_ref"])]
    verdict = ("run GRPO (E3)" if rho >= 0.7 else
               "coarse filtering only -- feedback refinement, no policy updates" if rho >= 0.4 else
               "reward is noise -- drop the RL arm and report it")
    frag = [r for r in rows if r["variant"] not in ("v01_atomgrow", "v02_bondedit")]
    rho_f = rho_fl = None
    if len(frag) >= 3:
        rho_f = spearman([r["q_proxy"] for r in frag], [r["q_ref"] for r in frag])
        fa = [r["actions"] for r in frag]
        if all(x is not None for x in fa):
            rho_fl = spearman([r["q_proxy"] for r in frag], [-x for x in fa])
    out = {"n_paired": len(rows), "rho_proxy_vs_ref": round(rho, 4),
           "n_fraggrow": len(frag),
           "rho_proxy_vs_ref_fraggrow_only": None if rho_f is None else round(rho_f, 4),
           "rho_proxy_vs_shortness_fraggrow_only": None if rho_fl is None else round(rho_fl, 4),
           "rho_proxy_vs_shortness": None if rho_len is None else round(rho_len, 4),
           "top1_agree": by_p[0] == by_r[0],
           "top3_overlap": len(set(by_p[:3]) & set(by_r[:3])),
           "best_proxy": by_p[0], "best_ref": by_r[0],
           "verdict": verdict, "rows": rows}
    print("\n" + json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
