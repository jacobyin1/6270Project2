"""Ceiling probe: how often can ring templates fire if omega alone is pushed as far as it can go?

omega is `(w / wmax)^(1/T)` with wmax the library maximum, so **omega = 1 is the hard ceiling** -- the same
preference a primitive always carries, and no weight can exceed it. The diagnostic showed rings available in
93% of molecules yet selected in 0.75% of actions at parity, which means weight is not the binding
constraint. This measures what the ceiling buys: every ring template set to w = wmax, i.e. omega = 1 for all
111 of them, with the mined templates untouched.

If ring usage is still a fraction of a percent at the ceiling, then no weighting makes CompoGrow use rings
the way FragGrow does, and the difference is structural: FragGrow *contracts* every ring system into a
super-node before building its tree (fraggrow.py docstring), so a ring there is the only possible
explanation of those atoms. CompoGrow offers a ring as one competing subtree explanation among many, and the
decomposition distribution rarely picks it however it is weighted.
"""
import argparse, json, os, random, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import compogrow as CG
from compogrow import CompoGrow, pattern_key
import data as tmdata


def cycles(k):
    t, e = json.loads(k)
    return len(e) - len(t)


def usage(space, graphs, n, seed, cap):
    old = CG.MAX_CAND
    CG.MAX_CAND = cap
    ring_ids = {i for i, k in enumerate(space.templates) if cycles(k) > 0}
    pick = random.Random(seed)
    idx = [pick.randrange(len(graphs)) for _ in range(n)]
    sel = nact = ncomp = nmol = 0
    used = Counter()
    for j, i in enumerate(idx):
        atom, bond = graphs[i]
        d = space.decompose(atom, bond, random.Random(seed * 1000003 + j))
        if d is None:
            continue
        nmol += 1
        for act in d[1]:
            nact += 1
            if act[0] == "comp":
                ncomp += 1
                if act[2] in ring_ids:
                    sel += 1
                    used[act[2]] += 1
    CG.MAX_CAND = old
    return {"molecules": nmol, "actions_per_mol": nact / nmol, "composite_share": ncomp / nact,
            "ring_actions_per_mol": sel / nmol, "ring_action_share": sel / nact,
            "distinct_ring_templates_used": len(used), "n_ring_templates": len(ring_ids)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/shared_data0/edonson/traj_match/data/zinc")
    ap.add_argument("--x7_lib", default="/shared_data0/edonson/traj_match/x7/lib_rings_s0.json")
    ap.add_argument("--subset", type=int, default=50000)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--cap", type=int, default=4096)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()

    sub = tmdata.make_subset(a.data, a.subset, 0)
    graphs = tmdata.load_graphs(a.data, sub["train_rows"],
                                cache=os.path.join(a.data, f"graphs_N{a.subset}_seed0.npz"))
    lj = json.load(open(a.x7_lib))
    wmax = max(lj["weights"].values())
    rep = {"wmax": wmax, "cap": a.cap}

    for mode in ("parity_top", "all_at_ceiling"):
        w = dict(lj["weights"])
        if mode == "all_at_ceiling":
            for k in lj["templates"]:
                if cycles(k) > 0:
                    w[k] = wmax
        sp = CompoGrow(max_size=6, capacity=256, temperature=3.0)
        sp.set_library(lj["templates"], w)
        oms = sorted(sp._w(k) for k in sp.templates if cycles(k) > 0)
        r = usage(sp, graphs, a.n, 11, a.cap)
        r["ring_omega_min"] = oms[0]
        r["ring_omega_median"] = oms[len(oms) // 2]
        r["ring_omega_max"] = oms[-1]
        rep[mode] = r
        print(f"{mode:<16} ring omega min {oms[0]:.3f} median {oms[len(oms)//2]:.3f} max {oms[-1]:.3f}"
              f"  ->  rings {r['ring_actions_per_mol']:.3f}/mol "
              f"({100*r['ring_action_share']:.2f}% of actions), "
              f"{r['distinct_ring_templates_used']}/{r['n_ring_templates']} used, "
              f"act/mol {r['actions_per_mol']:.2f}", flush=True)

    json.dump(rep, open(a.report, "w"), indent=1)


if __name__ == "__main__":
    main()
