"""X7 diagnostic: why does max_size 6 change the decomposition, and why do the ring templates not fire?

`_subtrees` is depth-first (`frontier.pop()`) under a fixed budget of MAX_CAND = 64 enumerated sets per
anchor. At max_size 6 the search dives deeper before exhausting, so the budget is spent on large sets and
the small matching ones a max_size-4 run would have seen are DISPLACED rather than merely supplemented.
Raising max_size is therefore not additive under a binding cap, which is what CHECK A measured (955/1500
identical) and is a property of the code, not of the check.

Two things this decides:
  1. Does the cap bind at max_size 4? If it never does, that enumeration is already complete, and running
     max_size 6 with a cap large enough not to bind makes the matching-candidate list identical -- so the
     existing fixed-T=3-freq runs stay a valid control and X7 costs 14 GPU-h rather than 28.
  2. Is the low ring share (0.6% of actions) caused by that truncation, by omega, or by availability?
     Each implies a different fix, and two of the three would make X7 a null for a mechanical reason.
"""
import argparse, json, os, random, sys, time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import compogrow as CG
from compogrow import CompoGrow, pattern_key, template_size
from actions import adj_list, bfs_tree
import data as tmdata


def cycles(k):
    t, e = json.loads(k)
    return len(e) - len(t)


def cap_stats(graphs, n, max_size, cap, seed=5):
    """How often the enumeration budget binds, and how large the candidate pool gets."""
    old = CG.MAX_CAND
    CG.MAX_CAND = cap
    rng = random.Random(seed)
    calls = bound = 0
    sizes = []
    for _ in range(n):
        atom, bond = graphs[rng.randrange(len(graphs))]
        root = rng.randrange(len(atom))
        parent, order = bfs_tree(adj_list(bond), root, rng)
        if len(order) != len(atom):
            continue
        tc = {}
        for v in order[1:]:
            tc.setdefault(parent[v], []).append(v)
        for u in order:
            out = CG._subtrees(u, tc, set(), max_size)
            if not out:
                continue
            calls += 1
            sizes.append(len(out))
            if len(out) >= cap:
                bound += 1
    CG.MAX_CAND = old
    return {"max_size": max_size, "cap": cap, "anchor_calls": calls,
            "cap_bound": bound, "cap_bound_frac": (bound / calls if calls else 0.0),
            "mean_pool": (sum(sizes) / len(sizes) if sizes else 0.0), "max_pool": (max(sizes) if sizes else 0)}


def decomp_set(space, graphs, n, seed, cap):
    old = CG.MAX_CAND
    CG.MAX_CAND = cap
    pick = random.Random(seed)
    idx = [pick.randrange(len(graphs)) for _ in range(n)]
    out = []
    t0 = time.time()
    for j, i in enumerate(idx):
        atom, bond = graphs[i]
        d = space.decompose(atom, bond, random.Random(seed * 1000003 + j))
        out.append(None if d is None else d[1])
    dt = time.time() - t0
    CG.MAX_CAND = old
    return out, dt


def ring_usage(space, graphs, n, seed, cap):
    """Availability vs selection for the ring templates, separating the two explanations."""
    old = CG.MAX_CAND
    CG.MAX_CAND = cap
    ring_ids = {i for i, k in enumerate(space.templates) if cycles(k) > 0}
    ring_keys = {k for k in space.templates if cycles(k) > 0}
    pick = random.Random(seed)
    idx = [pick.randrange(len(graphs)) for _ in range(n)]
    avail_mol = sel = nact = nmol = 0
    omegas = []
    for j, i in enumerate(idx):
        atom, bond = graphs[i]
        rng = random.Random(seed * 1000003 + j)
        # availability: does any ring template appear among the enumerated candidates anywhere?
        root = rng.randrange(len(atom))
        parent, order = bfs_tree(adj_list(bond), root, rng)
        if len(order) != len(atom):
            continue
        tc = {}
        for v in order[1:]:
            tc.setdefault(parent[v], []).append(v)
        hit = False
        for u in order:
            for s in CG._subtrees(u, tc, set(), space.max_size):
                if len(s) == 1:
                    continue
                k = pattern_key(atom, bond, u, s)
                if k in ring_keys:
                    hit = True
                    omegas.append(space._w(k))
        if hit:
            avail_mol += 1
        d = space.decompose(atom, bond, random.Random(seed * 1000003 + j))
        if d is None:
            continue
        nmol += 1
        for act in d[1]:
            nact += 1
            if act[0] == "comp" and act[2] in ring_ids:
                sel += 1
    CG.MAX_CAND = old
    om = sorted(omegas)
    return {"cap": cap, "molecules": nmol, "ring_available_in_molecules": avail_mol,
            "ring_available_frac": (avail_mol / nmol if nmol else 0.0),
            "ring_actions": sel, "ring_actions_per_mol": (sel / nmol if nmol else 0.0),
            "ring_action_share": (sel / nact if nact else 0.0),
            "omega_median": (om[len(om) // 2] if om else None),
            "omega_max": (om[-1] if om else None), "omega_min": (om[0] if om else None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/shared_data0/edonson/traj_match/data/zinc")
    ap.add_argument("--freq_lib", default="/shared_data0/edonson/traj_match/runs/compogrow_freq_s0/final_library.json")
    ap.add_argument("--x7_lib", default="/shared_data0/edonson/traj_match/x7/lib_rings_s0.json")
    ap.add_argument("--subset", type=int, default=50000)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--big_cap", type=int, default=4096)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()

    sub = tmdata.make_subset(a.data, a.subset, 0)
    graphs = tmdata.load_graphs(a.data, sub["train_rows"],
                                cache=os.path.join(a.data, f"graphs_N{a.subset}_seed0.npz"))

    rep = {"MAX_CAND_default": CG.MAX_CAND}
    print(f"MAX_CAND default = {CG.MAX_CAND}\n")

    # 1. does the budget bind?
    rep["cap_ms4_64"] = cap_stats(graphs, a.n, 4, 64)
    rep["cap_ms6_64"] = cap_stats(graphs, a.n, 6, 64)
    rep["cap_ms6_big"] = cap_stats(graphs, a.n, 6, a.big_cap)
    for k in ("cap_ms4_64", "cap_ms6_64", "cap_ms6_big"):
        s = rep[k]
        print(f"{k:<14} max_size {s['max_size']} cap {s['cap']:<5} "
              f"binds {100*s['cap_bound_frac']:5.1f}% of {s['anchor_calls']} anchors, "
              f"mean pool {s['mean_pool']:.1f}, max {s['max_pool']}")

    # 2. is max_size 6 a no-op on the MINED library once the budget no longer binds?
    lj = json.load(open(a.freq_lib))
    def mk(ms):
        sp = CompoGrow(max_size=ms, capacity=256, temperature=3.0)
        sp.set_library(lj["templates"], lj.get("weights"))
        return sp
    d4, t4 = decomp_set(mk(4), graphs, a.n, 11, 64)
    d6, t6 = decomp_set(mk(6), graphs, a.n, 11, 64)
    d6b, t6b = decomp_set(mk(6), graphs, a.n, 11, a.big_cap)
    d4b, t4b = decomp_set(mk(4), graphs, a.n, 11, a.big_cap)
    same_64 = sum(1 for x, y in zip(d4, d6) if x == y)
    same_big = sum(1 for x, y in zip(d4b, d6b) if x == y)
    rep["noop_ms6_cap64"] = {"identical": same_64, "n": len(d4)}
    rep["noop_ms6_capbig"] = {"identical": same_big, "n": len(d4b)}
    rep["seconds_per_1000_decomp"] = {"ms4_cap64": 1000 * t4 / a.n, "ms6_cap64": 1000 * t6 / a.n,
                                      "ms6_capbig": 1000 * t6b / a.n, "ms4_capbig": 1000 * t4b / a.n}
    print(f"\nmined library, max_size 4 vs 6 at cap 64   : {same_64}/{len(d4)} identical")
    print(f"mined library, max_size 4 vs 6 at cap {a.big_cap}: {same_big}/{len(d4b)} identical"
          f"   <- if this is {len(d4b)}/{len(d4b)}, the existing control is valid at the raised cap")
    print("seconds per 1000 decompositions: " + json.dumps(
        {k: round(v, 2) for k, v in rep["seconds_per_1000_decomp"].items()}))

    # 3. ring availability vs selection, at both caps
    ljx = json.load(open(a.x7_lib))
    def mkx():
        sp = CompoGrow(max_size=6, capacity=256, temperature=3.0)
        sp.set_library(ljx["templates"], ljx.get("weights"))
        return sp
    rep["rings_cap64"] = ring_usage(mkx(), graphs, a.n, 11, 64)
    rep["rings_capbig"] = ring_usage(mkx(), graphs, a.n, 11, a.big_cap)
    for k in ("rings_cap64", "rings_capbig"):
        s = rep[k]
        print(f"\n{k}: rings available in {100*s['ring_available_frac']:.1f}% of molecules, "
              f"selected {s['ring_actions_per_mol']:.3f}/mol ({100*s['ring_action_share']:.2f}% of actions)")
        print(f"   omega over available ring candidates: min {s['omega_min']:.3f} "
              f"median {s['omega_median']:.3f} max {s['omega_max']:.3f}")

    json.dump(rep, open(a.report, "w"), indent=1)


if __name__ == "__main__":
    main()
