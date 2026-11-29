"""Validation for the ring-contracted decomposer, before any training run uses it.

A decomposer that silently produces wrong trajectories would train a model on corrupted targets and show up
only as poor metrics 14 GPU-h later, indistinguishable from a real negative result. The decisive test is
therefore a ROUND TRIP: replay every action through the space's own `init_state`/`apply` and require the
reconstructed graph to equal the target exactly -- atom types, every bond, and no extra atoms. That is the
property training depends on, and it is checked on the contracted decomposer and on the original one
side by side, so a failure can be attributed.

Also reported, because each is a way the experiment could be void rather than negative:
  - coverage: molecules the decomposer refuses (returns None)
  - ring usage: ring actions per molecule and share of actions, the number §6x predicts should rise from
    1.22% to roughly 20% if contraction works
  - actions per molecule, which should fall toward FragGrow's 9.9 as rings replace 5-6 atom actions each
  - ring-detection disagreement against FragGrow's rdkit definition, which this trades away for speed
  - decomposition cost, since the dataloader must keep 8 workers ahead of an A100
"""
import argparse, json, os, random, sys, time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import compogrow as CG
from compogrow import CompoGrow
import ring_contract
import data as tmdata

NMAX = 38


def cycles(k):
    t, e = json.loads(k)
    return len(e) - len(t)


def round_trip(space, atom, bond, dec):
    """Replay the actions and require exact reconstruction of the target graph."""
    root, actions, prereq = dec
    s_atom, s_bond, tmap = space.init_state(atom, root, NMAX)
    for act in actions:
        space.apply(act, s_atom, s_bond, tmap)
    n = len(atom)
    if len(tmap) != n:
        return "atom count %d != %d" % (len(tmap), n)
    placed = set(tmap.values())
    for k in range(NMAX):
        if (k in placed) != (s_atom[k] >= 0):
            return "state slot %d occupancy mismatch" % k
    for i in range(n):
        if int(s_atom[tmap[i]]) != int(atom[i]):
            return "atom type at %d" % i
        for j in range(i + 1, n):
            if int(s_bond[tmap[i], tmap[j]]) != int(bond[i, j]):
                return "bond (%d,%d): got %d want %d" % (i, j, s_bond[tmap[i], tmap[j]], bond[i, j])
    return None


def run(space, graphs, n, seed, cap, label):
    old = CG.MAX_CAND
    CG.MAX_CAND = cap
    ring_ids = {i for i, k in enumerate(space.templates) if cycles(k) > 0}
    pick = random.Random(seed)
    idx = [pick.randrange(len(graphs)) for _ in range(n)]
    nmol = nact = ncomp = nring = nnone = 0
    bad = []
    used = Counter()
    t0 = time.time()
    for j, i in enumerate(idx):
        atom, bond = graphs[i]
        dec = space.decompose(atom, bond, random.Random(seed * 1000003 + j))
        if dec is None:
            nnone += 1
            continue
        nmol += 1
        err = round_trip(space, atom, bond, dec)
        if err and len(bad) < 5:
            bad.append({"mol_row": int(i), "error": err})
        elif err:
            bad.append({"mol_row": int(i)})
        for act in dec[1]:
            nact += 1
            if act[0] == "comp":
                ncomp += 1
                if act[2] in ring_ids:
                    nring += 1
                    used[act[2]] += 1
    dt = time.time() - t0
    CG.MAX_CAND = old
    r = {"label": label, "molecules": nmol, "refused": nnone, "round_trip_failures": len(bad),
         "examples": bad[:5], "actions_per_mol": (nact / nmol if nmol else 0),
         "composite_share": (ncomp / nact if nact else 0),
         "ring_actions_per_mol": (nring / nmol if nmol else 0),
         "ring_action_share": (nring / nact if nact else 0),
         "distinct_ring_templates_used": len(used), "n_ring_templates": len(ring_ids),
         "seconds_per_1000": 1000 * dt / max(nmol + nnone, 1)}
    print(f"{label:<22} round-trip failures {len(bad):>4}/{nmol}   refused {nnone:>3}   "
          f"act/mol {r['actions_per_mol']:>6.2f}   rings {r['ring_actions_per_mol']:>6.3f}/mol "
          f"({100*r['ring_action_share']:>5.2f}%)   {len(used):>3}/{len(ring_ids)} templates   "
          f"{r['seconds_per_1000']:>7.2f} s/1000", flush=True)
    return r


def detect_agreement(graphs, n, seed=3):
    """How often 2-edge-connected components reproduce FragGrow's rdkit ring systems."""
    from fraggrow import ring_systems
    rng = random.Random(seed)
    agree = partial = 0
    nx_total = fast_total = 0
    for _ in range(n):
        atom, bond = graphs[rng.randrange(len(graphs))]
        a = set(ring_systems(atom, bond))
        _, members = ring_contract.ring_components(bond)
        b = set(members)
        nx_total += len(a)
        fast_total += len(b)
        if a == b:
            agree += 1
        elif a & b:
            partial += 1
    return {"molecules": n, "exact_agreement": agree, "partial": partial,
            "rdkit_ring_systems": nx_total, "fast_ring_systems": fast_total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/shared_data0/edonson/traj_match/data/zinc")
    ap.add_argument("--x7_lib", default="/shared_data0/edonson/traj_match/x7/lib_rings_s0.json")
    ap.add_argument("--subset", type=int, default=50000)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--cap", type=int, default=4096)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()

    sub = tmdata.make_subset(a.data, a.subset, 0)
    graphs = tmdata.load_graphs(a.data, sub["train_rows"],
                                cache=os.path.join(a.data, f"graphs_N{a.subset}_seed0.npz"))
    lj = json.load(open(a.x7_lib))

    def mk():
        sp = CompoGrow(max_size=6, capacity=256, temperature=3.0)
        sp.set_library(lj["templates"], lj.get("weights"))
        return sp

    rep = {"cap": a.cap, "n": a.n}
    print(f"{'':22} {'validation of the trajectory contract and the ring regime'}\n")
    rep["original"] = run(mk(), graphs, a.n, 11, a.cap, "original decompose")
    print(ring_contract.patch(), flush=True)
    rep["contracted"] = run(mk(), graphs, a.n, 11, a.cap, "ring-contracted")
    rep["detection"] = detect_agreement(graphs, 200)
    d = rep["detection"]
    print(f"\nring detection vs rdkit on {d['molecules']} molecules: exact {d['exact_agreement']}, "
          f"partial {d['partial']}; ring systems rdkit {d['rdkit_ring_systems']} vs fast {d['fast_ring_systems']}")

    ok = (rep["contracted"]["round_trip_failures"] == 0 and rep["original"]["round_trip_failures"] == 0
          and rep["contracted"]["ring_action_share"] > 0.05)
    rep["verdict_launch"] = bool(ok)
    print("\nVERDICT: " + ("LAUNCH -- trajectories exact and rings now carry the decomposition"
                           if ok else "DO NOT LAUNCH -- see failures above"))
    json.dump(rep, open(a.report, "w"), indent=1)


if __name__ == "__main__":
    main()
