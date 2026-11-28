"""Correctness checks for CompoGrow (proposal §4.4, Idea 2), matching the checks the hand-designed spaces
passed in test_actions.py:
  1. a full trajectory reconstructs the target graph exactly (up to atom relabelling);
  2. every action is applicable when executed, prerequisites already done;
  3. the frontier is non-empty while actions remain, so all M actions fire by t=1;
  4. every frontier target head lies inside the applicable mask of the state it is scored in;
  5. masks_torch agrees with applicable_masks (the vectorized sampler path);
  6. composites are actually used, and the discovered templates are inspected.

A composite action creates several atoms in one jump, so (1) is the check that matters most: if template
canonicalization and instantiation disagree by even one bond, reconstruction fails.

Run inside a pod:  /tmp/tmv/bin/python -I test_compogrow.py --n 200
"""
import argparse, json, os, random, sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as tmdata
from actions import frontier, masks_torch, sample_intermediate
from compogrow import CompoGrow, mine_candidates, library_overlap, pattern_key, canon_order

NMAX = 38


def canon_graph(atom, bond):
    from rdkit import Chem
    sym = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
    bt = [None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE]
    m = Chem.RWMol()
    for a in atom:
        m.AddAtom(Chem.Atom(sym[int(a)]))
    n = len(atom)
    for i in range(n):
        for j in range(i + 1, n):
            if bond[i, j]:
                m.AddBond(i, j, bt[int(bond[i, j])])
    return Chem.MolToSmiles(m.GetMol(), canonical=True)


def run_full(space, atom, bond, rng):
    """Execute a whole trajectory in a random frontier order, checking applicability at every step."""
    dec = space.decompose(atom, bond, rng)
    if dec is None:
        return None
    root, actions, prereq = dec
    s_atom, s_bond, tmap = space.init_state(atom, root, NMAX)
    done, n_comp = set(), 0
    while len(done) < len(actions):
        F = frontier(prereq, done)
        if not F:
            return {"err": "empty frontier with actions remaining"}
        a = rng.choice(F)
        act = actions[a]
        # check 4: the head this action would be scored at must be inside the applicable mask
        mx, me = space.applicable_masks(s_atom, s_bond)
        head, i, j, ch = space.head_index(act, tmap)
        ok = mx[i, ch] if head == "X" else me[i, j, ch]
        if not ok:
            return {"err": f"action {act[0]} not in applicable mask at head {head} ch {ch}"}
        space.apply(act, s_atom, s_bond, tmap)
        n_comp += act[0] == "comp"
        done.add(a)
    return {"state": (s_atom, s_bond), "tmap": tmap, "n_act": len(actions), "n_comp": n_comp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/shared_data0/edonson/traj_match/data/zinc")
    ap.add_argument("--subset", type=int, default=50000)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--mine", type=int, default=400, help="molecules used to mine the test library")
    ap.add_argument("--lib", type=int, default=48, help="templates to seed for the test")
    ap.add_argument("--max_size", type=int, default=4)
    ap.add_argument("--masks", type=int, default=150)
    a = ap.parse_args()
    rng, rng_np = random.Random(0), np.random.default_rng(0)
    sub = tmdata.make_subset(a.data, a.subset, 0)
    graphs = tmdata.load_graphs(a.data, sub["train_rows"],
                                cache=os.path.join(a.data, f"graphs_N{a.subset}_seed0.npz"))
    print(f"{len(graphs)} training graphs")

    space = CompoGrow(max_size=a.max_size, capacity=max(a.lib, 64))
    # with an empty library CompoGrow must behave exactly like AtomGrow
    r0 = run_full(space, *graphs[0], rng)
    assert r0 and "err" not in r0 and r0["n_comp"] == 0, f"empty-library run failed: {r0}"
    print("empty library: behaves as primitive-only, 0 composites")

    cnt, first_ch = mine_candidates(space, graphs, rng, n_mol=a.mine)
    top = [k for k, _ in cnt.most_common(a.lib)]
    space.set_library(top, {k: float(cnt[k]) for k in top})
    print(f"mined {len(cnt)} distinct candidates from {a.mine} molecules; seeded {len(space.templates)}")
    print("  template sizes:", dict(Counter(space.sizes)))
    print("  top 5 by frequency:", [(json.loads(k)[0], cnt[k]) for k in top[:5]])

    # ---- checks 1-4
    exact = tried = used_comp = total_comp = total_act = 0
    for q in range(a.n):
        atom, bond = graphs[rng_np.integers(0, len(graphs))]
        r = run_full(space, atom, bond, rng)
        if r is None:
            continue
        if "err" in r:
            print(f"CHECK FAILED molecule {q}: {r['err']}"); sys.exit(3)
        tried += 1
        s_atom, s_bond = r["state"]
        tmap = r["tmap"]
        n = len(atom)
        if len(tmap) != n:
            print(f"CHECK FAILED molecule {q}: created {len(tmap)} atoms, target has {n}"); sys.exit(3)
        inv = np.array([tmap[i] for i in range(n)])
        if not np.array_equal(s_atom[inv], atom):
            print(f"CHECK FAILED molecule {q}: atom types differ"); sys.exit(3)
        if not np.array_equal(s_bond[np.ix_(inv, inv)], bond):
            print(f"CHECK FAILED molecule {q}: bonds differ"); sys.exit(3)
        exact += 1
        used_comp += r["n_comp"] > 0
        total_comp += r["n_comp"]
        total_act += r["n_act"]
    print(f"exact reconstruction: {exact}/{tried} (coverage {100.0*tried/a.n:.0f}%)")
    print(f"trajectories using >=1 composite: {used_comp}/{tried}; "
          f"mean actions/molecule {total_act/max(tried,1):.1f}, composites {total_comp/max(tried,1):.1f}")
    if used_comp == 0:
        print("CHECK FAILED: library seeded but no composite was ever selected"); sys.exit(3)

    # ---- check 5: vectorized masks must match the reference implementation
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bad = 0
    for q in range(a.masks):
        atom, bond = graphs[rng_np.integers(0, len(graphs))]
        r = sample_intermediate(space, atom, bond, rng.uniform(0, 0.99), NMAX, rng, rng_np)
        if r is None:
            continue
        s_atom, s_bond = r[0], r[1]
        mx0, me0 = space.applicable_masks(s_atom, s_bond)
        A = torch.from_numpy(s_atom)[None].to(dev)
        B = torch.from_numpy(s_bond)[None].to(dev)
        mx1, me1 = masks_torch(space, A, B)
        if not (np.array_equal(mx0, mx1[0].cpu().numpy()) and np.array_equal(me0, me1[0].cpu().numpy())):
            bad += 1
            if bad < 3:
                print(f"  mismatch at state {q}: X diff {(mx0 != mx1[0].cpu().numpy()).sum()}, "
                      f"E diff {(me0 != me1[0].cpu().numpy()).sum()}")
    if bad:
        print(f"CHECK FAILED masks: {bad}/{a.masks} states differ"); sys.exit(3)
    print(f"masks_torch == applicable_masks on {a.masks} states")

    # ---- check 6: do discovered templates coincide with FragGrow's hand-designed ring systems? (§6.4)
    ov = library_overlap(space, os.path.join(a.data, f"fraglib_N{a.subset}_seed0.json"))
    print("fraggrow overlap:", json.dumps(ov))
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
