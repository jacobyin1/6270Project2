"""Correctness checks for the TM action spaces (proposal appendix A.1):
  1. executing a full trajectory reconstructs the target graph exactly (up to atom relabelling);
  2. every action is applicable when executed (its prerequisites are already done);
  3. the frontier is non-empty while actions remain, so all M actions fire by t=1;
  4. frontier target heads are inside the applicable mask of the state they are scored in;
  5. coverage: the fraction of molecules each space can represent.
Run inside a pod: /tmp/tmv/bin/python -I test_actions.py --n 500
"""
import argparse, random, sys, os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as tmdata
from actions import AtomGrow, BondEdit, frontier, sample_intermediate, N_ATOM, N_BOND

NMAX = 38


def canon_graph(atom, bond):
    """Canonical form of a labelled graph, for relabelling-invariant comparison."""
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


def run_full(space, atom, bond, rng, rng_np, ctx_needed=False):
    """Execute a whole trajectory, checking applicability at each step. Returns the final state."""
    if space.name == "bondedit":
        src, actions, prereq = space.decompose(atom, bond, rng, rng_np)
        s_atom, s_bond, tmap = space.init_state(src, NMAX)
        ctx = None
    elif space.name == "fraggrow":
        dec = space.decompose(atom, bond, rng)
        if dec is None:
            return None, None, 0
        actions, prereq = dec[1], dec[2]
        s_atom, s_bond, tmap = space.init_state(atom, bond, dec, NMAX)
        ctx = (atom, bond, dec[3], dec[4])
    else:
        dec = space.decompose(atom, bond, rng)
        if dec is None:
            return None, None, 0
        root, actions, prereq = dec
        s_atom, s_bond, tmap = space.init_state(atom, root, NMAX)
        ctx = None
    M = len(actions)
    done = set()
    for _ in range(M):
        F = frontier(prereq, done)
        assert F, "frontier empty while actions remain"
        a = rng.choice(F)
        head, i, j, ch = space.head_index(actions[a], tmap)
        mx, me = space.applicable_masks(s_atom, s_bond)
        ok = mx[i, ch] if head == "X" else me[i, j, ch]
        assert ok, f"target head not applicable: {space.name} {actions[a]} head={head} {i},{j},{ch}"
        if space.name == "fraggrow":
            space.apply(actions[a], s_atom, s_bond, tmap, ctx)
        else:
            space.apply(actions[a], s_atom, s_bond, tmap)
        done.add(a)
    m = s_atom >= 0
    return s_atom[m], s_bond[np.ix_(m, m)], M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/shared_data0/edonson/traj_match/data/zinc")
    ap.add_argument("--subset", type=int, default=50000)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--spaces", default="atomgrow,bondedit,fraggrow")
    a = ap.parse_args()
    sub = tmdata.make_subset(a.data, a.subset, 0)
    graphs = tmdata.load_graphs(a.data, sub["train_rows"], cache=os.path.join(a.data, f"graphs_N{a.subset}_seed0.npz"))
    rng, rng_np = random.Random(0), np.random.default_rng(0)
    test = [graphs[i] for i in rng_np.choice(len(graphs), a.n, replace=False)]
    fails = 0
    for name in a.spaces.split(","):
        if name == "fraggrow":
            from fraggrow import build_library, FragGrow
            lib = build_library(graphs, os.path.join(a.data, f"fraglib_N{a.subset}_seed0.json"))
            space = FragGrow(lib)
            print(f"[fraggrow] library: {len(lib['fragments'])} fragments kept of {lib['n_distinct_seen']} distinct; "
                  f"{space.n_var} variants; DX_OUT={space.DX_OUT}")
        elif name == "atomgrow":
            space = AtomGrow()
        else:
            from data import ATOM_MARG, EDGE_MARG
            space = BondEdit(np.array(ATOM_MARG) / sum(ATOM_MARG), np.array(EDGE_MARG) / sum(EDGE_MARG))
        covered = exact = 0
        lens = []
        for atom, bond in test:
            try:
                fa, fb, M = run_full(space, atom, bond, rng, rng_np)
            except AssertionError as e:
                print(f"[{name}] ASSERT {e}")
                fails += 1
                continue
            if fa is None:
                continue
            covered += 1
            lens.append(M)
            if canon_graph(fa, fb) == canon_graph(atom, bond):
                exact += 1
            else:
                fails += 1
                if fails < 4:
                    print(f"[{name}] MISMATCH got {canon_graph(fa, fb)} want {canon_graph(atom, bond)}")
        print(f"[{name}] coverage {100*covered/len(test):.1f}%  exact reconstruction {exact}/{covered}  "
              f"mean trajectory length {np.mean(lens):.1f}" if covered else f"[{name}] coverage 0%")
        # intermediate-state sanity at several times
        for t in (0.0, 0.3, 0.7, 0.95):
            r = sample_intermediate(space, *test[0], t, NMAX, rng, rng_np) if space.name != "fraggrow" else None
            if r:
                _, _, targets, c, M, k = r
                assert targets or k == M, "empty frontier before all actions fired"
    print("FAILS", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
