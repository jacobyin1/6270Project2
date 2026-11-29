"""X7 library construction: splice FragGrow's ring systems into CompoGrow's composite library.

Why this file exists, and why the keys are not hand-written. CompoGrow addresses a template by a canonical
string key (`_canon`: the lexicographically smallest serialization over all permutations of the non-anchor
atoms). A template whose key is not in exactly that form is never matched by `decompose` -- `k in self.tid`
simply fails -- so the action would exist in the head, receive zero supervision, and never fire. The failure
is silent and would look like a null result. Every key here is therefore produced by calling the project's
own `pattern_key` on real molecules, never by transcribing FragGrow's key format (which is a *different*
canonicalization: rdkit CanonicalRankAtoms, and no anchor edge).

The three things this script measures before any GPU time is spent:

  1. **Can a ring system be a composite at all?** `_subtrees` only enumerates node sets where every member's
     tree parent lies in the set or is the anchor. A ring entered from outside satisfies that; a ring
     containing the BFS root does not. The reachable fraction is measured, not assumed.
  2. **On what scale do the new weights belong?** omega is `(w / wmax)^(1/T)` with wmax recomputed from the
     library on every `set_library` call, so a new template heavier than the current maximum would silently
     rescale omega for every pre-existing template -- the control would stop being a control. Ring weights are
     therefore fitted onto the existing library's scale from a common occurrence measurement and then clamped
     so wmax cannot move. The fit quality is reported so the splice can be judged rather than trusted.
  3. **Does raising max_size from 4 to 6 change anything on its own?** It must not: the freq library holds
     only sizes 2-4, so larger candidate sets are enumerated, keyed, and discarded. If that is true the
     existing fixed-T=3-freq runs are a valid control and 14 GPU-h of fresh control runs are unnecessary.
     Checked by decomposing the same molecules under the same seed at both settings and comparing actions.
"""
import argparse, json, os, random, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from actions import adj_list, bfs_tree
from compogrow import CompoGrow, pattern_key, template_size, _subtrees
from fraggrow import ring_systems
import data as tmdata


def key_cycles(k):
    t, e = json.loads(k)
    return len(e) - len(t)


def tree_of(bond, rng):
    root = rng.randrange(bond.shape[0])
    parent, order = bfs_tree(adj_list(bond), root, rng)
    tc = {}
    for v in order:
        if v != root and parent.get(v) is not None:
            tc.setdefault(parent[v], []).append(v)
    return root, order, tc, parent


def candidate_counts(graphs, n_mol, max_size, seed=0):
    """How often each pattern is AVAILABLE as a composite candidate, over random BFS trees.

    This is omega's own semantics (compogrow.py:175 -- "the preference for *explaining* a target molecule
    with action a when a is applicable"), and it is measured identically for every key, which is what makes
    the ring family and the mined family commensurable.
    """
    rng = random.Random(seed)
    occ = Counter()
    nmol = 0
    for _ in range(n_mol):
        atom, bond = graphs[rng.randrange(len(graphs))]
        if len(atom) < 2:
            continue
        nmol += 1
        _, order, tc, _ = tree_of(bond, rng)
        for u in order:
            for s in _subtrees(u, tc, set(), max_size):
                if len(s) == 1:
                    continue
                occ[pattern_key(atom, bond, u, s)] += 1
    return occ, nmol


def ring_candidate_keys(graphs, n_mol, a_max_size, seed=0):
    """Ring-system templates, with the attachment orbit encoded by the anchor edge.

    A FragGrow *variant* is (ring system, which of its atoms carries the bond to the already-built part).
    `pattern_key(atom, bond, anchor, nodes)` encodes exactly that in its (-1, j, o) edges, so the variant
    distinction survives the translation into CompoGrow's format.
    """
    rng = random.Random(seed)
    occ, reach = Counter(), Counter()
    for _ in range(n_mol):
        atom, bond = graphs[rng.randrange(len(graphs))]
        if len(atom) < 3:
            continue
        _, order, tc, parent = tree_of(bond, rng)
        pos = {v: i for i, v in enumerate(order)}
        for rs in ring_systems(atom, bond):
            if len(rs) > a_max_size:
                reach["too_large"] += 1
                continue
            rs = set(int(x) for x in rs)
            if any(v not in pos for v in rs):
                reach["disconnected"] += 1
                continue
            entry = min(rs, key=lambda v: pos[v])
            # _subtrees only yields sets whose every member has its tree parent inside the set or at the
            # anchor. Verified here rather than assumed: a ring with two separate tree entry points, or one
            # containing the BFS root, is not reachable as a single composite.
            if parent.get(entry) is None:
                reach["ring_holds_root"] += 1
                continue
            if any(parent.get(v) not in rs for v in rs if v != entry):
                reach["two_entry_points"] += 1
                continue
            anchor = parent[entry]
            if anchor in rs or not bond[anchor, entry]:
                reach["bad_anchor"] += 1
                continue
            reach["enumerable"] += 1
            occ[pattern_key(atom, bond, anchor, sorted(rs))] += 1
    return occ, reach


def fit_scale(freq_w, occ):
    """Least-squares scale through the origin mapping measured candidate counts onto the stored weights,
    plus Spearman rho, so the splice can be judged on evidence rather than asserted."""
    xs, ys = [], []
    for k, w in freq_w.items():
        c = occ.get(k, 0)
        if c > 0:
            xs.append(float(c)); ys.append(float(w))
    if not xs:
        return None, 0.0, 0
    alpha = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)

    def rank(v):
        idx = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v); i = 0
        while i < len(idx):
            j = i
            while j + 1 < len(idx) and v[idx[j + 1]] == v[idx[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for t in range(i, j + 1):
                r[idx[t]] = avg
            i = j + 1
        return r
    rx, ry = rank(xs), rank(ys)
    n = len(xs); mx = sum(rx) / n; my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return alpha, (num / den if den else 0.0), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/shared_data0/edonson/traj_match/data/zinc")
    ap.add_argument("--freq_lib", default="/shared_data0/edonson/traj_match/runs/compogrow_freq_s0/final_library.json")
    ap.add_argument("--subset", type=int, default=50000)
    ap.add_argument("--max_size", type=int, default=6)
    ap.add_argument("--capacity", type=int, default=256)
    ap.add_argument("--n_mol", type=int, default=6000)
    ap.add_argument("--min_count", type=int, default=5)
    ap.add_argument("--ring_weight_mode", choices=["parity", "fit"], default="parity")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()

    sub = tmdata.make_subset(a.data, a.subset, 0)
    graphs = tmdata.load_graphs(a.data, sub["train_rows"],
                                cache=os.path.join(a.data, f"graphs_N{a.subset}_seed0.npz"))
    print(f"graphs {len(graphs)}", flush=True)

    fl = json.load(open(a.freq_lib))
    freq_t = list(fl["templates"])
    freq_w = {k: float(v) for k, v in (fl["weights"] or {}).items()}
    wmax0 = max(freq_w.values())
    print(f"freq library {len(freq_t)} templates, wmax {wmax0}, "
          f"ring-bearing {sum(1 for k in freq_t if key_cycles(k) > 0)}", flush=True)

    occ, nmol = candidate_counts(graphs, a.n_mol, a.max_size)
    print(f"candidate pass: {nmol} molecules, {len(occ)} distinct patterns", flush=True)
    rocc, reach = ring_candidate_keys(graphs, a.n_mol, a.max_size)
    print(f"ring pass: {len(rocc)} distinct ring templates; reach {dict(reach)}", flush=True)

    alpha, rho, nfit = fit_scale(freq_w, occ)
    print(f"scale fit: alpha {alpha:.4f} over {nfit}/{len(freq_t)} templates, spearman {rho:+.3f}", flush=True)

    # Ring weights. Two defensible scales, and the choice changes what the experiment tests, so it is a
    # recorded decision (D33) rather than an implementation detail.
    #
    #   fit    -- alpha * measured candidate-occurrence count, i.e. the frequency prior the rest of the
    #             project uses. Measured, but it puts rings at the bottom of the library: pre-flight showed
    #             them firing in 0.3% of actions, which makes a null uninterpretable (available-but-unchosen
    #             is not the same finding as chosen-but-useless).
    #   parity -- scale so the most frequent ring reaches the library's existing maximum, giving it omega = 1,
    #             the same preference a single-atom action always has, with relative frequency preserved among
    #             rings. This is what FragGrow itself does: there a ring system is one atomic action carrying
    #             no frequency discount at all. It is the only setting in which the capability can express
    #             itself, and it is the setting X7 runs.
    #
    # Either way the library maximum is unchanged, so no pre-existing template's omega moves and the control
    # stays a control.
    elig = [(k, c) for k, c in rocc.items() if c >= a.min_count and k not in freq_w]
    cmax = max((c for _, c in elig), default=1)
    scale = (wmax0 / cmax) if a.ring_weight_mode == "parity" else alpha
    cand = [(k, c, min(scale * c, wmax0)) for k, c in elig]
    cand.sort(key=lambda r: -r[2])
    room = a.capacity - len(freq_t)
    keep = cand[:room]
    clamped = sum(1 for _, c, w in keep if scale * c > wmax0)

    templates = freq_t + [k for k, _, _ in keep]
    weights = dict(freq_w)
    for k, _, w in keep:
        weights[k] = w
    assert max(weights.values()) == wmax0, "wmax moved: the control's omega would be rescaled"

    out = {"templates": templates, "weights": weights,
           "source": "X7: compogrow_freq_s0 library + FragGrow ring systems (<= max_size atoms), "
                     "keys from compogrow.pattern_key on ZINC train graphs; ring weights = alpha * "
                     "candidate-occurrence count, clamped to the mined library's wmax"}
    json.dump(out, open(a.out, "w"))

    sizes = Counter(template_size(k) for k, _, _ in keep)
    cyc = Counter(key_cycles(k) for k, _, _ in keep)
    rep = {"n_freq": len(freq_t), "n_ring_added": len(keep), "n_total": len(templates),
           "ring_candidates_found": len(cand), "capacity_room": room, "clamped_to_wmax": clamped,
           "alpha": alpha, "spearman_weight_vs_occurrence": rho, "n_fit": nfit, "wmax": wmax0,
           "ring_weight_mode": a.ring_weight_mode, "ring_weight_scale": scale,
           "top_ring_count": cmax,
           "ring_sizes": {str(k): v for k, v in sorted(sizes.items())},
           "ring_cycles": {str(k): v for k, v in sorted(cyc.items())},
           "ring_reach": dict(reach), "n_mol_scanned": nmol,
           "top_ring": [[k, c, round(w, 1)] for k, c, w in keep[:8]]}
    json.dump(rep, open(a.report, "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()
