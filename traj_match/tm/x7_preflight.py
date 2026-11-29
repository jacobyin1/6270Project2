"""X7 pre-flight: the two checks that must pass before 14 GPU-h is committed.

CHECK A -- is `--max_size 6` a behavioural no-op on the mined library?
  The existing fixed-T=3-freq runs (n=3, FCD 2.269 +- 0.097, NSPDK 0.00204 +- 0.00012) are only a valid
  control for X7 if raising max_size does not itself change the decomposition. It should not: the freq
  library holds sizes 2-4, so larger candidate sets are enumerated, keyed, and discarded, leaving the
  candidate list and therefore the rng draws identical. If that holds, X7 needs no fresh control runs; if it
  does not, X7 is confounded with the cap and a matched control must be run.
  Tested by decomposing the same molecules under the same seed at max_size 4 and 6 and comparing the
  resulting action sequences for exact equality.

CHECK B -- do the spliced ring templates actually fire?
  A template whose key is not in `pattern_key` canonical form is never matched, so it would sit in the head
  unsupervised and never appear in a trajectory. That failure is silent and would be indistinguishable from
  a genuine null result after 14 GPU-h. This measures the share of selected actions that are ring templates
  under the omega weighting the run will use, so a dead library is caught now rather than inferred later.
"""
import argparse, json, os, random, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from compogrow import CompoGrow, template_size
import data as tmdata


def cycles(k):
    t, e = json.loads(k)
    return len(e) - len(t)


def space_with(lib_path, max_size, temperature, capacity=256):
    lj = json.load(open(lib_path))
    sp = CompoGrow(max_size=max_size, capacity=capacity, temperature=temperature)
    sp.set_library(lj["templates"], lj.get("weights"))
    return sp


def decompose_many(space, graphs, n, seed):
    """One fresh rng per molecule, seeded identically across spaces.

    A single shared rng would be wrong here: decompose consumes a variable number of draws, so one divergent
    molecule desynchronizes the stream and every later molecule differs for that reason alone. The first
    version of this function made that mistake and reported 20/1500 -- a false "the control is confounded".
    """
    pick = random.Random(seed)
    idx = [pick.randrange(len(graphs)) for _ in range(n)]
    out = []
    for j, i in enumerate(idx):
        atom, bond = graphs[i]
        d = space.decompose(atom, bond, random.Random(seed * 1000003 + j))
        out.append(None if d is None else d[1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/shared_data0/edonson/traj_match/data/zinc")
    ap.add_argument("--freq_lib", default="/shared_data0/edonson/traj_match/runs/compogrow_freq_s0/final_library.json")
    ap.add_argument("--x7_lib", required=True)
    ap.add_argument("--subset", type=int, default=50000)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--temperature", type=float, default=3.0)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()

    sub = tmdata.make_subset(a.data, a.subset, 0)
    graphs = tmdata.load_graphs(a.data, sub["train_rows"],
                                cache=os.path.join(a.data, f"graphs_N{a.subset}_seed0.npz"))

    # ---- CHECK A
    s4 = space_with(a.freq_lib, 4, a.temperature)
    s6 = space_with(a.freq_lib, 6, a.temperature)
    d4 = decompose_many(s4, graphs, a.n, seed=11)
    d6 = decompose_many(s6, graphs, a.n, seed=11)
    same = sum(1 for x, y in zip(d4, d6) if x == y)
    a_pass = same == len(d4)
    print(f"CHECK A: {same}/{len(d4)} decompositions identical at max_size 4 vs 6 -> "
          f"{'PASS (existing fixed-T3-freq runs are a valid control)' if a_pass else 'FAIL (control is confounded)'}",
          flush=True)

    # ---- CHECK B
    sx = space_with(a.x7_lib, 6, a.temperature)
    ring_ids = {i for i, k in enumerate(sx.templates) if cycles(k) > 0}
    print(f"X7 library: {len(sx.templates)} templates, {len(ring_ids)} ring-bearing", flush=True)
    dx = decompose_many(sx, graphs, a.n, seed=11)
    nact = ncomp = nring = nmol = 0
    ring_used = Counter()
    for acts in dx:
        if acts is None:
            continue
        nmol += 1
        nact += len(acts)
        for act in acts:
            if act[0] == "comp":
                ncomp += 1
                if act[2] in ring_ids:
                    nring += 1
                    ring_used[act[2]] += 1
    rep = {
        "check_a_identical": same, "check_a_n": len(d4), "check_a_pass": a_pass,
        "n_templates": len(sx.templates), "n_ring_templates": len(ring_ids),
        "molecules": nmol, "actions_per_mol": (nact / nmol if nmol else 0),
        "composite_share": (ncomp / nact if nact else 0),
        "ring_action_share": (nring / nact if nact else 0),
        "ring_actions_per_mol": (nring / nmol if nmol else 0),
        "distinct_ring_templates_used": len(ring_used),
        "check_b_pass": nring > 0 and len(ring_used) >= 3,
    }
    print(f"CHECK B: act/mol {rep['actions_per_mol']:.2f} (control 17.26), "
          f"ring actions/mol {rep['ring_actions_per_mol']:.2f}, "
          f"ring share of all actions {100*rep['ring_action_share']:.1f}%, "
          f"{len(ring_used)}/{len(ring_ids)} ring templates used -> "
          f"{'PASS' if rep['check_b_pass'] else 'FAIL (library is dead; do not launch)'}", flush=True)
    json.dump(rep, open(a.report, "w"), indent=1)
    print("OVERALL: " + ("LAUNCH" if (a_pass and rep["check_b_pass"]) else "DO NOT LAUNCH"), flush=True)


if __name__ == "__main__":
    main()
