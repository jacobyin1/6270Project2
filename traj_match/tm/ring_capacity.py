"""Can CompoGrow's candidate miner express a ring at all, and at what max_size?

Every template in all three E1 libraries is a tree (E = V - 1, zero independent cycles), so ring bonds are
never part of a composite and must be closed later by separate `bond` primitives. CompoGrow's generated
molecules have 2.03 rings against the test set's 2.73 and 24% terminal atoms against 18%, which is what
systematically unclosed rings look like. `pattern_key` does record ring bonds, so this is not a mining bug
-- the suspicion is `max_size`: a benzene attached at one point needs anchor + 5 atoms, so at max_size = 4
it cannot be a single action.

FIRST VERSION OF THIS SCRIPT WAS WRONG and its result (reported as "no max_size makes rings adoptable",
44 candidates at every max_size) must be ignored. It called mine_candidates once on a fresh CompoGrow with
an EMPTY library. decompose() then emits only atom primitives, so every merged pair candidate has exactly
2 new atoms; 2 <= max_size always, so max_size never bound and no candidate could hold a ring. The 44 was
just the count of distinct 2-atom attachment patterns in ZINC, which is why it did not move with max_size.

Templates only reach size 4 because growth is ITERATIVE: grow_library adopts the top m candidates, and the
next round's decompositions fire those composites, so merging a composite with its neighbour yields a
larger candidate. Expressing a ring therefore needs both a max_size that admits the node set AND a growth
path whose intermediate templates are themselves adopted. This runs the real loop -- grow_library with the
freq rule, grow_m = 8, 10 rounds = 80 templates, matching the E1 libraries -- at several max_size values
and reports what the adopted library contains. Pure CPU, no training (freq needs no net).
"""
import argparse, collections, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as tmdata
from compogrow import CompoGrow, grow_library


def cycles(key):
    """Independent cycle count and the smallest cycle's length, for a template key."""
    types, edges = json.loads(key)
    V, E = len(types) + 1, len(edges)
    n_cyc = E - V + 1
    if n_cyc <= 0:
        return 0, None
    adj = collections.defaultdict(set)
    for a, b, _o in edges:
        adj[a].add(b); adj[b].add(a)
    best = None
    for start in [-1] + list(range(len(types))):
        stack = [(start, [start])]
        while stack:
            u, path = stack.pop()
            for v in adj[u]:
                if v == start and len(path) >= 3:
                    best = len(path) if best is None else min(best, len(path))
                elif v not in path:
                    stack.append((v, path + [v]))
    return n_cyc, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/shared_data0/edonson/traj_match/data/zinc")
    ap.add_argument("--subset", type=int, default=50000)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--grow_m", type=int, default=8)
    ap.add_argument("--capacity", type=int, default=256)
    # 4 is the shipped cap, 6 is E7's planned setting; a benzene attached at one point needs 5 new atoms,
    # so 6 already gives headroom. 7 is omitted deliberately: _canon brute-forces permutations of the k new
    # atoms, so k = 7 costs 5040 orderings per key against 24 at k = 4, for a question 6 already answers.
    ap.add_argument("--sizes", default="4 5 6")
    a = ap.parse_args()

    sub = tmdata.make_subset(a.data, a.subset, 0)
    graphs = tmdata.load_graphs(a.data, sub["train_rows"],
                                cache=os.path.join(a.data, f"graphs_N{a.subset}_seed0.npz"))
    print(f"{len(graphs)} graphs; {a.rounds} growth rounds x {a.grow_m} templates, freq rule\n", flush=True)
    for ms in [int(x) for x in a.sizes.split()]:
        space = CompoGrow(max_size=ms, capacity=a.capacity)
        rng = random.Random(0)
        print(f"=== max_size {ms} ===", flush=True)
        print(f"{'round':>5s} {'cands':>7s} {'lib':>5s} {'ring tmpl':>10s} {'ring mass':>10s} {'sizes':>22s}", flush=True)
        for r in range(1, a.rounds + 1):
            info = grow_library(space, graphs, rng, "freq", a.grow_m, a.capacity)
            ring = [k for k in space.templates if cycles(k)[0] > 0]
            tot = sum(space.weights.get(k, 0.0) for k in space.templates) or 1.0
            rmass = sum(space.weights.get(k, 0.0) for k in ring) / tot * 100
            sz = dict(sorted(collections.Counter(space.sizes).items()))
            print(f"{r:5d} {info['candidates']:7d} {info['library']:5d} {len(ring):10d} "
                  f"{rmass:9.1f}% {str(sz):>22s}", flush=True)
        ring = [k for k in space.templates if cycles(k)[0] > 0]
        if ring:
            rs = collections.Counter()
            for k in ring:
                rs[cycles(k)[1]] += 1
            top = sorted(ring, key=lambda k: -space.weights.get(k, 0.0))[:3]
            print(f"  ring sizes {dict(sorted(rs.items()))}")
            for k in top:
                print(f"  w={space.weights.get(k, 0.0):8.0f}  {k}")
        else:
            print("  no ring-bearing template adopted")
        print()


if __name__ == "__main__":
    main()
