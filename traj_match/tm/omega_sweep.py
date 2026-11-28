"""How much does the omega scale change trajectory length? Pure CPU, no training, no network.

D22 normalizes composite weights to (0, 1] with the most common template at exactly 1.0, equal to a
primitive. `decompose` samples at each frontier node from {applicable composites at omega(k)} union
{one primitive per pending child at omega = 1}, so a composite competes against `|pending|` primitives
each weighted 1. With every omega <= 1 the primitive path is favoured at every step by both the child
count and the weight. This measures what that costs in trajectory length, which is what Idea 2 is
supposed to reduce, over a range of scales for the SAME library.

scale s multiplies every composite omega by s (omega_max = s); s = 1 is D22 as shipped, and
s = raw_max reproduces the incident-10 behaviour.
"""
import argparse, json, os, random, sys
sys.path.insert(0, "/home/edonson/traj_match/tm")
import data as tmdata
from compogrow import CompoGrow


def measure(space, graphs, idxs, rng):
    """mean actions/molecule, mean composite actions/molecule, molecules decomposed, templates used."""
    tot_act = tot_comp = tot_mol = 0
    used = set()
    for i in idxs:
        atom, bond = graphs[i]
        out = space.decompose(atom, bond, rng)
        if out is None:
            continue  # disconnected target; decompose declines it
        _root, actions, _prereq = out
        tot_mol += 1
        tot_act += len(actions)
        for a in actions:
            if a[0] == "comp":
                tot_comp += 1
                used.add(a[2])
    return tot_act / tot_mol, tot_comp / tot_mol, tot_mol, len(used)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--data", default="/shared_data0/edonson/traj_match/data/zinc")
    ap.add_argument("--subset", type=int, default=50000)
    ap.add_argument("--n_mol", type=int, default=400)
    a = ap.parse_args()

    sub = tmdata.make_subset(a.data, a.subset, 0)
    graphs = tmdata.load_graphs(a.data, sub["train_rows"],
                                cache=os.path.join(a.data, f"graphs_N{a.subset}_seed0.npz"))
    L = json.load(open(a.lib))
    keys = L["templates"]
    w = {k: float(v) for k, v in L.get("weights", {}).items()}
    raw_max = max(w.values()) if w else 1.0
    print(f"library {a.lib}")
    print(f"  {len(keys)} templates, raw weights {min(w.values()):.0f}-{raw_max:.0f}" if w else "  no weights")

    rng0 = random.Random(0)
    idxs = [rng0.randrange(len(graphs)) for _ in range(a.n_mol)]

    space = CompoGrow(max_size=4, capacity=max(256, len(keys)))
    space.set_library([], None)
    prim, _, n, _ = measure(space, graphs, idxs, random.Random(1))
    if w:
        ws = sorted(v / raw_max for v in w.values())
        q = [ws[int(f * (len(ws) - 1))] for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
        print("  omega under D22 (count/max): min %.4f p25 %.4f med %.4f p75 %.4f max %.4f"
              % tuple(q))
        print("  templates with omega >= 0.1: %d of %d" % (sum(1 for v in ws if v >= 0.1), len(ws)))
    print(f"\n{'setting':>24s} {'s':>5s} {'T':>5s} {'med w':>9s} {'actions/mol':>12s} {'comp/mol':>9s} "
          f"{'templates used':>15s} {'vs primitive':>13s}")
    print(f"{'primitives only':>24s} {'-':>5s} {'-':>5s} {'-':>9s} {prim:12.2f} {0.0:9.2f} {0:15d} "
          f"{'0.0%':>13s}")

    # omega(k) = s * (count_k / max_count)^(1/T).  `s` is the exploitation knob (composite vs primitive),
    # `T` tempers the frequency prior: T = 1 keeps discovery's count ordering at full sharpness, T -> inf
    # flattens every composite to s.  _w() computes (w / _wmax)^(1/T), so setting _wmax = max/s**T gives
    # exactly s * (count/max)^(1/T).
    for label, s, T in [("D22 as shipped (s1 T1)", 1.0, 1.0),
                        ("s2 T1", 2.0, 1.0), ("s5 T1", 5.0, 1.0),
                        ("s10 T1", 10.0, 1.0), ("s25 T1", 25.0, 1.0),
                        ("raw counts (incident 10)", raw_max, 1.0),
                        ("s1 T2", 1.0, 2.0), ("s1 T3", 1.0, 3.0), ("s1 T5", 1.0, 5.0),
                        ("s2 T3", 2.0, 3.0), ("s2 T5", 2.0, 5.0)]:
        space.set_library(keys, w)
        space.temperature = T
        space._wmax = raw_max / (s ** T)
        ws = sorted(max(v / space._wmax, 1e-9) ** (1.0 / T) for v in w.values()) if w else [1.0]
        med = ws[len(ws) // 2]
        act, comp, n, nu = measure(space, graphs, idxs, random.Random(1))
        print(f"{label:>24s} {s:5.1f} {T:5.1f} {med:9.3f} {act:12.2f} {comp:9.2f} {nu:15d} "
              f"{(act/prim-1)*100:12.1f}%")
    space.temperature = 1.0

    # uniform omega: every composite equal to a primitive, counts ignored
    space.set_library(keys, {k: 1.0 for k in keys})
    act, comp, n, nu = measure(space, graphs, idxs, random.Random(1))
    print(f"{'uniform omega = 1':>24s} {1.0:5.1f} {'inf':>5s} {1.0:9.3f} {act:12.2f} {comp:9.2f} {nu:15d} "
          f"{(act/prim-1)*100:12.1f}%")
    print(f"\n{n} molecules per setting, same molecules and same rng seed throughout")


if __name__ == "__main__":
    main()
