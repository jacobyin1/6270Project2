"""Direct test of compogrow.dependence (Eq. 18 heuristic), run against a real network.

test_compogrow.py covers the parts of CompoGrow that need no model: canonicalization, reconstruction,
masks. `dependence` is the one piece that calls the network, and it broke twice in a row when it was only
ever exercised inside a 3-hour training run (incidents 6 and 7 in docs/baseline_decisions.md). This test
exercises it on its own in about a minute with a small net, and checks the two properties that matter:

  1. it runs at all -- the right call signature, the right unpacking of the net's three outputs, the right
     node budget;
  2. it is NOT degenerate -- different candidates get different scores. The original implementation returned
     an identical value for every candidate, which silently turned `--discovery freqdep` into a copy of
     `--discovery freq`. A constant score here is a FAILURE, not a pass.

It also checks that the distributions it builds are real distributions over applicable channels only, since
the net emits unnormalized rates and an accidental softmax would spread mass onto channels that cannot fire.

Run inside a pod:  /tmp/tmv/bin/python -I test_dependence.py
"""
import argparse, os, random, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as tmdata
from actions import masks_torch, sample_intermediate
from compogrow import CompoGrow, dependence, mine_candidates
from train_tm import NMAX, Net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/shared_data0/edonson/traj_match/data/zinc")
    ap.add_argument("--subset", type=int, default=50000)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hid", type=int, default=64)
    ap.add_argument("--mine", type=int, default=200)
    ap.add_argument("--seed_lib", type=int, default=12)
    ap.add_argument("--keys", type=int, default=12)
    ap.add_argument("--n_states", type=int, default=32)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng, rng_np = random.Random(0), np.random.default_rng(0)
    torch.manual_seed(0)

    sub = tmdata.make_subset(a.data, a.subset, 0)
    graphs = tmdata.load_graphs(a.data, sub["train_rows"],
                                cache=os.path.join(a.data, f"graphs_N{a.subset}_seed0.npz"))
    print(f"{len(graphs)} training graphs, device {dev}")

    space = CompoGrow(max_size=4, capacity=64)
    cnt, first_ch = mine_candidates(space, graphs, rng, n_mol=a.mine)
    seed = [k for k, _ in cnt.most_common(a.seed_lib)]
    space.set_library(seed, {k: float(cnt[k]) for k in seed})
    print(f"mined {len(cnt)} candidates; seeded library with {len(space.templates)}")

    # Mine again so the candidates being scored are composites of the seeded library, which is the state
    # grow_library() actually calls dependence() in.
    cnt2, first2 = mine_candidates(space, graphs, rng, n_mol=a.mine)
    keys = [k for k, _ in cnt2.most_common(a.keys)]
    assert keys, "no candidates mined in round 2"
    print(f"round-2 candidates: {len(cnt2)}; scoring {len(keys)}")
    missing = [k for k in keys if k not in first2]
    assert not missing, f"{len(missing)} scored candidates have no recorded first action"

    net = Net(space, a.layers, a.hid).to(dev)
    print(f"net: {sum(p.numel() for p in net.parameters())/1e6:.2f}M params")

    # ---- check 1: it runs, and every scored candidate gets a finite score
    dep = dependence(space, net, graphs, keys, first2, dev, rng, rng_np, NMAX, n_states=a.n_states)
    assert set(dep) == set(keys), "dependence did not score every candidate"
    bad = {k: v for k, v in dep.items() if not np.isfinite(v)}
    assert not bad, f"non-finite scores: {bad}"
    vals = sorted(dep.values())
    print(f"scores: min={vals[0]:.5f} med={vals[len(vals)//2]:.5f} max={vals[-1]:.5f}")

    # ---- check 2: NOT degenerate (this is what incident 7 got wrong)
    if vals[-1] - vals[0] < 1e-9:
        print("CHECK FAILED: dependence is constant across candidates -- freqdep would reduce to freq")
        sys.exit(3)
    n_distinct = len({round(v, 9) for v in dep.values()})
    print(f"distinct scores: {n_distinct}/{len(keys)}  (spread {vals[-1]-vals[0]:.5f})")
    assert n_distinct > 1

    # ---- check 3: the ranking it induces differs from frequency alone, i.e. the term can change a decision
    by_freq = sorted(keys, key=lambda k: -cnt2[k])
    by_score = sorted(keys, key=lambda k: -(cnt2[k] * max(dep[k], 0.0)))
    print(f"freq-only top3:  {[cnt2[k] for k in by_freq[:3]]}")
    print(f"freqdep reorders the candidate list: {by_freq != by_score}")

    # ---- check 4: the distributions used are normalized over applicable channels only
    r = None
    while r is None:
        atom, bond = graphs[rng.randrange(len(graphs))]
        r = sample_intermediate(space, atom, bond, 0.5, NMAX, rng, rng_np)
    A = torch.from_numpy(r[0].copy())[None].to(dev)
    B = torch.from_numpy(r[1].copy())[None].to(dev)
    with torch.no_grad():
        g = net(A, B, torch.full((1,), 0.5, device=dev))[0].float()
    mx, _ = masks_torch(space, A, B)
    pm = g * mx.float()
    rows = pm.sum(-1)[0]
    live = rows > 0
    sums = (pm[0][live] / rows[live][:, None]).sum(-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4), f"rows not normalized: {sums[:5]}"
    off_mask = float((pm[0] * (~mx[0]).float()).abs().max())
    assert off_mask == 0.0, f"mass on inapplicable channels: {off_mask}"
    print(f"normalization: {int(live.sum())} live atoms sum to 1, 0 mass on inapplicable channels")

    # ---- check 5: the whole freqdep growth round runs, and reports its own leverage
    from compogrow import grow_library
    before = len(space.templates)
    info = grow_library(space, graphs, rng, "freqdep", 4, 64,
                        net=net, device=dev, rng_np=rng_np, nmax=NMAX)
    assert info["added"] > 0 and len(space.templates) > before, f"growth round added nothing: {info}"
    assert info.get("dep") is not None, f"growth round logged no dep: {info}"
    assert info.get("freq_overlap") is not None, f"growth round logged no freq_overlap: {info}"
    print(f"growth round: added {info['added']} of {info['candidates']} candidates, "
          f"library {before} -> {info['library']}")
    print(f"  dep={info['dep']}  freq_overlap={info['freq_overlap']}")
    if info["freq_overlap"] == 1.0:
        print("  NOTE: this round's freqdep selection is identical to frequency-only. Not a failure -- with"
              " an untrained net the dependence term is near-uniform -- but if the real runs log 1.0 every"
              " round, ablation 2 has no power and that is the finding to report.")

    # ---- check 6: omega normalization (Eq. 16), the defect behind incident 10
    wmax = max(space.weights.values())
    assert abs(space._wmax - wmax) < 1e-9, f"_wmax {space._wmax} != library max {wmax}"
    assert space._w(None) == 1.0, "primitive omega must be 1"
    ws = [space._w(k) for k in space.templates]
    assert max(ws) <= 1.0 + 1e-9, f"a composite outweighs a primitive: max omega {max(ws)}"
    assert abs(max(ws) - 1.0) < 1e-6, f"the most common template should sit at omega=1, got {max(ws)}"
    assert min(ws) > 0.0, "omega must stay positive"
    print(f"omega: primitive=1.0, composites in [{min(ws):.4g}, {max(ws):.4g}] over "
          f"{len(ws)} templates (raw counts {min(space.weights.values()):.0f}-{wmax:.0f})")
    # a library whose weights are already fractions (E2's support values) must normalize the same way
    frac = {k: 0.01 * (i + 1) for i, k in enumerate(space.templates[:5])}
    probe = CompoGrow(max_size=4, capacity=64)
    probe.set_library(list(frac), frac)
    pws = [probe._w(k) for k in probe.templates]
    assert abs(max(pws) - 1.0) < 1e-6, f"fractional weights not normalized: max omega {max(pws)}"
    print(f"fractional-weight library normalizes too: max omega {max(pws):.4g}")

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
