"""Round-trip contract for text/space.py, the port of tm/ring_validate.py's decisive test.

For every sentence: decompose, replay the actions in a random admissible order, and require (1) every action lands
in one gap without straddling a present token, (2) the replayed sequence equals the target exactly, (3) every
frontier action at every intermediate state is insertable (so training targets are always valid), (4) replaying the
*channel decode* path used at sampling time -- insert by (gap, channel) only, no positions -- reproduces y too.
Sentences are synthetic and deliberately dense in template occurrences, nested frames and crossing frames, because
that is where the laminar logic can break; real text is far easier.
Runs on the login node: pure python, no torch.
"""
import random, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from space import Space, Template
from traj import frontier, sample_intermediate
import numpy as np

V = 12
LIB = [
    Template([(1, 2)]),                 # phrase
    Template([(3,), (4,)]),             # frame 3 _ 4
    Template([(5,), (5,)]),             # frame with identical delimiters, like quotes
    Template([(3,), (6,), (4,)]),       # two-hole frame overlapping template 1
    Template([(1, 2, 7)]),              # phrase overlapping template 0
    Template([(8,), (9, 10)]),          # frame with a two-token piece
]


def replay(space, y, actions, prereq, rng):
    done, present, seq = set(), [], []
    while len(done) < len(actions):
        F = frontier(prereq, done)
        if not F:
            return "deadlock: no admissible action with %d left" % (len(actions) - len(done))
        for a in F:  # (3) every frontier action insertable right now
            try:
                space.gap_of(actions[a], present)
            except ValueError:
                return "frontier action %r not insertable" % (actions[a],)
        a = F[rng.randrange(len(F))]
        g = space.gap_of(actions[a], present)
        ch = space.channel(actions[a], y)
        space.apply_channel(seq, _seq_index(space, seq, present, g), ch)   # (4) decode by (gap, channel)
        present = sorted(set(present) | set(space.positions(actions[a])))
        done.add(a)
        if seq != [y[p] for p in present]:
            return "decode path diverged from position path"
    if present != list(range(len(y))):
        return "positions not covered exactly"
    if seq != list(y):
        return "final sequence != target"
    return None


def _seq_index(space, seq, present, g):
    """Gaps are indexed over present tokens; seq is exactly those tokens in order, so gap g = list index g."""
    return g


def main(n=3000, seed=0):
    rng, nrng = random.Random(seed), np.random.RandomState(seed)
    sp = Space(V, LIB, max_len=64, max_hole=6)
    tok = Space(V, [], max_len=64)
    fails, n_act, n_tpl, n_frame_nested = 0, 0, 0, 0
    for i in range(n):
        L = rng.randint(1, 30)
        y = [rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0]) for _ in range(L)]
        for s in (sp, tok):
            acts, pre = s.decompose(y, rng)
            err = replay(s, y, acts, pre, rng)
            if err:
                fails += 1
                if fails <= 5:
                    print("FAIL", s.name, y, acts, err)
            if s is sp:
                n_act += len(acts); n_tpl += sum(a[0] == "tpl" for a in acts)
                n_frame_nested += sum(1 for p in pre if p)
            # sample_intermediate targets valid at random t
            r = sample_intermediate(s, y, rng.random(), rng, nrng)
            if r is not None:
                seq, targets, c, M, k = r
                if any(g > len(seq) or ch >= s.n_channels for g, ch in targets):
                    fails += 1; print("FAIL bad target", targets)
                if s is tok and abs(c - 1.0) > 1e-9 and targets:
                    fails += 1; print("FAIL TokenInsert c != 1:", c)
    print("round-trip: %d sentences x 2 spaces, failures %d" % (n, fails))
    print("template space: %.2f actions/sentence, %.1f%% template actions, %d actions with prerequisites"
          % (n_act / float(n), 100.0 * n_tpl / max(n_act, 1), n_frame_nested))
    print("occurrence-cap hits: %d" % sp.stats["occ_cap_hits"])
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
