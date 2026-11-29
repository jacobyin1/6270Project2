"""Intermediate-state sampling for the text spaces: the port of tm/actions.py:sample_intermediate.

kappa_t = t^3 (Edit Flows' "cubic scheduler"). k ~ Binomial(M, kappa_t) actions are applied in a uniformly random
admissible order; every frontier action then gets target weight c = (M - k)/|F|, and the trainer multiplies the
whole bracket by kappa_dot/(1 - kappa) (Edit Flows Eq. 23). For TokenInsert there are no prerequisites, so the
admissible order is a uniform random subset, the frontier is every missing token, c = 1, and this is exactly the
paper's insertion-only target. See docs/baseline_decisions.md §7b.
"""
import random


def kappa(t):
    return t ** 3


def kappa_weight(t):
    """kappa_dot / (1 - kappa) for kappa = t^3."""
    return 3.0 * t * t / max(1.0 - t ** 3, 1e-6)


def frontier(prereq, done):
    return [a for a in range(len(prereq)) if a not in done and prereq[a] <= done]


def sample_intermediate(space, y, t, rng, np_rng):
    """Returns (seq, targets, c, M, k): the current token list, frontier targets as (gap, channel), the per-target
    weight c, the number of actions M and how many were applied k. None if y is empty."""
    actions, prereq = space.decompose(y, rng)
    M = len(actions)
    if M == 0:
        return None
    k = int(np_rng.binomial(M, kappa(t)))
    done, present = set(), set()
    for _ in range(k):
        F = frontier(prereq, done)
        a = F[rng.randrange(len(F))]
        done.add(a)
        present.update(space.positions(actions[a]))
    ps = sorted(present)
    seq = [y[p] for p in ps]
    F = frontier(prereq, done)
    c = (M - k) / float(len(F)) if F else 0.0
    targets = [(space.gap_of(actions[a], ps), space.channel(actions[a], y)) for a in F]
    return seq, targets, c, M, k
