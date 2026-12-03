"""Gapped-tiling lattice for trajectory matching.

Library entries are tuples of token ids with -1 as a wildcard ("token does not include
that position"). Entries must be canonical: first and last element non-wildcard.

Pipeline per training item:
    lattice = build_lattice(x, ...)            # depends only on (x, library) -> cacheable per phase
    lb      = log_backward(...)                # prior backward, also cacheable
    z       = sample_prior(...)                # z ~ p(z | s_F), O(L)
    written = sample_written(z, t, ...)        # s_t ~ p_t(. | z): each token applied w.p. t
    j, p, v = rb_targets(...)                  # sparse RB target: pi(piece p starts at j, unwritten)

The model rate is then u(s, place p at j) = q(p | j) / (1 - t), and the null class at j
gets 1 - sum_p pi(p, j).
"""
import numpy as np
from numba import njit

from project2.flow.method.clibrary import CompiledLibrary


# --------------------------------------------------------------------------------------
# Numba kernels
# --------------------------------------------------------------------------------------
@njit(cache=True)
def _lae(a, b):  # log(exp(a) + exp(b))
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    if a > b:
        return a + np.log1p(np.exp(b - a))
    return b + np.log1p(np.exp(a - b))


@njit(cache=True)
def _build(x, vals, plen, cover, logw, by_first, first_ptr, W):
    """Builds the reachable part of the (position, coverage-mask) lattice.

    States are numbered in creation order, which is topological (by position).
    Edges out of state s are e in [out_ptr[s], out_ptr[s+1]).
    e_piece = -1 marks the pass-through edge at an already-covered position.
    """
    L = x.shape[0]
    S = 1 << max(W - 1, 0)
    stamp = np.full(S, -1, np.int64)  # stamp[mask] == j+1 <=> mask already has a state at j+1
    sid = np.zeros(S, np.int64)

    st_mask = np.zeros(4 * L + 8, np.int64)
    st_pos = np.zeros(4 * L + 8, np.int64)
    out_ptr = np.zeros(4 * L + 9, np.int64)
    e_dst = np.zeros(16 * L + 16, np.int64)
    e_piece = np.zeros(16 * L + 16, np.int64)
    e_w = np.zeros(16 * L + 16, np.float64)
    match = np.zeros(vals.shape[0], np.int64)

    n_s = 1
    n_e = 0
    s = 0
    for j in range(L):
        # pieces whose content matches x at j (independent of the mask)
        n_m = 0
        tok = x[j]
        for k in range(first_ptr[tok], first_ptr[tok + 1]):
            p = by_first[k]
            if j + plen[p] > L:
                continue
            ok = True
            for o in range(1, plen[p]):
                c = vals[p, o]
                if c >= 0 and x[j + o] != c:
                    ok = False
                    break
            if ok:
                match[n_m] = p
                n_m += 1

        end = n_s  # states at position j are exactly [s, end)
        while s < end:
            m = st_mask[s]
            out_ptr[s] = n_e
            n_moves = 1 if (m & 1) else n_m
            for a in range(n_moves):
                if m & 1:
                    p = -1
                    nm = m >> 1
                    w = 0.0
                else:
                    p = match[a]
                    if cover[p] & m:
                        continue
                    nm = (m | cover[p]) >> 1
                    w = logw[p]
                # look up / create destination state at j+1
                if stamp[nm] != j + 1:
                    stamp[nm] = j + 1
                    if n_s >= st_mask.shape[0]:
                        st_mask = np.concatenate((st_mask, np.zeros_like(st_mask)))
                        st_pos = np.concatenate((st_pos, np.zeros_like(st_pos)))
                        out_ptr = np.concatenate((out_ptr, np.zeros_like(out_ptr)))
                    sid[nm] = n_s
                    st_mask[n_s] = nm
                    st_pos[n_s] = j + 1
                    n_s += 1
                if n_e >= e_dst.shape[0]:
                    e_dst = np.concatenate((e_dst, np.zeros_like(e_dst)))
                    e_piece = np.concatenate((e_piece, np.zeros_like(e_piece)))
                    e_w = np.concatenate((e_w, np.zeros_like(e_w)))
                e_dst[n_e] = sid[nm]
                e_piece[n_e] = p
                e_w[n_e] = w
                n_e += 1
            s += 1

    while s < n_s:  # terminal state(s) at position L: no out-edges
        out_ptr[s] = n_e
        s += 1
    out_ptr[n_s] = n_e
    return (st_pos[:n_s].copy(), st_mask[:n_s].copy(), out_ptr[: n_s + 1].copy(),
            e_dst[:n_e].copy(), e_piece[:n_e].copy(), e_w[:n_e].copy())


@njit(cache=True)
def _log_backward(out_ptr, e_dst, w):
    n_s = out_ptr.shape[0] - 1
    lb = np.full(n_s, -np.inf)
    lb[n_s - 1] = 0.0  # terminal = last created state
    for s in range(n_s - 2, -1, -1):
        acc = -np.inf
        for e in range(out_ptr[s], out_ptr[s + 1]):
            acc = _lae(acc, w[e] + lb[e_dst[e]])
        lb[s] = acc
    return lb


@njit(cache=True)
def _sample_prior(L, st_pos, out_ptr, e_dst, e_piece, e_w, lb, u):
    """z[j] = piece index starting at j, -1 otherwise. u: L uniforms."""
    z = np.full(L, -1, np.int64)
    s = 0
    while out_ptr[s] < out_ptr[s + 1]:
        j = st_pos[s]
        r = u[j]
        acc = 0.0
        chosen = out_ptr[s + 1] - 1
        for e in range(out_ptr[s], out_ptr[s + 1]):
            acc += np.exp(e_w[e] + lb[e_dst[e]] - lb[s])
            if r < acc:
                chosen = e
                break
        z[j] = e_piece[chosen]
        s = e_dst[chosen]
    return z


@njit(cache=True)
def _sample_written(z, vals, plen, t, u):
    """Each token of z is applied independently w.p. t (= Bin(m,t) count + uniform order)."""
    L = z.shape[0]
    written = np.zeros(L, np.bool_)
    for j in range(L):
        p = z[j]
        if p >= 0 and u[j] < t:
            for o in range(plen[p]):
                if vals[p, o] >= 0:
                    written[j + o] = True
    return written


@njit(cache=True)
def _rb_targets(st_pos, out_ptr, e_dst, e_piece, e_w, vals, plen, written, t, n_pieces):
    """Posterior over segmentations given s_t, with per-token weight w*t (written),
    w*(1-t) (blank), 0 (partially written). Returns sparse marginals of
    'piece p starts at j and is still unwritten'."""
    n_s = out_ptr.shape[0] - 1
    n_e = e_dst.shape[0]
    lt = np.log(t)
    l1t = np.log1p(-t)
    w2 = np.zeros(n_e)
    pending = np.zeros(n_e, np.bool_)
    for s in range(n_s):
        j = st_pos[s]
        for e in range(out_ptr[s], out_ptr[s + 1]):
            p = e_piece[e]
            if p < 0:
                continue  # pass-through edge, weight 0
            nw = 0
            nb = 0
            for o in range(plen[p]):
                if vals[p, o] >= 0:
                    if written[j + o]:
                        nw += 1
                    else:
                        nb += 1
            if nw > 0 and nb > 0:
                w2[e] = -np.inf
            elif nb == 0:
                w2[e] = e_w[e] + lt
            else:
                w2[e] = e_w[e] + l1t
                pending[e] = True

    la = np.full(n_s, -np.inf)
    la[0] = 0.0
    for s in range(n_s):
        if la[s] == -np.inf:
            continue
        for e in range(out_ptr[s], out_ptr[s + 1]):
            d = e_dst[e]
            la[d] = _lae(la[d], la[s] + w2[e])
    lb = _log_backward(out_ptr, e_dst, w2)
    logZ = la[n_s - 1]

    out_j = np.empty(n_e, np.int64)
    out_p = np.empty(n_e, np.int64)
    out_v = np.empty(n_e, np.float64)
    n_out = 0
    acc = np.zeros(n_pieces)
    touched = np.empty(n_pieces, np.int64)
    n_t = 0
    cur = 0
    for s in range(n_s + 1):
        j = st_pos[s] if s < n_s else -1
        if j != cur:  # flush accumulated marginals of position cur
            for k in range(n_t):
                p = touched[k]
                out_j[n_out] = cur
                out_p[n_out] = p
                out_v[n_out] = acc[p]
                n_out += 1
                acc[p] = 0.0
            n_t = 0
            cur = j
        if s == n_s or la[s] == -np.inf:
            continue
        for e in range(out_ptr[s], out_ptr[s + 1]):
            if not pending[e]:
                continue
            v = np.exp(la[s] + w2[e] + lb[e_dst[e]] - logZ)
            if v <= 0.0:
                continue
            p = e_piece[e]
            if acc[p] == 0.0:
                touched[n_t] = p
                n_t += 1
            acc[p] += v
    return out_j[:n_out].copy(), out_p[:n_out].copy(), out_v[:n_out].copy()

@njit(cache=True)
def _seg_entropy(out_ptr, e_dst, w, lb):
    """H(z | s_F) of the prior segmentation posterior, in nats: log Z - E[sum of log-weights]."""
    n_s = out_ptr.shape[0] - 1
    la = np.full(n_s, -np.inf)       # forward log-scores
    la[0] = 0.0
    logZ = lb[0]                     # backward score of the start state = log partition function
    ew = 0.0                         # E[sum of log-weights of the chosen pieces]
    for s in range(n_s):             # states are in topological order
        if la[s] == -np.inf:
            continue
        for e in range(out_ptr[s], out_ptr[s + 1]):
            d = e_dst[e]
            la[d] = _lae(la[d], la[s] + w[e])
            if w[e] != 0.0:
                p_edge = np.exp(la[s] + w[e] + lb[d] - logZ)   # P(segmentation uses this edge)
                ew += p_edge * w[e]
    return logZ - ew


@njit(cache=True)
def _piece_marginals(out_ptr, e_dst, e_piece, w, lb, n_pieces):
    """Expected number of times each piece is used, under the prior p(z | s_F)."""
    n_s = out_ptr.shape[0] - 1
    la = np.full(n_s, -np.inf)
    la[0] = 0.0
    logZ = lb[0]
    counts = np.zeros(n_pieces)
    for s in range(n_s):
        if la[s] == -np.inf:
            continue
        for e in range(out_ptr[s], out_ptr[s + 1]):
            d = e_dst[e]
            la[d] = _lae(la[d], la[s] + w[e])
            p = e_piece[e]
            if p >= 0:
                counts[p] += np.exp(la[s] + w[e] + lb[d] - logZ)
    return counts


# --------------------------------------------------------------------------------------
# Python-facing wrappers
# --------------------------------------------------------------------------------------
class Lattice:
    def __init__(self, x, lib: CompiledLibrary):
        x = np.ascontiguousarray(x, dtype=np.int64)
        self.L = x.shape[0]
        (self.st_pos, self.st_mask, self.out_ptr,
         self.e_dst, self.e_piece, self.e_w) = _build(
            x, lib.vals, lib.plen, lib.cover, lib.logw, lib.by_first, lib.first_ptr, lib.W)
        if self.st_pos[-1] != self.L:
            raise ValueError("no valid tiling: is every token covered by a singleton piece?")
        self.lb = _log_backward(self.out_ptr, self.e_dst, self.e_w)  # prior, cacheable

    def sample_prior(self, rng):
        return _sample_prior(self.L, self.st_pos, self.out_ptr, self.e_dst,
                             self.e_piece, self.e_w, self.lb, rng.random(self.L))

    def rb_targets(self, written, t, lib: CompiledLibrary):
        j, p, v = _rb_targets(self.st_pos, self.out_ptr, self.e_dst, self.e_piece, self.e_w,
                              lib.vals, lib.plen, written, t, lib.n)
        return j, lib.slot[p], v

    def segmentation_entropy(self):
        """H(z | s_F) in nats. Depends only on (x, library), so it is cacheable per phase."""
        return _seg_entropy(self.out_ptr, self.e_dst, self.e_w, self.lb)

    def piece_counts(self, lib: CompiledLibrary):
        """Expected use count of each piece (indexed like lib.pieces) under p(z | s_F)."""
        return _piece_marginals(self.out_ptr, self.e_dst, self.e_piece, self.e_w, self.lb, lib.n)
