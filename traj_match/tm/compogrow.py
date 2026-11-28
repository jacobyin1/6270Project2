"""CompoGrow: online discovery of composite actions from supplied primitives (proposal §4.4, "Idea 2").

Starts from the AtomGrow primitive library A0 and grows a library L_r = A0 ∪ C_r of *composite* actions, each
of which executes a chain of primitives T_a = T_ak ∘ … ∘ T_a1 as **one** CTMC jump (Eq. 15). Primitives are
never removed, so the original construction paths stay available as the library changes.

Template representation
-----------------------
A composite template is a rooted attachment pattern: k new atoms, the bonds among them, and the bonds joining
them to the anchor atom (canonical position -1). Applying it at a built atom i appends all k atoms and all of
those bonds at once. Arguments are *parameterized* -- the template stores relative positions, never absolute
atom indices -- which is what makes a discovered action reusable rather than a memorized example (§4.4,
"Candidates are converted into reusable templates by parameterizing their arguments").

Templates are canonicalized by brute force over permutations of their k new atoms (k ≤ max_size, so ≤ 24
orderings), giving one key per isomorphism class. Any ordering may be used to instantiate it, since all
orderings of a class produce the same graph.

Channel layout (node head): [ AddAtom: N_ATOM*N_BOND | one channel per template ]
Edge head is AddBond, unchanged from AtomGrow. A template fixes all of its own bond orders, so a composite
needs no bond-order argument of its own.

Relation to FragGrow
--------------------
FragGrow's library is *given*: ring systems mined with chemical knowledge (SSSR + fusion merging). CompoGrow's
library is *discovered* from primitive co-occurrence with no notion of a ring. Whether discovery recovers
FragGrow's vocabulary is the interpretability test in §6.4, and `library_overlap()` measures it directly.
"""
import itertools
import json
from collections import Counter
from functools import lru_cache

import numpy as np

from actions import N_ATOM, N_BOND, adj_list, bfs_tree

MAX_CAND = 64  # cap on candidate decompositions enumerated per anchor, to bound decomposition cost


# ---------------------------------------------------------------- template canonicalization
@lru_cache(maxsize=1 << 18)
def _canon(types, edges):
    """Canonical key of a raw pattern. `types` is the atom types in some order; `edges` are (a, b, order)
    with -1 meaning the anchor and 0..k-1 indexing `types`. Returns the lexicographically smallest
    serialization over all permutations of the non-anchor atoms."""
    k = len(types)
    best = None
    for perm in itertools.permutations(range(k)):
        # perm[j] = which original index sits at canonical position j
        pos = {orig: j for j, orig in enumerate(perm)}
        t = [types[perm[j]] for j in range(k)]
        e = []
        for a, b, o in edges:
            aa = -1 if a == -1 else pos[a]
            bb = -1 if b == -1 else pos[b]
            if aa > bb:
                aa, bb = bb, aa
            e.append((aa, bb, o))
        ser = json.dumps([t, sorted(e)])
        if best is None or ser < best:
            best = ser
    return best


def pattern_key(atom, bond, anchor, nodes):
    """Canonical key of the pattern that attaching `nodes` to `anchor` would realize in the target graph."""
    nodes = sorted(nodes)
    types = tuple(int(atom[i]) for i in nodes)
    edges = []
    for j, v in enumerate(nodes):
        o = int(bond[anchor, v])
        if o:
            edges.append((-1, j, o))
    for j in range(len(nodes)):
        for l in range(j + 1, len(nodes)):
            o = int(bond[nodes[j], nodes[l]])
            if o:
                edges.append((j, l, o))
    return _canon(types, tuple(sorted(edges)))


def template_size(key):
    return len(json.loads(key)[0])


def canon_order(atom, bond, anchor, nodes):
    """The ordering of `nodes` that realizes the canonical form, so apply() can rebuild the exact bonds."""
    nodes = sorted(nodes)
    target = pattern_key(atom, bond, anchor, nodes)
    for perm in itertools.permutations(range(len(nodes))):
        idx = [nodes[p] for p in perm]
        types = tuple(int(atom[i]) for i in idx)
        edges = []
        for j in range(len(idx)):
            o = int(bond[anchor, idx[j]])
            if o:
                edges.append((-1, j, o))
            for l in range(j + 1, len(idx)):
                o2 = int(bond[idx[j], idx[l]])
                if o2:
                    edges.append((j, l, o2))
        if json.dumps([list(types), sorted(edges)]) == target:
            return idx
    return None


# ---------------------------------------------------------------- candidate subtree enumeration
def _subtrees(anchor, tree_children, covered, max_size):
    """Every connected set S of uncovered atoms with |S| <= max_size such that each member's tree parent is
    in S or is `anchor`. These are exactly the sets a composite rooted at `anchor` could create."""
    seeds = [c for c in tree_children.get(anchor, ()) if c not in covered]
    out, seen = [], set()
    frontier = []
    for c in seeds:
        s = frozenset((c,))
        seen.add(s)
        out.append(s)
        frontier.append(s)
    while frontier and len(out) < MAX_CAND:
        s = frontier.pop()
        if len(s) >= max_size:
            continue
        # grow by a tree child of a member, or by another uncovered child of the anchor
        grow = [y for x in s for y in tree_children.get(x, ()) if y not in covered and y not in s]
        grow += [c for c in seeds if c not in s]
        for y in grow:
            t = s | {y}
            if t not in seen:
                seen.add(t)
                out.append(t)
                frontier.append(t)
                if len(out) >= MAX_CAND:
                    break
    return out


class CompoGrow:
    """AtomGrow primitives plus a discovered library of composite attachment templates."""
    name = "compogrow"

    def __init__(self, templates=(), weights=None, max_size=4, temperature=1.0, capacity=256):
        self.max_size = max_size
        self.temperature = temperature
        self.capacity = capacity
        self.set_library(list(templates), weights)

    def set_library(self, templates, weights=None):
        """Replace the composite library. Primitives are untouched, so earlier construction paths survive.

        The node head is sized for `capacity` templates from the start and unused slots are masked
        inapplicable, so library growth never changes the network's output shape mid-training (which would
        otherwise invalidate the optimizer state and the checkpoint)."""
        templates = list(templates)[: self.capacity]
        self.templates = templates
        self.tid = {k: i for i, k in enumerate(templates)}
        self.sizes = [template_size(k) for k in templates]
        self.parsed = [json.loads(k) for k in templates]
        self.weights = dict(weights or {})
        # Largest raw weight in the library, the divisor in _w(). Recomputed on every library change, so a
        # grown library and a fixed library loaded from --lib_json are treated identically.
        self._wmax = max(self.weights.values()) if self.weights else 1.0
        if self._wmax <= 0:
            self._wmax = 1.0
        self.DXA = N_ATOM * N_BOND
        self.DX_OUT = self.DXA + self.capacity
        self.DE_OUT = N_BOND
        # Unused slots get an unsatisfiable size requirement, so they are never applicable.
        self.sizes_full = self.sizes + [1 << 30] * (self.capacity - len(self.sizes))
        self._sizes_t = None  # invalidate the cached GPU tensor used by masks_torch

    def _w(self, key):
        """omega(a)^(1/T) from Eq. 16, normalized per library. Primitives get omega = 1.

        omega is the preference for *explaining* a target molecule with action `a` when `a` is applicable --
        it chooses which of the many admissible decompositions becomes a training example, and never reaches
        the network. `self.weights` holds raw mining counts, because `grow_library` needs that scale to prune
        consistently across rounds, so the normalization is applied here at use time: a composite's omega is
        its count divided by the library's largest count, giving omega in (0, 1] with the most common template
        at 1.0, equal to a primitive.

        Storing raw counts and dividing by omega=1 for primitives was the defect behind incident 10: counts
        reach the thousands, so decomposition picked composites over primitives at up to 2318:1, q_r(tau)
        collapsed onto the biggest available composite, and the model emitted the same few chunks
        (uniqueness 63.7%, FCD 24.75 against FragGrow's 2.51). Normalizing per library also puts every
        discovery rule on one scale, so ablation 2 compares rules rather than weight magnitudes.
        """
        if key is None:
            return 1.0
        w = self.weights.get(key, 1.0) / self._wmax
        return max(w, 1e-9) ** (1.0 / max(self.temperature, 1e-6))

    # ---- decomposition: primitive trace with compatible subsequences replaced by library actions
    def decompose(self, atom, bond, rng):
        n = len(atom)
        root = rng.randrange(n)
        parent, order = bfs_tree(adj_list(bond), root, rng)
        if len(order) != n:
            return None  # disconnected target
        tree_children = {}
        for v in order[1:]:
            tree_children.setdefault(parent[v], []).append(v)

        actions, prereq = [], []
        creator = {root: None}
        covered = set()
        consumed = set()  # bonds realized by an atom-creating action

        for u in order:  # u is built by the time its children are handled
            if u != root and u not in creator:
                continue
            while True:
                pending = [c for c in tree_children.get(u, ()) if c not in covered]
                if not pending:
                    break
                cands = []  # (weight, key_or_None, nodes)
                for s in _subtrees(u, tree_children, covered, self.max_size):
                    if len(s) == 1:
                        continue
                    k = pattern_key(atom, bond, u, s)
                    if k in self.tid:
                        cands.append((self._w(k), k, sorted(s)))
                cands += [(self._w(None), None, [c]) for c in pending]  # primitives always available
                tot = sum(c[0] for c in cands)
                r = rng.random() * tot
                acc = 0.0
                pick = cands[-1]
                for c in cands:
                    acc += c[0]
                    if r <= acc:
                        pick = c
                        break
                _, key, nodes = pick
                aid = len(actions)
                if key is None:
                    v = nodes[0]
                    actions.append(("atom", u, v, int(atom[v]), int(bond[u, v])))
                    consumed.add((min(u, v), max(u, v)))
                else:
                    idx = canon_order(atom, bond, u, nodes)
                    if idx is None:  # canonicalization disagreed; fall back to a primitive
                        v = nodes[0]
                        actions.append(("atom", u, v, int(atom[v]), int(bond[u, v])))
                        consumed.add((min(u, v), max(u, v)))
                        nodes = [v]
                        idx = None
                    else:
                        actions.append(("comp", u, self.tid[key], tuple(idx)))
                        for x in idx:
                            consumed.add((min(u, x), max(u, x))) if bond[u, x] else None
                        for x, y in itertools.combinations(idx, 2):
                            if bond[x, y]:
                                consumed.add((min(x, y), max(x, y)))
                prereq.append(set() if creator[u] is None else {creator[u]})
                for x in nodes:
                    covered.add(x)
                    creator[x] = aid

        # every bond not realized by an atom-creating action becomes a ring-closure primitive
        for i in range(n):
            for j in range(i + 1, n):
                if bond[i, j] and (i, j) not in consumed:
                    req = {creator[x] for x in (i, j) if creator.get(x) is not None}
                    actions.append(("bond", i, j, int(bond[i, j])))
                    prereq.append(req)
        return root, actions, prereq

    # ---- state machinery
    def init_state(self, atom, root, nmax):
        s_atom = -np.ones(nmax, np.int64)
        s_bond = np.zeros((nmax, nmax), np.int64)
        s_atom[0] = atom[root]
        return s_atom, s_bond, {root: 0}

    def apply(self, act, s_atom, s_bond, tmap):
        if act[0] == "atom":
            _, u, v, typ, b = act
            k = len(tmap)
            s_atom[k] = typ
            iu = tmap[u]
            s_bond[iu, k] = s_bond[k, iu] = b
            tmap[v] = k
        elif act[0] == "comp":
            _, u, tid, idx = act
            types, edges = self.parsed[tid]
            iu = tmap[u]
            base = len(tmap)
            for j, tgt in enumerate(idx):
                s_atom[base + j] = types[j]
                tmap[tgt] = base + j
            for a, b, o in edges:
                ia = iu if a == -1 else base + a
                ib = iu if b == -1 else base + b
                s_bond[ia, ib] = s_bond[ib, ia] = o
        else:
            _, i, j, b = act
            a, c = tmap[i], tmap[j]
            s_bond[a, c] = s_bond[c, a] = b

    def head_index(self, act, tmap):
        if act[0] == "atom":
            _, u, v, typ, b = act
            return ("X", tmap[u], -1, typ * N_BOND + (b - 1))
        if act[0] == "comp":
            _, u, tid, _ = act
            return ("X", tmap[u], -1, self.DXA + tid)
        _, i, j, b = act
        a, c = sorted((tmap[i], tmap[j]))
        return ("E", a, c, b - 1)

    def applicable_masks(self, s_atom, s_bond):
        present = s_atom >= 0
        free = int(len(s_atom) - present.sum())
        mx = np.repeat(present[:, None], self.DX_OUT, 1)
        if free < 1:
            mx[:, : self.DXA] = False
        for t, sz in enumerate(self.sizes_full):
            if sz > free:
                mx[:, self.DXA + t] = False
        pair = present[:, None] & present[None, :] & (s_bond == 0)
        me = np.repeat(np.triu(pair, 1)[:, :, None], self.DE_OUT, 2)
        return mx, me

    def decode(self, head, i, j, ch, s_atom, s_bond):
        if head == "E":
            s_bond[i, j] = s_bond[j, i] = ch + 1
            return True
        k = int((s_atom >= 0).sum())
        if ch < self.DXA:
            if k >= len(s_atom):
                return False
            typ, b = divmod(ch, N_BOND)
            s_atom[k] = typ
            s_bond[i, k] = s_bond[k, i] = b + 1
            return True
        tid = ch - self.DXA
        types, edges = self.parsed[tid]
        if k + len(types) > len(s_atom):
            return False
        for q, t in enumerate(types):
            s_atom[k + q] = t
        for a, b, o in edges:
            ia = i if a == -1 else k + a
            ib = i if b == -1 else k + b
            s_bond[ia, ib] = s_bond[ib, ia] = o
        return True


# ---------------------------------------------------------------- candidate mining (§4.4)
def mine_candidates(space, graphs, rng, n_mol=400):
    """Collect candidate compositions from the *current* decompositions: for every pair of actions where the
    second is applied at an atom the first created, the merged attachment pattern is one candidate template.
    Because the first action may itself be a composite, repeated rounds grow templates beyond pairs, which is
    how the library reaches sizes above two without ever enumerating them directly.

    Returns `(counts, first_channel)`. `first_channel[k]` is the node-head channel of a representative *first*
    action of candidate `k` -- the action whose created atom hosts the second. `dependence()` needs it to
    replay that first action against the model, which is what makes the Eq. 18 score candidate-specific
    rather than a single state-level number shared by every candidate."""
    cnt = Counter()
    first = {}
    for _ in range(n_mol):
        atom, bond = graphs[rng.randrange(len(graphs))]
        dec = space.decompose(atom, bond, rng)
        if dec is None:
            continue
        root, actions, prereq = dec
        made = {}  # action id -> (anchor, nodes it created)
        for aid, act in enumerate(actions):
            if act[0] == "atom":
                made[aid] = (act[1], [act[2]])
            elif act[0] == "comp":
                made[aid] = (act[1], list(act[3]))
        for aid, (anchor, nodes) in made.items():
            for bid, (anchor2, nodes2) in made.items():
                if bid == aid or anchor2 not in nodes:
                    continue
                merged = sorted(set(nodes) | set(nodes2))
                if len(merged) > space.max_size:
                    continue
                k = pattern_key(atom, bond, anchor, merged)
                if k not in space.tid:
                    cnt[k] += 1
                    if k not in first:
                        act = actions[aid]
                        first[k] = (act[3] * N_BOND + (act[4] - 1)) if act[0] == "atom" else (space.DXA + act[2])
    return cnt, first


def dependence(space, net, graphs, keys, first_ch, device, rng, rng_np, nmax, n_states=64):
    """Model-based dependence heuristic (Eq. 18): how much does executing the first action of a candidate
    change the model's predicted distribution over the action that follows it?

    For each candidate the *first* action is replayed against the model on a batch of sampled intermediate
    states, and the KL is taken between

      q  -- the node-head distribution at an atom the first action just created, i.e. where the second
            action of the candidate would be chosen, and
      p~ -- the mean node-head distribution over the atoms already present in the same state, i.e. what the
            model would predict at an arbitrary site of that state had the first action not been taken.

    The net emits unnormalized CTMC *rates* g (softplus), not logits, and the sampler fires an action with
    probability proportional to g over the APPLICABLE channels. Both distributions are therefore formed the
    way the sampler forms them -- mask by `masks_torch`, then divide by the row sum -- and not with a softmax
    over all channels, which would put mass on channels that can never fire.

    `p~` is a reference point, not a true "before" distribution: the second action's anchor does not exist
    until the first action is applied, so no exact pre-action distribution over it exists. A high score means
    the first action creates a site whose continuation the model considers far more determined than a typical
    site -- exactly the pair worth collapsing into one jump. This is a heuristic, as the proposal states, and
    `--discovery freq` / `random` exist to test whether it helps at all.
    """
    import torch
    from actions import masks_torch, sample_intermediate

    def node_dist(atoms, bonds, tt):
        """Per-atom distribution over node-head channels, normalized the way the sampler normalizes."""
        g = net(atoms, bonds, tt)[0].float()
        mx, _ = masks_torch(space, atoms, bonds)
        g = g * mx.float()
        return g / g.sum(-1, keepdim=True).clamp_min(1e-12)
    zero = {k: 0.0 for k in keys}
    states = []
    for _ in range(4 * n_states):
        if len(states) >= n_states:
            break
        atom, bond = graphs[rng.randrange(len(graphs))]
        r = sample_intermediate(space, atom, bond, rng.uniform(0.1, 0.9), nmax, rng, rng_np)
        if r is None:
            continue
        s_atom, s_bond = r[0].copy(), r[1].copy()
        present = int((s_atom >= 0).sum())
        if present >= 2 and present + space.max_size <= nmax:
            states.append((s_atom, s_bond, present))
    if not states:
        return zero
    S = len(states)
    base_a = np.stack([s[0] for s in states])
    base_b = np.stack([s[1] for s in states])
    pres = np.array([s[2] for s in states])
    was_training = net.training
    net.eval()
    out = {}
    try:
        with torch.no_grad():
            t = torch.full((S,), 0.5, device=device)
            p0 = node_dist(torch.from_numpy(base_a).to(device), torch.from_numpy(base_b).to(device), t)
            m = torch.from_numpy((np.arange(nmax)[None, :] < pres[:, None]).astype(np.float32)).to(device)
            pbar = (p0 * m[:, :, None]).sum(1) / m.sum(1)[:, None]
            pbar = pbar / pbar.sum(-1, keepdim=True).clamp_min(1e-12)
            logbar = pbar.clamp_min(1e-12).log()
            for k in keys:
                ch = first_ch.get(k)
                if ch is None:
                    out[k] = 0.0
                    continue
                a2, b2, rows = base_a.copy(), base_b.copy(), []
                for i in range(S):
                    aa, bb = base_a[i].copy(), base_b[i].copy()
                    if not space.decode("X", rng.randrange(int(pres[i])), -1, ch, aa, bb):
                        continue
                    nn = int((aa >= 0).sum())
                    if nn <= pres[i]:
                        continue
                    a2[len(rows)], b2[len(rows)] = aa, bb
                    rows.append((i, int(pres[i]), nn))
                if not rows:
                    out[k] = 0.0
                    continue
                n = len(rows)
                p1 = node_dist(torch.from_numpy(a2[:n]).to(device),
                               torch.from_numpy(b2[:n]).to(device), t[:n])
                tot = 0.0
                for j, (i, lo, hi) in enumerate(rows):
                    q = p1[j, lo:hi]
                    kl = (q * (q.clamp_min(1e-12).log() - logbar[i][None, :])).sum(-1)
                    tot += float(kl.max())
                out[k] = tot / n
    finally:
        net.train(was_training)
    return out


def grow_library(space, graphs, rng, rule, m, capacity, net=None, device=None, rng_np=None,
                 nmax=38, top_dep=32):
    """One growth round (§4.4, "Growth, pruning, and stabilization"): mine candidates, score them by the
    selected rule, add the top m, and keep the library within `capacity`. Returns a summary dict."""
    cnt, first_ch = mine_candidates(space, graphs, rng)
    if not cnt:
        return {"added": 0, "candidates": 0, "library": len(space.templates)}
    cands = [k for k, _ in cnt.most_common()]
    if rule == "random":
        rng.shuffle(cands)
        chosen = cands[:m]
    elif rule == "freq":
        chosen = cands[:m]
    elif rule == "freqdep":
        head = cands[:top_dep]
        dep = (dependence(space, net, graphs, head, first_ch, device, rng, rng_np, nmax)
               if net is not None else {k: 1.0 for k in head})
        chosen = sorted(head, key=lambda k: cnt[k] * max(dep.get(k, 0.0), 0.0), reverse=True)[:m]
        # Leverage of the dependence term: how much of the frequency-only selection does Score = Freq*Dep
        # actually change? Eq. 17 multiplies the two, so if Dep varies over a narrow range while Freq varies
        # over orders of magnitude, the product is frequency in disguise and ablation 2 has no power to
        # detect anything. Logging the overlap each round makes that measurable from the run itself rather
        # than inferred afterwards from the quality table.
        freq_overlap = len(set(chosen) & set(cands[:m])) / float(m) if m else None
    else:
        raise ValueError(rule)
    keys = list(space.templates)
    weights = dict(space.weights)
    for k in chosen:
        if k not in space.tid:
            keys.append(k)
            weights[k] = float(cnt[k])
    if len(keys) > capacity:  # prune the least-used composites; primitives are never pruned
        keys = sorted(keys, key=lambda k: -weights.get(k, 0.0))[:capacity]
        weights = {k: weights[k] for k in keys if k in weights}
    space.set_library(keys, weights)
    info = {"added": len(chosen), "candidates": len(cnt), "library": len(space.templates),
            "sizes": Counter(space.sizes)}
    if rule == "freqdep" and dep:
        v = sorted(dep.values())
        info["dep"] = {"min": round(v[0], 6), "med": round(v[len(v) // 2], 6), "max": round(v[-1], 6),
                       "ratio": round(v[-1] / v[0], 3) if v[0] > 0 else None}
        info["freq_overlap"] = freq_overlap
    return info


def library_overlap(space, frag_lib_path):
    """§6.4 interpretability check: how many discovered templates coincide with FragGrow's hand-designed
    ring systems. Compared on atom multiset plus bond count, since the two libraries canonicalize
    differently (FragGrow keys a bare induced subgraph; a CompoGrow template also carries its anchor bonds)."""
    try:
        lib = json.load(open(frag_lib_path))
    except Exception:
        return None
    def sig(types, edges):
        return (tuple(sorted(types)), len([e for e in edges if e[0] != -1]))
    frag = set()
    for k in lib["fragments"]:
        a, b = json.loads(k)
        frag.add(sig(a, [(x, y, o) for x, y, o in b]))
    mine = [sig(t, e) for t, e in space.parsed]
    hit = sum(1 for s in mine if s in frag)
    return {"templates": len(mine), "matching_fraggrow_ring_systems": hit,
            "fraction": hit / max(len(mine), 1), "fraggrow_library": len(frag)}
