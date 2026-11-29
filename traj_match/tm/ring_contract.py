"""Ring-contracted decomposition for CompoGrow (X7b). Additive: nothing here modifies compogrow.py.

WHY. §6x measured that no omega setting makes CompoGrow use ring templates: at the hard ceiling (every ring
at omega = 1, the same preference a primitive carries) rings reach 1.22% of actions against FragGrow's ~25%.
The cause is structural rather than a weighting. CompoGrow builds a random BFS tree over *atoms* and offers a
ring as one competing subtree explanation among several, so the decomposition distribution rarely selects it;
FragGrow contracts every ring system into a super-node *before* building its tree, which makes a ring the
only possible explanation of its atoms. This module gives CompoGrow the same property through the three
changes that produce it, and no others:

  1. ROOT OUTSIDE RINGS. `decompose` starts from one atom, and a ring containing that atom can never be a
     composite (`_subtrees` only yields sets whose every member's tree parent lies in the set or at the
     anchor). §6x measured this excluding 24% of ring systems. The root is therefore drawn from the atoms in
     no ring system, falling back to any atom when a molecule has none.
  2. SINGLE ENTRY PER RING. A ring reached from two different outside atoms has members whose tree parent
     lies outside, which again makes the whole-ring set unenumerable. The BFS here refuses to enter a ring
     system from outside once any of its atoms is already in the tree; the refused bond becomes an ordinary
     ring-closure primitive later, exactly as it would have. This is what contraction does to the tree.
  3. RING ACTIONS ARE MANDATORY, NOT OFFERED. When a full ring system's template is in the library and its
     atoms are all uncovered, it is taken. Several ring candidates at one anchor are still resolved by
     omega; the choice that is removed is ring-versus-not, which is the choice FragGrow does not have.

Everything else is the original algorithm, and deliberately so: `creator`, `covered`, `consumed`, `prereq`
and the trailing ring-closure pass are reused unchanged, since the training code depends on their exact
semantics and a silent divergence there would be invisible in the metrics.

RING DETECTION differs from FragGrow's and the difference is conservative. FragGrow uses rdkit SSSR plus a
merge of rings sharing more than one atom, which keeps spiro systems separate. Detecting that per
decomposition is far too slow for 3.5M decompositions, so ring systems here are 2-edge-connected components,
found by an iterative bridge search in O(V+E). Those merge a spiro pair into one component, which at
`max_size 6` is simply too large and is skipped, so the effect is fewer ring opportunities than FragGrow
has, never more. `ring_validate.py` measures the disagreement against the rdkit definition rather than
leaving it asserted.
"""
import itertools
import json

import numpy as np

from compogrow import _subtrees, canon_order, pattern_key


def ring_components(bond):
    """Ring systems as 2-edge-connected components with >= 3 atoms. Returns (ring_of, members).

    Iterative Tarjan bridge search, then connected components of the bridge-free graph.
    """
    n = bond.shape[0]
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if bond[i, j]:
                adj[i].append(j)
                adj[j].append(i)

    disc = [-1] * n
    low = [0] * n
    bridges = set()
    timer = 0
    for s in range(n):
        if disc[s] != -1:
            continue
        # stack frames: (node, parent, iterator index)
        stack = [(s, -1, 0)]
        disc[s] = low[s] = timer
        timer += 1
        while stack:
            u, p, k = stack[-1]
            if k < len(adj[u]):
                stack[-1] = (u, p, k + 1)
                v = adj[u][k]
                if v == p:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, u, 0))
                else:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
                        stack[-1] = (u, p, k + 1)
            else:
                stack.pop()
                if stack:
                    pu, pp, pk = stack[-1]
                    if low[u] < low[pu]:
                        low[pu] = low[u]
                        stack[-1] = (pu, pp, pk)
                    if low[u] > disc[pu]:
                        bridges.add((min(u, pu), max(u, pu)))

    ring_of = {}
    members = []
    seen = [False] * n
    for s in range(n):
        if seen[s]:
            continue
        comp = []
        q = [s]
        seen[s] = True
        while q:
            u = q.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v] and (min(u, v), max(u, v)) not in bridges:
                    seen[v] = True
                    q.append(v)
        if len(comp) >= 3:
            cid = len(members)
            members.append(frozenset(comp))
            for u in comp:
                ring_of[u] = cid
    return ring_of, members


def contracted_bfs(bond, root, rng, ring_of):
    """Random BFS tree that enters each ring system exactly once from outside -- the tree contraction
    induces, without building a contracted graph. Refused edges become ring closures downstream."""
    n = bond.shape[0]
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if bond[i, j]:
                adj[i].append(j)
                adj[j].append(i)
    parent = {root: None}
    order = [root]
    entered = set()
    if root in ring_of:
        entered.add(ring_of[root])
    q = [root]
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        nb = list(adj[u])
        rng.shuffle(nb)
        for v in nb:
            if v in parent:
                continue
            rv = ring_of.get(v)
            ru = ring_of.get(u)
            if rv is not None and rv != ru:
                if rv in entered:
                    continue  # already entered this ring system; keep the bond as a ring closure
                entered.add(rv)
            parent[v] = u
            order.append(v)
            q.append(v)
    return parent, order


def decompose_contracted(self, atom, bond, rng):
    """Drop-in replacement for CompoGrow.decompose. Same return contract: (root, actions, prereq)."""
    n = len(atom)
    ring_of, members = ring_components(bond)
    free = [i for i in range(n) if i not in ring_of]
    root = free[rng.randrange(len(free))] if free else rng.randrange(n)

    parent, order = contracted_bfs(bond, root, rng, ring_of)
    if len(order) != n:
        return None  # disconnected target
    tree_children = {}
    for v in order[1:]:
        tree_children.setdefault(parent[v], []).append(v)

    # ring systems whose template is in the library, keyed by the set of atoms, for the forcing rule
    ring_sets = {members[c] for c in range(len(members)) if len(members[c]) <= self.max_size}

    actions, prereq = [], []
    creator = {root: None}
    covered = set()
    consumed = set()

    for u in order:
        if u != root and u not in creator:
            continue
        while True:
            pending = [c for c in tree_children.get(u, ()) if c not in covered]
            if not pending:
                break
            cands, ring_cands = [], []
            for s in _subtrees(u, tree_children, covered, self.max_size):
                if len(s) == 1:
                    continue
                k = pattern_key(atom, bond, u, s)
                if k in self.tid:
                    row = (self._w(k), k, sorted(s))
                    cands.append(row)
                    if frozenset(s) in ring_sets:
                        ring_cands.append(row)
            cands += [(self._w(None), None, [c]) for c in pending]
            # the one change to selection: a whole ring system in the library is taken, not offered
            pool = ring_cands if ring_cands else cands
            tot = sum(c[0] for c in pool)
            r = rng.random() * tot
            acc = 0.0
            pick = pool[-1]
            for c in pool:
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
                if idx is None:
                    v = nodes[0]
                    actions.append(("atom", u, v, int(atom[v]), int(bond[u, v])))
                    consumed.add((min(u, v), max(u, v)))
                    nodes = [v]
                else:
                    actions.append(("comp", u, self.tid[key], tuple(idx)))
                    for x in idx:
                        if bond[u, x]:
                            consumed.add((min(u, x), max(u, x)))
                    for x, y in itertools.combinations(idx, 2):
                        if bond[x, y]:
                            consumed.add((min(x, y), max(x, y)))
            prereq.append(set() if creator[u] is None else {creator[u]})
            for x in nodes:
                covered.add(x)
                creator[x] = aid

    for i in range(n):
        for j in range(i + 1, n):
            if bond[i, j] and (i, j) not in consumed:
                req = {creator[x] for x in (i, j) if creator.get(x) is not None}
                actions.append(("bond", i, j, int(bond[i, j])))
                prereq.append(req)
    return root, actions, prereq


def patch():
    """Bind the contracted decomposer onto CompoGrow. Called by train_ring.py before train_tm.main()."""
    import compogrow
    compogrow.CompoGrow.decompose = decompose_contracted
    return "CompoGrow.decompose -> ring_contract.decompose_contracted"
