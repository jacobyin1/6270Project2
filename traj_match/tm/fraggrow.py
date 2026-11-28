"""FragGrow action space: AtomGrow plus "attach a whole ring system" actions (TM paper Appendix E.2).

Library construction (as described in the paper):
  - take SSSR rings of each training molecule;
  - merge rings sharing more than one atom (fused systems) into one ring system;
  - a ring system becomes one atomic action.
A *variant* is (ring system, attachment orbit): the ring system plus which of its atoms carries the bond to the
already-built part. Variants are the action templates, so the head channel is variant_id * 3 + (bond_type - 1).
Spiro attachment (two ring systems sharing exactly one atom) is a separate variant kind, "fuse", with no new bond.

Decomposition:
  - contract every ring system of the target into a super-node;
  - build a random BFS tree over the contracted graph from a random seed node;
  - tree edges into a ring-system node become AddFragment, tree edges into a plain atom become AddAtom,
    and all remaining (non-tree) bonds become AddBond ring-closures.
A molecule is skipped (not representable) when one of its ring systems, or a required attachment orbit, is missing
from the library. The skipped fraction is reported as coverage, which the paper gives as 99% for ZINC.
"""
import json, os
from collections import Counter, deque

import numpy as np

from actions import N_ATOM, N_BOND, adj_list, bfs_tree

ATOM_SYM = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]


# ---------------------------------------------------------------- ring systems
def ring_systems(atom, bond):
    """Return a list of frozensets of atom indices, one per merged ring system."""
    import networkx as nx
    g = nx.Graph()
    g.add_nodes_from(range(len(atom)))
    g.add_edges_from([(i, j) for i in range(len(atom)) for j in range(i + 1, len(atom)) if bond[i, j]])
    rings = [set(c) for c in nx.minimum_cycle_basis(g)] if g.number_of_edges() else []
    merged = True
    while merged:  # merge rings sharing >1 atom (fused); spiro (1 shared atom) stays separate
        merged = False
        for a in range(len(rings)):
            for b in range(a + 1, len(rings)):
                if len(rings[a] & rings[b]) > 1:
                    rings[a] |= rings[b]
                    rings.pop(b)
                    merged = True
                    break
            if merged:
                break
    return [frozenset(r) for r in rings]


def canon_fragment(atom, bond, nodes):
    """Canonical key of an induced subgraph plus a canonical ordering of its atoms.
    rdkit canonical ranking gives a graph-canonical order, so the same ring system always yields the same key."""
    from rdkit import Chem
    nodes = sorted(nodes)
    loc = {n: k for k, n in enumerate(nodes)}
    m = Chem.RWMol()
    for n in nodes:
        m.AddAtom(Chem.Atom(ATOM_SYM[int(atom[n])]))
    bt = [None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE]
    for a in range(len(nodes)):
        for b in range(a + 1, len(nodes)):
            o = int(bond[nodes[a], nodes[b]])
            if o:
                m.AddBond(a, b, bt[o])
    mol = m.GetMol()
    # CanonicalRankAtoms needs ring info and valences; the fragment is a bare induced subgraph with
    # dangling valences, so sanitize only what the canonical ranking requires.
    try:
        mol.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(mol)
        order = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    except Exception:
        return None, None
    perm = np.argsort(order)  # canonical position -> local index
    key_atoms = [int(atom[nodes[p]]) for p in perm]
    key_bonds = []
    for a in range(len(perm)):
        for b in range(a + 1, len(perm)):
            o = int(bond[nodes[perm[a]], nodes[perm[b]]])
            if o:
                key_bonds.append((a, b, o))
    key = json.dumps([key_atoms, key_bonds])
    canon_pos = {nodes[p]: k for k, p in enumerate(perm)}  # target index -> canonical position
    return key, canon_pos


def build_library(graphs, cache_path, max_frags=300, min_count=5):
    """Count ring systems over the training graphs and keep the most frequent ones."""
    if os.path.exists(cache_path):
        return json.load(open(cache_path))
    cnt = Counter()
    for atom, bond in graphs:
        for rs in ring_systems(atom, bond):
            key, _ = canon_fragment(atom, bond, rs)
            if key:
                cnt[key] += 1
    keep = [k for k, c in cnt.most_common(max_frags) if c >= min_count]
    lib = {"fragments": keep, "counts": {k: cnt[k] for k in keep},
           "n_distinct_seen": len(cnt), "n_train": len(graphs), "max_frags": max_frags, "min_count": min_count}
    json.dump(lib, open(cache_path + ".tmp", "w"))
    os.replace(cache_path + ".tmp", cache_path)
    return lib


def base_library(graphs, cache_path):
    """Untruncated ring-system counts, so every vocabulary variant (E0) is a *filter* of one build
    instead of a separate pass over the training graphs."""
    return build_library(graphs, cache_path, max_frags=10 ** 9, min_count=1)


def filter_library(lib, max_frags=None, min_count=None, max_atoms=None, single_ring=False):
    """Derive a vocabulary variant from a base library.

    Order of operations matches build_library exactly -- take the first `max_frags` by frequency, *then*
    apply `min_count` -- so filter_library(base_library(...), 300, 5) reproduces the phase-1 default library
    fragment for fragment. The extra structural filters are applied last:
      max_atoms    keep only ring systems with at most this many atoms;
      single_ring  keep only simple cycles, dropping fused systems (a simple cycle has V == E).
    """
    counts = lib["counts"]
    cand = lib["fragments"][:max_frags] if max_frags is not None else list(lib["fragments"])
    keep = []
    for k in cand:
        if min_count is not None and counts[k] < min_count:
            continue
        if max_atoms is not None or single_ring:
            key_atoms, key_bonds = json.loads(k)
            if max_atoms is not None and len(key_atoms) > max_atoms:
                continue
            if single_ring and len(key_bonds) != len(key_atoms):
                continue
        keep.append(k)
    out = dict(lib)
    out["fragments"] = keep
    out["counts"] = {k: counts[k] for k in keep}
    out["filter"] = {"max_frags": max_frags, "min_count": min_count,
                     "max_atoms": max_atoms, "single_ring": single_ring}
    return out


class FragGrow:
    """Actions:
      - AddAtom(i, v, b): node head, channel v*3 + (b-1)                      [same as AtomGrow]
      - AddFragment(i, F, p, b): attach fragment F by a new bond of order b from built atom i
        to the fragment's canonical position p. Node head, channel DXA + variant(F,p)*3 + (b-1).
      - AddBond(i, j, b): ring closure, edge head channel b-1.
    Spiro attachment is expressed as AddFragment with b = 0 (shared atom); channel offset DXA + nvar*3 + variant.
    """
    name = "fraggrow"

    def __init__(self, lib):
        self.frags = [json.loads(k) for k in lib["fragments"]]
        self.key_to_id = {k: i for i, k in enumerate(lib["fragments"])}
        # variants: (fragment id, canonical attachment position)
        self.variants = [(f, p) for f, (ats, _) in enumerate(self.frags) for p in range(len(ats))]
        self.var_id = {v: i for i, v in enumerate(self.variants)}
        self.n_var = len(self.variants)
        self.DXA = N_ATOM * N_BOND                      # AddAtom channels
        self.DX_OUT = self.DXA + self.n_var * N_BOND + self.n_var  # + bonded attach + spiro attach
        self.DE_OUT = N_BOND

    # ---- decomposition
    def decompose(self, atom, bond, rng):
        n = len(atom)
        systems = ring_systems(atom, bond)
        keys, canon = [], []
        for rs in systems:
            k, cp = canon_fragment(atom, bond, rs)
            if k is None or k not in self.key_to_id:
                return None  # ring system not in library -> molecule not representable
            keys.append(k)
            canon.append(cp)
        owner = {}  # atom -> system index
        for si, rs in enumerate(systems):
            for a in rs:
                if a in owner:
                    return None  # spiro atom shared by two systems: handled as a separate variant, skipped here
                owner[a] = si
        # contracted graph: nodes are plain atoms and system ids (offset by n)
        def node_of(a):
            return n + owner[a] if a in owner else a
        nodes = sorted({node_of(a) for a in range(n)})
        cadj = {u: set() for u in nodes}
        intra = set()
        for i in range(n):
            for j in range(i + 1, n):
                if not bond[i, j]:
                    continue
                u, v = node_of(i), node_of(j)
                if u == v:
                    intra.add((i, j))
                else:
                    cadj[u].add(v)
                    cadj[v].add(u)
        idx = {u: k for k, u in enumerate(nodes)}
        adj = [sorted(idx[v] for v in cadj[u]) for u in nodes]
        root = rng.randrange(len(nodes))
        parent, order = bfs_tree(adj, root, rng)
        if len(order) != len(nodes):
            return None  # disconnected
        actions, prereq, creator = [], [], {}
        rootnode = nodes[root]
        creator[rootnode] = None
        tree_pairs = set()
        for vk in order[1:]:
            uk = parent[vk]
            u, v = nodes[uk], nodes[vk]
            # find the target bond realizing this contracted edge
            cand = [(i, j, int(bond[i, j])) for i in range(n) for j in range(n)
                    if bond[i, j] and node_of(i) == u and node_of(j) == v]
            i, j, b = cand[rng.randrange(len(cand))]
            tree_pairs.add((min(i, j), max(i, j)))
            aid = len(actions)
            if v >= n:  # v is a ring system
                si = v - n
                actions.append(("frag", i, j, self.key_to_id[keys[si]], canon[si][j], b, si))
            else:
                actions.append(("atom", i, j, int(atom[j]), b))
            prereq.append(set() if creator[u] is None else {creator[u]})
            creator[v] = aid
        for i in range(n):
            for j in range(i + 1, n):
                if bond[i, j] and (i, j) not in tree_pairs and (i, j) not in intra:
                    req = {creator[node_of(x)] for x in (i, j) if creator[node_of(x)] is not None}
                    actions.append(("bond", i, j, int(bond[i, j])))
                    prereq.append(req)
        return rootnode, actions, prereq, systems, canon, nodes, n

    # ---- state machinery
    def init_state(self, atom, bond, dec, nmax):
        rootnode, actions, prereq, systems, canon, nodes, n = dec
        s_atom = -np.ones(nmax, np.int64)
        s_bond = np.zeros((nmax, nmax), np.int64)
        tmap = {}
        if rootnode >= n:  # seed is a whole ring system
            rs = sorted(systems[rootnode - n])
            for k, a in enumerate(rs):
                s_atom[k] = atom[a]
                tmap[a] = k
            for a in rs:
                for b in rs:
                    if a < b and bond[a, b]:
                        s_bond[tmap[a], tmap[b]] = s_bond[tmap[b], tmap[a]] = bond[a, b]
        else:
            s_atom[0] = atom[rootnode]
            tmap[rootnode] = 0
        return s_atom, s_bond, tmap

    def apply(self, act, s_atom, s_bond, tmap, ctx=None):
        atom, bond, systems, canon = ctx
        if act[0] == "atom":
            _, i, j, typ, b = act
            k = int((s_atom >= 0).sum())
            s_atom[k] = typ
            s_bond[tmap[i], k] = s_bond[k, tmap[i]] = b
            tmap[j] = k
        elif act[0] == "frag":
            _, i, j, fid, pos, b, si = act
            rs = sorted(systems[si])
            base = int((s_atom >= 0).sum())
            for k, a in enumerate(rs):
                s_atom[base + k] = atom[a]
                tmap[a] = base + k
            for a in rs:
                for c in rs:
                    if a < c and bond[a, c]:
                        s_bond[tmap[a], tmap[c]] = s_bond[tmap[c], tmap[a]] = bond[a, c]
            s_bond[tmap[i], tmap[j]] = s_bond[tmap[j], tmap[i]] = b
        else:
            _, i, j, b = act
            s_bond[tmap[i], tmap[j]] = s_bond[tmap[j], tmap[i]] = b

    def head_index(self, act, tmap):
        if act[0] == "atom":
            _, i, j, typ, b = act
            return ("X", tmap[i], -1, typ * N_BOND + (b - 1))
        if act[0] == "frag":
            _, i, j, fid, pos, b, si = act
            v = self.var_id[(fid, pos)]
            return ("X", tmap[i], -1, self.DXA + v * N_BOND + (b - 1))
        _, i, j, b = act
        a, c = sorted((tmap[i], tmap[j]))
        return ("E", a, c, b - 1)

    def applicable_masks(self, s_atom, s_bond):
        present = s_atom >= 0
        free = len(s_atom) - int(present.sum())
        mx = np.repeat(present[:, None], self.DX_OUT, 1)
        if free < 1:
            mx[:, : self.DXA] = False
        for v, (f, _) in enumerate(self.variants):  # a fragment needs room for all of its atoms
            if len(self.frags[f][0]) > free:
                s = self.DXA + v * N_BOND
                mx[:, s: s + N_BOND] = False
                mx[:, self.DXA + self.n_var * N_BOND + v] = False
        pair = np.triu(present[:, None] & present[None, :] & (s_bond == 0), 1)
        me = np.repeat(pair[:, :, None], self.DE_OUT, 2)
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
        c = ch - self.DXA
        if c < self.n_var * N_BOND:
            v, b = divmod(c, N_BOND)
            b += 1
        else:
            v, b = c - self.n_var * N_BOND, 1
        fid, pos = self.variants[v]
        ats, bds = self.frags[fid]
        if k + len(ats) > len(s_atom):
            return False
        for q, t in enumerate(ats):
            s_atom[k + q] = t
        for (a, c2, o) in bds:
            s_bond[k + a, k + c2] = s_bond[k + c2, k + a] = o
        s_bond[i, k + pos] = s_bond[k + pos, i] = b
        return True
