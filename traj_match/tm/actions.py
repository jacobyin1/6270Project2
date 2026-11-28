"""Trajectory-matching action spaces for molecular graphs (Traj_Match reimplementation of TM baselines).

All three action spaces are expressed in one way:
  - A target molecule x1 plus a coupled source x0 give a set of actions with prerequisites, which form a DAG.
  - Conditional path ("uniform-frontier counting process"): each of the M actions fires once.
    - The number fired by time t is K_t ~ Binomial(M, kappa(t)), with pure-birth rate (M-k)*lambda(t),
      where lambda = kappa'/(1-kappa).
    - Each jump picks uniformly among the frontier F(s), the remaining actions whose prerequisites are done.
  - This satisfies the master equation, and all M actions have fired at t=1 (the frontier is nonempty while actions remain).
  - Conditional rate: v_t(s,a|tau) = lambda(t) * (M-k)/|F(s)| for a in F(s), else 0.
  - The rate network outputs g(s,a,t) >= 0 with u = lambda(t)*g. Dividing loss (8) by lambda gives
      L = sum_{a in A(s)} g(a) - sum_{a in F(s)} c * log g(a),   c = (M-k)/|F(s)|.
    The per-(s,t) minimizer is the posterior-average rate (6).

State representation (dense, fixed max size NMAX):
  - atom[NMAX] int: atom type, or -1 if the atom is absent.
  - bond[NMAX,NMAX] int: 0 none, 1 single, 2 double, 3 triple.
Generated atoms are appended at the next free index.

Action encodings (indices into the network's output heads):
  - node head [NMAX, DX_OUT]
  - edge head [NMAX, NMAX, DE_OUT] (symmetric; only i<j is used)
"""
import random
from collections import deque

import numpy as np

N_ATOM = 9  # C N O F P S Cl Br I (DeFoG ZINC, no H)
N_BOND = 3  # single double triple


# ---------------------------------------------------------------- utilities
def bfs_tree(adj, root, rng):
    """Random BFS spanning tree. Returns (parent dict, order list). adj: list of neighbor lists."""
    parent = {root: None}
    order = [root]
    q = deque([root])
    while q:
        u = q.popleft()
        nb = list(adj[u])
        rng.shuffle(nb)
        for v in nb:
            if v not in parent:
                parent[v] = u
                order.append(v)
                q.append(v)
    return parent, order


def adj_list(bond):
    n = bond.shape[0]
    return [list(np.nonzero(bond[i])[0]) for i in range(n)]


# ---------------------------------------------------------------- AtomGrow
class AtomGrow:
    """Source: one seed atom, whose type is that of a uniformly chosen target atom. Actions:
      - AddAtom(i, v, b): append a new atom of type v, bonded to existing atom i with bond b.
        Node head [i, v*3 + (b-1)].
      - AddBond(i, j, b): ring closure between existing, non-adjacent atoms i, j.
        Edge head [i, j, b-1].
    """
    name = "atomgrow"
    DX_OUT = N_ATOM * N_BOND
    DE_OUT = N_BOND

    def decompose(self, atom, bond, rng):
        """atom[n], bond[n,n] for the target (n atoms, all present).
        Returns (src_atom, actions, prereqs, relabel):
          - actions: tuples in *state* index space;
          - prereqs: list of sets of action ids;
          - relabel: maps target index -> state index (the build order)."""
        n = len(atom)
        root = rng.randrange(n)
        parent, order = bfs_tree(adj_list(bond), root, rng)
        if len(order) != n:  # disconnected target: not representable
            return None
        # State index assigned when the atom is *created*. With a uniform frontier the creation order is random,
        # so state indices are assigned at execution time. Actions are kept in target space and mapped on apply.
        actions, prereq = [], []
        creator = {root: None}  # target atom -> id of the action creating it
        for v in order[1:]:
            u = parent[v]
            aid = len(actions)
            actions.append(("atom", u, v, int(atom[v]), int(bond[u, v])))
            prereq.append(set() if creator[u] is None else {creator[u]})
            creator[v] = aid
        tree = {(min(v, parent[v]), max(v, parent[v])) for v in order[1:]}
        for i in range(n):
            for j in range(i + 1, n):
                if bond[i, j] and (i, j) not in tree:
                    req = {creator[x] for x in (i, j) if creator[x] is not None}
                    actions.append(("bond", i, j, int(bond[i, j])))
                    prereq.append(req)
        return root, actions, prereq

    # ---- state machinery (target-index -> state-index map kept per trajectory)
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
        else:
            _, i, j, b = act
            a, c = tmap[i], tmap[j]
            s_bond[a, c] = s_bond[c, a] = b

    def head_index(self, act, tmap):
        """(head, i, j, channel) of an action in the current state."""
        if act[0] == "atom":
            _, u, v, typ, b = act
            return ("X", tmap[u], -1, typ * N_BOND + (b - 1))
        _, i, j, b = act
        a, c = sorted((tmap[i], tmap[j]))
        return ("E", a, c, b - 1)

    def applicable_masks(self, s_atom, s_bond):
        """Boolean masks [NMAX, DX_OUT] and [NMAX, NMAX, DE_OUT] of applicable actions."""
        present = s_atom >= 0
        mx = np.repeat(present[:, None], self.DX_OUT, 1)
        pair = present[:, None] & present[None, :] & (s_bond == 0)
        pair = np.triu(pair, 1)
        me = np.repeat(pair[:, :, None], self.DE_OUT, 2)
        return mx, me

    def decode(self, head, i, j, ch, s_atom, s_bond):
        """Execute a sampled head entry on the state (sampling time). Returns False if illegal."""
        if head == "X":
            k = int((s_atom >= 0).sum())
            if k >= len(s_atom):
                return False
            typ, b = divmod(ch, N_BOND)
            s_atom[k] = typ
            s_bond[i, k] = s_bond[k, i] = b + 1
        else:
            s_bond[i, j] = s_bond[j, i] = ch + 1
        return True


# ---------------------------------------------------------------- BondEdit (factorized, DeFoG-like)
class BondEdit:
    """Atoms fixed by the coupling. Source: the same atom count as the target,
    atom types iid from the marginal, and each pair's bond type iid from the marginal edge-type distribution.
    The coupling uses an identity atom map. Actions:
      - SetAtom(i, v), node head [i, v];
      - SetBond(i, j, b), b in {0: none, 1, 2, 3}, edge head [i, j, b].
    There are no prerequisites (a factorized flow).
    """
    name = "bondedit"
    DX_OUT = N_ATOM
    DE_OUT = N_BOND + 1

    def __init__(self, atom_marg, edge_marg):
        self.atom_marg = np.asarray(atom_marg, float)
        self.edge_marg = np.asarray(edge_marg, float)  # [4] over {none, s, d, t}

    def sample_source(self, n, rng_np):
        a = rng_np.choice(N_ATOM, size=n, p=self.atom_marg)
        e = np.triu(rng_np.choice(N_BOND + 1, size=(n, n), p=self.edge_marg), 1)
        return a, e + e.T

    def decompose(self, atom, bond, rng, rng_np):
        n = len(atom)
        a0, e0 = self.sample_source(n, rng_np)
        actions = [("satom", i, int(atom[i])) for i in range(n) if a0[i] != atom[i]]
        actions += [("sbond", i, j, int(bond[i, j])) for i in range(n) for j in range(i + 1, n) if e0[i, j] != bond[i, j]]
        return (a0, e0), actions, [set() for _ in actions]

    def init_state(self, src, nmax):
        a0, e0 = src
        n = len(a0)
        s_atom = -np.ones(nmax, np.int64)
        s_bond = np.zeros((nmax, nmax), np.int64)
        s_atom[:n] = a0
        s_bond[:n, :n] = e0
        return s_atom, s_bond, None

    def apply(self, act, s_atom, s_bond, tmap):
        if act[0] == "satom":
            s_atom[act[1]] = act[2]
        else:
            _, i, j, b = act
            s_bond[i, j] = s_bond[j, i] = b

    def head_index(self, act, tmap):
        if act[0] == "satom":
            return ("X", act[1], -1, act[2])
        return ("E", act[1], act[2], act[3])

    def applicable_masks(self, s_atom, s_bond):
        present = s_atom >= 0
        mx = present[:, None] & (np.arange(N_ATOM)[None, :] != s_atom[:, None])
        pair = np.triu(present[:, None] & present[None, :], 1)
        me = pair[:, :, None] & (np.arange(N_BOND + 1)[None, None, :] != s_bond[:, :, None])
        return mx, me

    def decode(self, head, i, j, ch, s_atom, s_bond):
        if head == "X":
            s_atom[i] = ch
        else:
            s_bond[i, j] = s_bond[j, i] = ch
        return True


# ---------------------------------------------------------------- conditional path sampling
def frontier(prereq, done):
    return [a for a in range(len(prereq)) if a not in done and prereq[a] <= done]


def sample_intermediate(space, atom, bond, t, nmax, rng, rng_np):
    """Sample s_t ~ p_t(s | tau) with tau ~ q(tau | x0, x1).
    Returns the state plus the frontier's head targets and weight c, or None if the target is not representable."""
    ctx = None
    if space.name == "bondedit":
        src, actions, prereq = space.decompose(atom, bond, rng, rng_np)
        s_atom, s_bond, tmap = space.init_state(src, nmax)
    elif space.name == "fraggrow":
        dec = space.decompose(atom, bond, rng)
        if dec is None:
            return None  # ring system outside the library, or a spiro junction
        actions, prereq = dec[1], dec[2]
        s_atom, s_bond, tmap = space.init_state(atom, bond, dec, nmax)
        ctx = (atom, bond, dec[3], dec[4])
    else:
        dec = space.decompose(atom, bond, rng)
        if dec is None:
            return None
        root, actions, prereq = dec[0], dec[1], dec[2]
        s_atom, s_bond, tmap = space.init_state(atom, root, nmax)
    M = len(actions)
    if M == 0:
        return None
    k = int(rng_np.binomial(M, t))
    done = set()
    for _ in range(k):
        F = frontier(prereq, done)
        a = rng.choice(F)
        if ctx is None:
            space.apply(actions[a], s_atom, s_bond, tmap)
        else:
            space.apply(actions[a], s_atom, s_bond, tmap, ctx)
        done.add(a)
    F = frontier(prereq, done)
    c = (M - k) / len(F) if F else 0.0
    targets = [space.head_index(actions[a], tmap) for a in F]
    return s_atom, s_bond, targets, c, M, k


# ---------------------------------------------------------------- vectorized masks (GPU)
def masks_torch(space, atoms, bonds):
    """Applicable-action masks for a whole batch on the GPU: [B,N,DX] and [B,N,N,DE].
    Mirrors each space's applicable_masks exactly, but vectorized (the per-sample numpy version was the
    sampling bottleneck: B*steps calls per run)."""
    import torch
    B, N = atoms.shape
    present = atoms >= 0
    pair = present[:, :, None] & present[:, None, :]
    triu = torch.triu(torch.ones(N, N, dtype=torch.bool, device=atoms.device), 1)
    if space.name == "bondedit":
        mx = present[:, :, None] & (torch.arange(space.DX_OUT, device=atoms.device)[None, None, :] != atoms[:, :, None])
        me = (pair & triu)[:, :, :, None] & (torch.arange(space.DE_OUT, device=atoms.device)[None, None, None, :] != bonds[:, :, :, None])
        return mx, me
    me = (pair & triu & (bonds == 0))[:, :, :, None].expand(B, N, N, space.DE_OUT)
    mx = present[:, :, None].expand(B, N, space.DX_OUT).clone()
    free = N - present.sum(1)  # [B]
    if space.name == "atomgrow":
        mx[free < 1] = False
        return mx, me
    if space.name == "compogrow":
        # AddAtom needs 1 free slot; template t needs size[t] free slots. Library changes between growth
        # rounds, so the cached size tensor is invalidated by CompoGrow.set_library.
        mx[free < 1, :, : space.DXA] = False
        sizes = getattr(space, "_sizes_t", None)
        if sizes is None or sizes.device != atoms.device:
            sizes = torch.as_tensor(space.sizes_full, device=atoms.device, dtype=torch.long)
            space._sizes_t = sizes
        allow = torch.cat([torch.ones(B, space.DXA, dtype=torch.bool, device=atoms.device),
                           sizes[None, :] <= free[:, None]], 1)
        mx &= allow[:, None, :]
        mx &= present[:, :, None]
        return mx, me
    # fraggrow: AddAtom needs 1 free slot; each fragment variant needs len(fragment) free slots
    mx[free < 1, :, : space.DXA] = False
    sizes = getattr(space, "_var_sizes_t", None)
    if sizes is None or sizes.device != atoms.device:
        import numpy as _np
        sizes = torch.as_tensor([len(space.frags[f][0]) for f, _ in space.variants], device=atoms.device)
        space._var_sizes_t = sizes
    fits = sizes[None, :] <= free[:, None]  # [B, n_var]
    bonded = fits[:, :, None].expand(-1, -1, N_BOND).reshape(B, -1)
    allow = torch.cat([torch.ones(B, space.DXA, dtype=torch.bool, device=atoms.device), bonded, fits], 1)
    mx &= allow[:, None, :]
    mx &= present[:, :, None]
    return mx, me
