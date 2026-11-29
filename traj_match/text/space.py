"""Insertion action spaces for sentences: TokenInsert, and template spaces (hand rules, mined, LLM rules).

The text port of `tm/actions.py` + `tm/compogrow.py`. A target sentence y = y_0..y_{n-1} (token ids) is built from
the empty sequence by insertion actions. A state is the set of target positions present so far, read in order.
Gaps: gap g sits after the g-th present token (gap 0 = before the first), so a state with m tokens has m+1 gaps.

TEMPLATES. One schema for every rule source -- hand-written, mined, or LLM-written -- so the three are compared on
identical machinery and the only variable is who wrote the list. A template is a tuple of PIECES, each piece a
tuple of token ids, with a HOLE between consecutive pieces:
    (( " once"," upon"," a"," time"),)     contiguous phrase, one piece
    ((" if",), (",",))                     frame: " if" HOLE "," -- the hole is filled by later actions
An occurrence of a template in y places its pieces contiguously, in order, with each hole holding 1..max_hole
tokens. A one-piece template is a phrase; a multi-piece template is a frame, which is what a tokenizer cannot
express (BPE only merges adjacent units).

ACTIONS (the `decompose` contract mirrors tm/compogrow.py: returns (actions, prereq)):
    ("tok", p)            insert y[p] alone
    ("tpl", tid, ps)      insert all tokens at positions ps (sorted) at once, into ONE gap
An action is insertable only if no already-present token lies strictly between min(ps) and max(ps); for a frame
this means every token inside its holes must come later. Hence the prerequisite DAG: frame -> each action with a
token inside one of its holes. Chosen occurrences must be laminar (disjoint, or nested entirely inside a single
hole of the other); crossing or straddling pairs could never both be inserted, and are refused at selection time.

SELECTION commits rather than offers. §6x/§6z: ring templates offered as one candidate among several were taken
0.76% of the time even at the weight ceiling, and only a decomposer that *committed* to them used them (10.4%). So
here every library occurrence found in y is taken unless it conflicts with one already taken; omega^(1/T) only
orders the conflicts. The rng draws the order, so a sentence has many decompositions, as in the molecule code.
"""
import random

EMPTY_HOLE_MIN = 1


class Template(object):
    __slots__ = ("pieces", "ntok", "weight", "src")

    def __init__(self, pieces, weight=1.0, src=""):
        self.pieces = tuple(tuple(int(t) for t in p) for p in pieces)
        assert self.pieces and all(len(p) > 0 for p in self.pieces), "empty template or piece"
        self.ntok = sum(len(p) for p in self.pieces)
        assert self.ntok >= 2, "a one-token template is just a token"
        self.weight = float(weight)
        self.src = src

    @property
    def is_frame(self):
        return len(self.pieces) > 1

    def key(self):
        return self.pieces


def _find_piece(y, piece, start):
    """All start indices >= start where `piece` occurs contiguously in y."""
    n, L = len(y), len(piece)
    out = []
    for i in range(start, n - L + 1):
        if y[i] == piece[0] and tuple(y[i:i + L]) == piece:
            out.append(i)
    return out


def occurrences(y, tpl, max_hole, cap=64):
    """Every occurrence of template `tpl` in y, as a sorted tuple of positions. Holes hold 1..max_hole tokens.
    `cap` bounds the enumeration per template per sentence; it is reported, never silently binding (see stats)."""
    out = []
    first = _find_piece(y, tpl.pieces[0], 0)

    def rec(k, pos_end, acc):
        if len(out) >= cap:
            return
        if k == len(tpl.pieces):
            out.append(tuple(acc))
            return
        piece = tpl.pieces[k]
        lo, hi = pos_end + EMPTY_HOLE_MIN, pos_end + max_hole
        for s in _find_piece(y, piece, lo):
            if s > hi:
                break
            rec(k + 1, s + len(piece), acc + list(range(s, s + len(piece))))

    for s in first:
        rec(1, s + len(tpl.pieces[0]), list(range(s, s + len(tpl.pieces[0]))))
    return out


def holes_of(ps):
    """The holes of an occurrence: maximal runs of positions strictly inside (min, max) not in ps."""
    S = set(ps)
    holes, cur = [], []
    for p in range(ps[0] + 1, ps[-1]):
        if p in S:
            if cur:
                holes.append((cur[0], cur[-1])); cur = []
        else:
            cur.append(p)
    if cur:
        holes.append((cur[0], cur[-1]))
    return holes


def _compatible(ps, taken_occ, used):
    """Laminar check of a new occurrence against those already taken."""
    if any(p in used for p in ps):
        return False
    lo, hi = ps[0], ps[-1]
    for qs in taken_occ:
        qlo, qhi = qs[0], qs[-1]
        if hi < qlo or qhi < lo:
            continue                                   # disjoint spans
        if qlo < lo and hi < qhi:                      # new inside q: must sit in ONE hole of q
            if not any(a <= lo and hi <= b for a, b in holes_of(qs)):
                return False
        elif lo < qlo and qhi < hi:                    # q inside new: q must sit in ONE hole of new
            if not any(a <= qlo and qhi <= b for a, b in holes_of(ps)):
                return False
        else:
            return False                               # crossing
    return True


class Space(object):
    """TokenInsert when the library is empty; a template space otherwise."""

    def __init__(self, vocab_size, library=(), max_len=64, max_hole=16, temperature=3.0, name=None):
        self.V = int(vocab_size)
        self.lib = list(library)
        self.max_len = int(max_len)
        self.max_hole = int(max_hole)
        self.temperature = float(temperature)
        self.name = name or ("tokeninsert" if not self.lib else "templates")
        self.n_channels = self.V + len(self.lib)
        self._wmax = max([t.weight for t in self.lib] + [1e-9])
        self.stats = {"occ_cap_hits": 0, "sentences": 0}
        # index templates by the first token of every piece: a template can only occur in y if all are present
        self._by_first = {}
        for tid, tpl in enumerate(self.lib):
            self._by_first.setdefault(tpl.pieces[0][0], []).append(tid)
        self._need = [set(p[0] for p in tpl.pieces) for tpl in self.lib]

    # ------------------------------------------------------------ decomposition
    def omega(self, tid):
        w = self.lib[tid].weight / self._wmax
        return max(w, 1e-9) ** (1.0 / max(self.temperature, 1e-6))

    def decompose(self, y, rng):
        """y: list of token ids. Returns (actions, prereq) with prereq[a] = set of action indices that must precede a."""
        self.stats["sentences"] += 1
        cands = []
        present = set(y)
        tids = sorted(t for f in present & set(self._by_first) for t in self._by_first[f] if self._need[t] <= present)
        for tid in tids:
            tpl = self.lib[tid]
            occ = occurrences(y, tpl, self.max_hole)
            if len(occ) >= 64:
                self.stats["occ_cap_hits"] += 1
            for ps in occ:
                cands.append((tid, ps))
        # omega-weighted random order without replacement (Efraimidis-Spirakis keys): conflicts resolved by order
        keyed = sorted(cands, key=lambda c: -(rng.random() ** (1.0 / self.omega(c[0]))))
        taken, used = [], set()
        for tid, ps in keyed:
            if _compatible(ps, [q for _, q in taken], used):
                taken.append((tid, ps)); used.update(ps)
        actions = [("tpl", tid, ps) for tid, ps in taken]
        actions += [("tok", p) for p in range(len(y)) if p not in used]
        # prerequisite DAG: a frame precedes every action with a token inside one of its holes
        span = [(a[2][0], a[2][-1]) if a[0] == "tpl" else (a[1], a[1]) for a in actions]
        prereq = [set() for _ in actions]
        for i, a in enumerate(actions):
            if a[0] != "tpl" or len(self.lib[a[1]].pieces) == 1:
                continue
            hs = holes_of(a[2])
            for j, (lo, hi) in enumerate(span):
                if j != i and any(h0 <= lo and hi <= h1 for h0, h1 in hs):
                    prereq[j].add(i)
        return actions, prereq

    # ------------------------------------------------------------ state and replay
    @staticmethod
    def positions(a):
        return a[2] if a[0] == "tpl" else (a[1],)

    def gap_of(self, a, present_sorted):
        """The gap an action inserts into, given the sorted list of present target positions.
        Raises if any present token lies inside the action's span (the action would straddle it)."""
        ps = self.positions(a)
        lo, hi = ps[0], ps[-1]
        g = 0
        for p in present_sorted:
            if p < lo:
                g += 1
            elif p <= hi:
                raise ValueError("action straddles a present token")
            else:
                break
        return g

    def channel(self, a, y):
        return y[a[1]] if a[0] == "tok" else self.V + a[1]

    def apply_channel(self, seq, gap, ch, holes_fill=None):
        """Sampling-time decode: insert channel `ch` into gap `gap` of token list `seq` (in place).
        A frame's holes are left empty; later insertions into the new gaps fill them."""
        if ch < self.V:
            seq.insert(gap, ch)
            return 1
        tpl = self.lib[ch - self.V]
        toks = [t for p in tpl.pieces for t in p]
        seq[gap:gap] = toks
        return len(toks)

    def frame_gap_offsets(self, ch):
        """For a frame, the offsets (within its inserted tokens) after which a hole gap opens."""
        tpl = self.lib[ch - self.V]
        offs, k = [], 0
        for p in tpl.pieces[:-1]:
            k += len(p); offs.append(k)
        return offs

    def ntok(self, ch):
        return 1 if ch < self.V else self.lib[ch - self.V].ntok
