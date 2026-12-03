import numpy as np


class CompiledLibrary:
    def __init__(self, library, temperature, vocab_size, slots=None):
        """library: dict {piece tuple: weight}. slots: optional dict {piece: slot id} so that
        slot ids stay stable across growth/pruning. Defaults to dict order."""
        pieces = list(library.keys())
        self.pieces = pieces
        n = len(pieces)
        self.W = max(len(p) for p in pieces)
        self.vals = np.full((n, self.W), -1, np.int64)
        self.plen = np.zeros(n, np.int64)
        self.cover = np.zeros(n, np.int64)  # bit o set <=> offset o is a real (non-wildcard) position
        self.logw = np.zeros(n, np.float64)
        for i, p in enumerate(pieces):
            assert p[0] >= 0 and p[-1] >= 0, f"non-canonical piece {p}: strip outer wildcards"
            self.plen[i] = len(p)
            self.vals[i, : len(p)] = p
            self.cover[i] = sum(1 << o for o, c in enumerate(p) if c >= 0)
            self.logw[i] = np.log(library[p]) / temperature
        self.slot = (np.array([slots[p] for p in pieces], np.int64) if slots is not None
                     else np.arange(n, dtype=np.int64))
        # index pieces by their first token so each position only scans relevant pieces
        first = self.vals[:, 0]
        self.by_first = np.argsort(first, kind="stable").astype(np.int64)
        self.first_ptr = np.searchsorted(first[self.by_first],
                                         np.arange(vocab_size + 1)).astype(np.int64)
        self.n = n