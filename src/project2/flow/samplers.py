import torch
import torch.nn.functional as F


class Ancestral:
    def __init__(self, steps, eps, temperature=1.0):
        self.steps = steps
        self.eps = eps
        self.temperature = temperature

    @torch.no_grad()
    def __call__(self, model, x0, signal):
        B, L, K = x0.shape
        alph_size = K - 1
        seq_t = torch.argmax(x0, dim=-1)
        ts = torch.linspace(0, 1, self.steps + 1, device=x0.device)

        for i in range(len(ts) - 1):
            unmask_prob = (ts[i+1] - ts[i]) / (1 - ts[i])
            unmask = (torch.rand((B, L), device=x0.device) < unmask_prob) & (seq_t == alph_size)

            xt = F.one_hot(seq_t, num_classes=alph_size+1).float()
            logits = model(xt, signal=signal, t=ts[i].clamp(min=self.eps).expand(B))
            x0_pred = torch.distributions.Categorical(logits=logits / self.temperature).sample()  

            seq_t[unmask] = x0_pred[unmask]

        assert (seq_t != alph_size).all(), "mask tokens survived sampling"
        return seq_t



class LibraryAncestral:
    """Euler sampler for the library model.

    State:  token ids (B, L); mask_id (= K-1) marks blank positions.
    Model:  logits (B, L, P+1); class 0 = "nothing starts here", class s+1 = library slot s.

    Each step:
      1. a blank position jumps with probability h/(1-t) * (1 - q_null)
      2. a jumping position picks a piece that fits there
      3. proposals that overlap another proposal are dropped (they retry next step)
      4. the remaining pieces are written
    At the end, any position still blank is filled with a single token.

    The library comes from a bound method (`bind(method)`, done by PromoterModule): before
    each call the sampler checks method.compile() and reloads if the library has changed,
    so growth and checkpoint loading reach it without rebuilding the sampler.
    `from_clib` builds a fixed-library sampler instead.
    """

    def __init__(self, steps, eps=1e-4, temperature=1.0):
        self.steps, self.eps, self.temperature = steps, eps, temperature
        self.method = None
        self._clib = None
        self.stats = {}

    def bind(self, method):
        self.method, self._clib = method, None
        return self

    @classmethod
    def from_clib(cls, clib, num_slots, steps, eps=1e-4, temperature=1.0):
        sampler = cls(steps, eps, temperature)
        sampler._load(clib, num_slots)
        return sampler

    def _sync(self):
        """Reload if the bound method's library changed. compile() is cached per library
        version and reset by load_state_dict, so a new object means a new library."""
        if self.method is None:
            if self._clib is None:
                raise RuntimeError("LibraryAncestral has no library: call bind(method) or use from_clib")
            return
        clib = self.method.compile()
        if clib is not self._clib:
            self._load(clib, self.method.num_slots)

    def _load(self, clib, num_slots):
        # tokens[s, o] = token that slot s writes at offset o, or -1 if it does not cover o
        tokens = torch.full((num_slots, clib.W), -1, dtype=torch.long)
        for i in range(clib.n):
            tokens[int(clib.slot[i])] = torch.as_tensor(clib.vals[i])

        self.tokens = tokens
        self.covers = tokens >= 0                    # (P, W) offsets each slot writes
        self.in_use = self.covers.any(-1)            # (P,)  slot holds a library piece
        self.is_single = self.covers.sum(-1) == 1    # (P,)  single-token pieces
        self.W = clib.W
        self._clib = clib

    # ------------------------------------------------------------------ main loop
    @torch.no_grad()
    def __call__(self, model, x0, signal):
        B, L, K = x0.shape
        mask_id = K - 1
        device = x0.device
        self._sync()
        self._to(device)
        self.stats = dict(proposed=0, dropped=0, leftover=0)

        seq = x0.argmax(-1)
        ts = torch.linspace(0, 1, self.steps + 1, device=device)

        for i in range(self.steps):
            t, h = ts[i], ts[i + 1] - ts[i]
            blank = seq == mask_id

            logits = self._logits(model, seq, signal, t, mask_id)
            fits = self._fits(blank)
            piece_logits = logits[..., 1:].masked_fill(~fits, -1e9)

            # 1. which positions jump
            q_null = torch.cat([logits[..., :1], piece_logits], -1).softmax(-1)[..., 0]
            jump_prob = (h / (1 - t)).clamp(max=1.0) * (1 - q_null)
            jumps = blank & (torch.rand(B, L, device=device) < jump_prob)

            # 2. which piece each jumping position places (temperature only changes this choice)
            slot = torch.distributions.Categorical(logits=piece_logits / self.temperature).sample()

            # 3. drop overlapping proposals
            overlap = self._overlaps(jumps, slot)
            self.stats['proposed'] += int(jumps.sum())
            self.stats['dropped'] += int((jumps & overlap).sum())
            jumps &= ~overlap

            # 4. write
            self._place(seq, jumps, slot)

        # fill leftovers with single tokens (these can never overlap)
        blank = seq == mask_id
        self.stats['leftover'] = int(blank.sum())
        if blank.any():
            logits = self._logits(model, seq, signal, ts[-1], mask_id)
            fits = self._fits(blank) & self.is_single
            slot = torch.distributions.Categorical(logits=logits[..., 1:].masked_fill(~fits, -1e9) / self.temperature).sample()
            self._place(seq, blank, slot)

        assert (seq != mask_id).all(), "mask tokens survived sampling"
        return seq

    # ------------------------------------------------------------------ helpers
    def _logits(self, model, seq, signal, t, mask_id):
        xt = F.one_hot(seq, num_classes=mask_id + 1).float()
        t = t.clamp(self.eps, 1 - self.eps).expand(seq.shape[0])
        return model(xt, signal=signal, t=t).float()

    @staticmethod
    def _shift(x, o, fill):
        """Returns y with y[:, j] = x[:, j + o], padding past the end with `fill`."""
        pad = x.new_full((x.shape[0], o), fill)
        return torch.cat([x[:, o:], pad], dim=1)

    def _fits(self, blank):
        """(B, L) -> (B, L, P): slot s fits at j if every position it writes is blank and in bounds."""
        B, L = blank.shape
        fits = self.in_use.expand(B, L, -1).clone()
        for o in range(self.W):
            blank_at_o = self._shift(blank, o, False)               # is position j+o blank?
            fits &= ~self.covers[:, o] | blank_at_o[..., None]
        return fits

    def _overlaps(self, jumps, slot):
        """(B, L) -> (B, L): True where a proposal writes a position another proposal also writes."""
        B, L = jumps.shape
        writes = self.covers[slot] & jumps[..., None]                # (B, L, W): proposal at j writes j+o

        claims = torch.zeros(B, L, dtype=torch.long, device=jumps.device)   # proposals per position
        for o in range(self.W):
            claims[:, o:] += writes[:, :L - o, o].long()

        overlap = torch.zeros_like(jumps)
        for o in range(self.W):
            overlap |= writes[:, :, o] & (self._shift(claims, o, 0) > 1)
        return overlap

    def _place(self, seq, where, slot):
        """Writes the piece `slot[b, j]` starting at j for every (b, j) in `where`."""
        for o in range(self.W):
            b, j = (where & self.covers[slot][:, :, o]).nonzero(as_tuple=True)
            seq[b, j + o] = self.tokens[slot[b, j], o]

    def _to(self, device):
        if self.tokens.device != device:
            for name in ('tokens', 'covers', 'in_use', 'is_single'):
                setattr(self, name, getattr(self, name).to(device))