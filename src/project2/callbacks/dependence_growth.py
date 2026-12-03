"""Dependence-based library growth as a Lightning callback.

Every `every_n_epochs` epochs:
  1. measure, with the current model, how much placing one pending piece g changes the
     model's belief about another pending piece h (minus the part explained by segmentation)
  2. score candidate merges  g + h  ->  one gapped piece: the dependence summed over
     occurrences (aggregate='sum'), or averaged per occurrence (aggregate='mean')
  3. add the top candidates to free slots, initialise their output rows from a parent
  4. re-estimate all piece weights with a few EM iterations
  5. nothing else to rebuild: a bound LibraryAncestral reloads the library on its next call,
     and the dataloaders pick it up at the next epoch

CountGrowth is the control: the same probes, candidate pairs and schedule, ranked by how
often each merge occurs, with no model in the loop.

Requirements on your code:
  - pl_module.method is a DiscreteFlowLib, pl_module.model(xt, signal=..., t=...) -> logits
  - Trainer(reload_dataloaders_every_n_epochs=1), and the datamodule's *_dataloader()
    builds its datasets from pl_module.method.export_ds_info()
  - `heldout` / `em_data`: indexable datasets of dicts with 'x' (one-hot, L x A) and,
    for heldout, 'signal'. Your base dataset (before the library fields) works.
"""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import Callback

from project2.data.dna.tiling import CompiledLibrary, Lattice, _sample_written
from project2.flow.samplers import LibraryAncestral


# ======================================================================================
# Pure-numpy helpers (no model needed)
# ======================================================================================
def place(written, clib, j, p):
    """Copy of `written` with piece p written at start j."""
    w = written.copy()
    for o in range(clib.plen[p]):
        if clib.vals[p, o] >= 0:
            w[j + o] = True
    return w


def merge_key(clib, x, jg, pg, jh, ph):
    """Canonical tuple for the union of piece pg at jg and piece ph at jh (wildcards = -1)."""
    pos = {}
    for j, p in ((jg, pg), (jh, ph)):
        for o in range(clib.plen[p]):
            if clib.vals[p, o] >= 0:
                pos[j + o] = int(x[j + o])
    lo, hi = min(pos), max(pos)
    return tuple(pos.get(k, -1) for k in range(lo, hi + 1)), lo


def select_merges(scores, counts, library, n_add, min_count, max_width, gap_penalty, mean=False):
    """Top-n_add candidates by summed score (or mean score per occurrence), with a per-gap penalty."""
    ranked = []
    for key, s in scores.items():
        if counts[key] < min_count or key in library or len(key) > max_width:
            continue
        if mean:
            s = s / counts[key]
        ranked.append((s * gap_penalty ** key.count(-1), key))
    ranked.sort(reverse=True)
    return [(key, s) for s, key in ranked[:n_add] if s > 0]


def reestimate_weights(library, slots, vocab_size, sequences, iters=3, smoothing=1e-3):
    """Unigram EM: w(f) proportional to expected use counts under p(z | s_F), at temperature 1."""
    lib = dict(library)
    for _ in range(iters):
        clib = CompiledLibrary(lib, 1.0, vocab_size, slots=slots)
        totals = np.zeros(clib.n)
        for x in sequences:
            totals += Lattice(x, clib).piece_counts(clib)
        totals = totals / totals.sum() + smoothing   # smoothing keeps every piece usable
        totals /= totals.sum()
        lib = {piece: float(c) for piece, c in zip(clib.pieces, totals)}
    return lib


# ======================================================================================
# Callback
# ======================================================================================
class DependenceGrowth(Callback):
    def __init__(self, heldout, em_data, every_n_epochs, n_add, start_epoch=5,
                 n_seqs=1000, anchors_per_seq=8, batch_size=64,
                 max_width=8, min_count=20, gap_penalty=0.7,
                 em_iters=3, em_seqs=5000, max_phases=None, seed=0, aggregate='sum'):
        """aggregate: 'sum' ranks merges by total dependence over occurrences, which favours
        frequent merges; 'mean' ranks by dependence per occurrence, so rare but strongly
        dependent merges can win (min_count then sets how noisy a mean is allowed to be)."""
        if aggregate not in ('sum', 'mean'):
            raise ValueError(f"aggregate must be 'sum' or 'mean', got {aggregate!r}")
        self.aggregate = aggregate
        self.start_epoch = start_epoch
        self.heldout, self.em_data = heldout, em_data
        self.every_n_epochs, self.n_add = every_n_epochs, n_add
        self.n_seqs, self.anchors_per_seq, self.batch_size = n_seqs, anchors_per_seq, batch_size
        self.max_width, self.min_count, self.gap_penalty = max_width, min_count, gap_penalty
        self.em_iters, self.em_seqs = em_iters, em_seqs
        self.max_phases, self.seed = max_phases, seed
        self.phase = 0
        self.history = []

    # ---------------------------------------------------------------- trigger
    def on_fit_start(self, trainer, pl_module):
        if not trainer.reload_dataloaders_every_n_epochs:
            warnings.warn("DependenceGrowth needs Trainer(reload_dataloaders_every_n_epochs=1), "
                          "otherwise the dataloaders keep the old library after growing.")

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.current_epoch + 1 < self.start_epoch:
            return
        if (trainer.current_epoch + 1) % self.every_n_epochs:
            return
        if self.max_phases is not None and self.phase >= self.max_phases:
            return
        if trainer.world_size > 1:
            raise NotImplementedError("run growth on one process, or broadcast the new library")
        self.grow(pl_module, trainer.optimizers)

    # ---------------------------------------------------------------- one growth step
    def grow(self, pl_module, optimizers=()):
        method = pl_module.method
        free = method.free_slots()
        if not free:
            return
        rng = np.random.default_rng(self.seed + self.phase)
        clib = method.compile()

        scores, counts, parents = self.measure(pl_module, clib, rng)
        chosen = select_merges(scores, counts, method.library, min(self.n_add, len(free)),
                               self.min_count, self.max_width, self.gap_penalty,
                               mean=self.aggregate == 'mean')
        if not chosen:
            return

        # temporary weights (EM fixes them) and the parent each new row is copied from
        pieces, weights, parent_of = [], [], {}
        for key, _ in chosen:
            (first, second), _ = parents[key].most_common(1)[0]     # parent pieces, first = starts first
            pieces.append(key)
            weights.append(method.library[clib.pieces[first]] * method.library[clib.pieces[second]])
            parent_of[key] = clib.pieces[first]
        new_slots = method.add(pieces, weights)

        em_idx = rng.choice(len(self.em_data), size=min(self.em_seqs, len(self.em_data)), replace=False)
        seqs = [np.asarray(self.em_data[i]['x']).argmax(-1) for i in em_idx]
        method.set_weights(reestimate_weights(method.library, method.slots, method.vocab_size,
                                              seqs, iters=self.em_iters))

        # head rows are initialised after EM so the logit offset uses the final weights:
        # the prior scores a piece by log(w) / temperature, so child - parent = this offset
        lib = method.library
        new_rows = {}
        for key, slot in new_slots.items():
            parent = parent_of[key]
            offset = (np.log(lib[key]) - np.log(lib[parent])) / method.temperature
            new_rows[slot] = (method.slots[parent], float(offset))
        self.init_rows(pl_module, new_rows, optimizers)

        self.phase += 1
        self.history.append([(k, float(s), int(counts[k])) for k, s in chosen])
        pl_module.log('growth/library_size', float(len(method.library)))
        pl_module.log('growth/phase', float(self.phase))
        print(f"[growth] {type(self).__name__} ({self.aggregate}) phase {self.phase}: "
              f"added {len(chosen)} pieces, library {len(method.library)}")
        for k, s in chosen[:10]:
            print(f"    {k}  score={s:.2f}  count={counts[k]}")

    # ---------------------------------------------------------------- dependence measurement
    def measure(self, pl_module, clib, rng):
        """Returns scores, counts, parents over candidate merges (see tally)."""
        P = pl_module.method.num_slots
        jobs, states = self.sample_probes(pl_module.method, clib, rng, with_states=True)
        logq = self.model_logprobs(pl_module, clib, states)

        def dependence(job, a, jh, sh):
            """How much placing anchor a moved the model's log q of piece sh at jh,
            minus the move the segmentation alone explains (the oracle targets pi)."""
            base, pert, pi = logq[job['first_state']], logq[job['first_state'] + a], job['pis']
            d_model = pert[jh, sh + 1] - base[jh, sh + 1]
            d_oracle = np.log(pi[a].get(jh * P + sh, 1e-12)) - np.log(pi[0].get(jh * P + sh, 1e-12))
            return max(d_model - d_oracle, 0.0)

        return self.tally(clib, jobs, dependence)

    def sample_probes(self, method, clib, rng, with_states=True):
        """One job per probe sequence: a segmentation z ~ p(z | s_F), a noise level t,
        the pieces of z still pending at t, and up to anchors_per_seq of them as anchors.
        with_states also builds what the model pass needs: the base state plus one state
        per placed anchor, and the oracle targets of each. The random draws are the same
        either way, so CountGrowth sees exactly the candidates DependenceGrowth would."""
        eps, P = method.eps, method.num_slots
        jobs, states = [], []      # states: (x, written, t, signal)
        idx = rng.choice(len(self.heldout), size=min(self.n_seqs, len(self.heldout)), replace=False)
        for i in idx:
            item = self.heldout[i]
            x = np.asarray(item['x']).argmax(-1)
            lat = Lattice(x, clib)
            z = lat.sample_prior(rng)                                   # z ~ p(z | s_F)
            t = float(np.clip(rng.random(), eps, 1 - eps))
            written = _sample_written(z, clib.vals, clib.plen, t, rng.random(lat.L))  # s_t ~ p_t(. | z)
            pending = [int(j) for j in np.flatnonzero(z >= 0) if not written[j]]
            if len(pending) < 2:
                continue
            anchors = rng.choice(pending, size=min(self.anchors_per_seq, len(pending)), replace=False)
            job = dict(x=x, z=z, pending=pending, anchors=[int(a) for a in anchors])
            if with_states:
                variants = [written] + [place(written, clib, int(j), int(z[j])) for j in anchors]
                pis = []                                                # per variant: {j * P + slot: pi}
                for w in variants:
                    tj, tslot, tv = lat.rb_targets(w, t, clib)
                    pis.append(dict(zip((tj * P + tslot).tolist(), tv.tolist())))
                job.update(pis=pis, first_state=len(states))
                states.extend((x, w, t, item['signal']) for w in variants)
            jobs.append(job)
        return jobs, states

    @torch.no_grad()
    def model_logprobs(self, pl_module, clib, states):
        """Model log-probabilities (L, P+1) for every state, masked as at sampling time."""
        method, model, device = pl_module.method, pl_module.model, pl_module.device
        A = method.vocab_size
        fitter = LibraryAncestral.from_clib(clib, method.num_slots, steps=1)   # reused for its _fits mask
        fitter._to(device)
        logq = []
        for b0 in range(0, len(states), self.batch_size):
            chunk = states[b0:b0 + self.batch_size]
            x = torch.as_tensor(np.stack([s[0] for s in chunk]), device=device)
            written = torch.as_tensor(np.stack([s[1] for s in chunk]), device=device)
            t = torch.tensor([s[2] for s in chunk], dtype=torch.float32, device=device)
            signal = torch.stack([torch.as_tensor(s[3]) for s in chunk]).to(device)

            seq_t = torch.where(written, x, A)
            xt = F.one_hot(seq_t, A + 1).float()
            was_training = model.training
            model.eval()
            logits = model(xt, signal=signal, t=t).float()
            model.train(was_training)

            fits = fitter._fits(~written)
            piece_logits = logits[..., 1:].masked_fill(~fits, -1e9)
            lp = torch.cat([logits[..., :1], piece_logits], -1).log_softmax(-1).cpu().numpy()
            logq.extend(lp)
        return logq

    def tally(self, clib, jobs, weight):
        """Accumulates weight(job, anchor index, jh, slot of h) over every anchor g / pending h
        pair whose merge fits in max_width. Returns
          scores[key]  summed weight,  counts[key]  occurrences,
          parents[key] Counter of (first piece, second piece) that formed it."""
        # Pieces never start or end on a wildcard, so a merge spans at least |jh - jg| + 1
        # positions: only pending pieces within max_width - 1 of the anchor can qualify.
        # `pending` is sorted, so that window is found by bisection.
        reach = self.max_width - 1
        scores, counts, parents = defaultdict(float), defaultdict(int), defaultdict(Counter)
        for job in jobs:
            x, z, pending = job['x'], job['z'], job['pending']
            for a, jg in enumerate(job['anchors'], start=1):
                pg = int(z[jg])
                for jh in pending[bisect_left(pending, jg - reach):bisect_right(pending, jg + reach)]:
                    if jh == jg:
                        continue
                    ph = int(z[jh])
                    key, start = merge_key(clib, x, jg, pg, jh, ph)
                    if len(key) > self.max_width:
                        continue
                    scores[key] += weight(job, a, jh, int(clib.slot[ph]))
                    counts[key] += 1
                    first, second = (pg, ph) if start == jg else (ph, pg)
                    parents[key][(first, second)] += 1
        return scores, counts, parents

    # ---------------------------------------------------------------- model / sampler updates
    def find_head(self, pl_module):
        P1 = pl_module.method.num_slots + 1
        heads = [m for m in pl_module.model.modules()
                 if (isinstance(m, torch.nn.Linear) and m.out_features == P1)
                 or (isinstance(m, torch.nn.Conv1d) and m.out_channels == P1)]
        return heads[-1] if heads else None

    @torch.no_grad()
    def init_rows(self, pl_module, new_rows, optimizers=()):
        head = self.find_head(pl_module)
        if head is None:
            warnings.warn("no Linear/Conv1d layer with num_slots+1 outputs found; new rows not initialised")
            return
        device = head.weight.device
        dst = torch.tensor([slot + 1 for slot in new_rows], device=device)
        src = torch.tensor([parent + 1 for parent, _ in new_rows.values()], device=device)

        for param in (head.weight, head.bias):
            if param is None:
                continue
            param[dst] = param[src]
            for opt in optimizers:
                for value in opt.state.get(param, {}).values():
                    if torch.is_tensor(value) and value.shape == param.shape:   # skips Adam's scalar 'step'
                        value[dst] = value[src]

        if head.bias is not None:
            head.bias[dst] += torch.tensor([o for _, o in new_rows.values()],
                                           dtype=head.bias.dtype, device=device)
        else:
            warnings.warn("output head has no bias; new rows copied without the weight offset")

    # ---------------------------------------------------------------- checkpointing
    def state_dict(self):
        return dict(phase=self.phase, history=self.history)

    def load_state_dict(self, state):
        self.phase, self.history = state['phase'], state['history']


class CountGrowth(DependenceGrowth):
    """Control for DependenceGrowth: identical probes, candidate pairs, schedule, EM and head
    initialisation, but each merge is ranked by how often it occurs. No model pass, so a
    phase costs only the probe sampling and EM. batch_size is accepted and ignored."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.aggregate != 'sum':
            raise ValueError("CountGrowth ranks by count; aggregate='mean' would score every merge 1")

    def measure(self, pl_module, clib, rng):
        jobs, _ = self.sample_probes(pl_module.method, clib, rng, with_states=False)
        return self.tally(clib, jobs, lambda job, a, jh, sh: 1.0)
