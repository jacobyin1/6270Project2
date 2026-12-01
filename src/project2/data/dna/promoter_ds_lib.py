import random

import numpy as np
import torch
from torch.utils.data import default_collate

from project2.data.dna.promoter_dataset import PromoterDataset
from project2.data.dna.tiling import Lattice, _sample_written


class PromoterDatasetLib(PromoterDataset):
    def __init__(self, clibrary, eps, data_dir="data/promoter_design", seqlength=1024, split="train",
                 n_tsses=100000, rand_offset=0, mmap=True, version=0):
        super().__init__(data_dir, seqlength, split, n_tsses, rand_offset, mmap)
        self.clib = clibrary
        self.version = version
        self.eps = eps
    
    # def sample_tiling_gapped(self, seq_token):
    #     x = seq_token.tolist()
    #     L = len(x)
    #     S = 1 << (max(map(len, self.library)) - 1)
    #     inv_t = 1.0 / self.temperature

    #     def moves(j, mask):                      # yields (piece or None, next mask, weight)
    #         if mask & 1:
    #             yield -1, mask >> 1, 1.0
    #             return
    #         for piece_i, (piece, weight) in enumerate(self.library.items()):
    #             if j + len(piece) > L: continue
    #             if any(c >= 0 and x[j + o] != c for o, c in enumerate(piece)): continue
    #             if any(c >= 0 and mask & (1 << o) for o, c in enumerate(piece)): continue
    #             claim = 0
    #             for o, c in enumerate(piece):
    #                 if o >= 1 and c >= 0:
    #                     claim |= 1 << o
    #             yield piece_i, (mask | claim | 1) >> 1, weight ** inv_t

    #     # backward, rescaled per row to avoid underflow
    #     beta = [[0.0] * S for _ in range(L + 1)]
    #     beta[L][0] = 1.0
    #     for j in range(L - 1, -1, -1):
    #         row = [sum(wt * beta[j + 1][nm] for _, nm, wt in moves(j, mask)) for mask in range(S)]
    #         s = max(row)
    #         if s == 0.0:
    #             raise ValueError(f"no valid tiling from position {j}")
    #         beta[j] = [b / s for b in row]

    #     # forward sampling, keeping start positions
    #     z = np.full((L,), -1, dtype=np.int64)
    #     mask = 0
    #     for j in range(L):
    #         opts = list(moves(j, mask))
    #         piece_i, mask, _ = random.choices(opts, weights=[wt * beta[j + 1][nm] for _, nm, wt in opts])[0]
    #         z[j] = piece_i
    #     return z

    # def get_token_start(self, token_here):
    #     pieces = list(self.library.keys())
    #     token_start = np.full_like(token_here, -1)
    #     for ii, i in enumerate(token_here):
    #         if i == -1:
    #             continue
    #         for ji, j in enumerate(pieces[i]):
    #             if j == -1:
    #                 continue
    #             token_start[ii+ji] = ii
    #     return token_start

    def __getitem__(self, tssi):
        out = super().__getitem__(tssi)
        x = np.argmax(out['x'], axis=1)

        lat = Lattice(x, self.clib)
        z = lat.sample_prior(np.random)
        t = float(np.clip(np.random.random(), self.eps, 1.0 - self.eps))

        written = _sample_written(z, self.clib.vals, self.clib.plen, t, np.random.random(lat.L))
        tj, tslot, tv = lat.rb_targets(written, t, self.clib)
        z_slot = np.where(z >= 0, self.clib.slot[z], -1)
        return dict(**out, z_slot=z_slot, t=torch.tensor(t, dtype=torch.float32), written=written,
                    tgt_j=tj, tgt_slot=tslot, tgt_v=tv.astype(np.float32), version=self.version, seg_entropy=lat.segmentation_entropy())

    @staticmethod
    def collate_fn(items):
        SPARSE_KEYS = ('tgt_j', 'tgt_slot', 'tgt_v')

        out = default_collate([{k: v for k, v in it.items() if k not in SPARSE_KEYS} for it in items])
        out['tgt_b'] = torch.cat([torch.full((len(it['tgt_j']),), b, dtype=torch.long)
                                for b, it in enumerate(items)])
        for k in SPARSE_KEYS:
            out[k] = torch.cat([torch.as_tensor(it[k]) for it in items])
        return out
