import torch
import torch.nn.functional as F

from project2.flow.samplers import Ancestral


class DiscreteFlow:
    def __init__(self, eps=0.001):
        self.eps = eps

    def sample_path(self, seqs):
        B, L, alphabet_size = seqs.shape
        t = torch.rand((B,), device=seqs.device) * (1 - 2 * self.eps) + self.eps

        mask_prob = (1 - t)[:, None]
        mask_r = torch.rand((B, L), device=seqs.device)
        mask = mask_r < mask_prob

        xt = torch.where(mask, alphabet_size, torch.argmax(seqs, dim=-1))
        xt = F.one_hot(xt, num_classes=alphabet_size+1).float()
        return xt, t, mask

    def loss(self, logits, seqs, t, mask):
        ce = F.cross_entropy(logits.transpose(1, 2), seqs.argmax(-1), reduction='none')  # (B, L)
        weights = (1.0 / (1.0 - t))[:, None] * mask
        return (ce * weights).sum(-1).mean()
