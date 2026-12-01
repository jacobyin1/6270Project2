import torch
import torch.nn.functional as F

from project2.flow.samplers import Ancestral


class DiscreteFlow:
    def __init__(self, eps=0.001):
        self.eps = eps

    def sample_path(self, batch):
        seqs = batch['x']
        B, L, alphabet_size = seqs.shape
        t = torch.rand((B,), device=seqs.device) * (1 - 2 * self.eps) + self.eps

        mask_prob = (1 - t)[:, None]
        mask_r = torch.rand((B, L), device=seqs.device)
        mask = mask_r < mask_prob

        xt = torch.where(mask, alphabet_size, torch.argmax(seqs, dim=-1))
        xt = F.one_hot(xt, num_classes=alphabet_size+1).float()
        return xt, t, {"mask": mask}

    def loss(self, logits, batch, t, mask):
        seqs = batch['x']
        ce = F.cross_entropy(logits.transpose(1, 2), seqs.argmax(-1), reduction='none')  # (B, L)
        weights = (1.0 / (1.0 - t))[:, None] * mask
        return (ce * weights).mean()

    @torch.no_grad()
    def nelbo(self, logits, batch, t, mask):
        seqs = batch['x']
        A = seqs.shape[-1]
        logits = logits[..., :A]
        ce = F.cross_entropy(logits.transpose(1, 2), seqs.argmax(-1), reduction='none')
        return (ce * mask).sum(-1) / (1.0 - t)

    def export_ds_info(self):
        return dict()
