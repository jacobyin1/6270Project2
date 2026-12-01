import torch
import torch.nn.functional as F

from project2.flow.method.clibrary import CompiledLibrary


class DiscreteFlowLib:
    def __init__(self, num_slots, temperature=1.0, vocab_size=4, eps=0.001):
        self.eps = eps
        self.num_slots = num_slots,
        self.temperature = temperature
        self.vocab_size = vocab_size

        self.library = {(a,): 1.0 / vocab_size for a in range(vocab_size)}
        self.slots = {piece: s for s, piece in enumerate(self.library)} 
        self.version = 0
        self._clib = None
        self._clib_version = None

    def compile(self):
        if getattr(self, '_clib_version', None) != self.version:
            self._clib = CompiledLibrary(self.library, self.temperature, self.vocab_size, slots=self.slots)
            self._clib_version = self.version
        return self._clib
    
    def export_ds_info(self):
        return dict(
            clibrary = self.compile(),
            version = self.version,
            eps = self.eps,
        )

    def sample_path(self, batch):
        x = torch.argmax(batch['x'], dim=-1)
        xt = torch.where(batch['written'], x, self.vocab_size)
        xt = F.one_hot(xt, num_classes=self.vocab_size+1).float()
        return xt, batch['t'], {}

    def loss(self, logits, batch, t):
        target = batch['z_slot'] + 1
        ce = F.cross_entropy(logits.transpose(1, 2), target, reduction='none')  # (B, L)
        weights = (1.0 / (1.0 - t))[:, None] * ~batch['written']
        return (ce * weights).mean(-1).mean()

    def rb_target(self, batch, B, L, C, device):
        tgt = torch.zeros(B, L, C, device=device)
        tgt[batch['tgt_b'], batch['tgt_j'], batch['tgt_slot']+1] = batch['tgt_v']
        tgt[..., 0] = (1 - tgt[..., 1:].sum(-1)).clamp_min(0)  # null mass
        return tgt

    @torch.no_grad()
    def nelbo(self, logits, batch, t, **_):
        B, L, C = logits.shape
        tgt = self.rb_target(batch, B, L, C, logits.device)
        tgt_tok = tgt.clone()
        tgt_tok[..., 0] = 0

        ce = F.cross_entropy(logits.transpose(1, 2), tgt_tok.transpose(1, 2), reduction='none')  # (B, L)
        ce = ce + tgt[..., 0] - logits.softmax(-1)[..., 0]                    # + pi_null - q_null
        weights = (1.0 / (1.0 - t))[:, None] * ~batch['written']
        return (ce * weights).sum(-1) - batch['seg_entropy']

    def state_dict(self):
        return dict(library=dict(self.library), slots=dict(self.slots), version=self.version,
                    num_slots=self.num_slots, temperature=self.temperature)

    def load_state_dict(self, d):
        self.library = dict(d['library'])
        self.slots = dict(d['slots'])
        self.version = d['version']
        self.temperature = d['temperature']
        self._clib, self._clib_version = None, None


class DiscreteFlowLibRB(DiscreteFlowLib):
    def rb_target(self, batch, B, L, C, device):
        tgt = torch.zeros(B, L, C, device=device)
        tgt[torch.arange(B), batch['tgt_j'], batch['tgt_slot']+1] = batch['tgt_v']
        tgt[..., 0] = (1 - tgt[..., 1:].sum(-1)).clamp_min(0)  # null mass
        return tgt

    def loss(self, logits, batch, t, **_):
        B, L, C = logits.shape
        tgt = self.rb_target(batch, B, L, C, logits.device)

        ce = F.cross_entropy(logits.transpose(1, 2), tgt.transpose(1, 2), reduction='none')  # (B, L)
        weights = (1.0 / (1.0 - t))[:, None] * ~batch['written']
        return (ce * weights).mean(-1).mean()

