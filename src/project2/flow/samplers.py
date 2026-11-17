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


