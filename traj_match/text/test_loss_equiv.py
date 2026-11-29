"""The per-distinct-gap loss must equal the per-target loss it replaced, on real batches, for every space."""
import sys, os, random, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_text as T
from traj import kappa_weight

def old_loss(net, space, batch, dev):
    inp, lens, ts, tb, tg, tc, tw = (x.to(dev) for x in batch)
    h, lam, gb, gi = net(inp, lens, ts)
    lam = lam * (~(lens >= T.MAX_LEN)[gb]).float()
    w = torch.tensor([kappa_weight(float(t)) for t in ts.cpu()], device=dev)
    term1 = torch.zeros(inp.shape[0], device=dev).index_add_(0, gb, lam)
    offs = torch.zeros(inp.shape[0] + 1, dtype=torch.long, device=dev); offs[1:] = torch.cumsum(lens + 1, 0)
    row = offs[tb] + tg
    lg = net.logits(h[row]).float()
    cm = T.channel_mask(space, lens, dev)[tb]
    lg = lg.masked_fill(~cm, float("-inf"))
    logq = lg.gather(1, tc[:, None]).squeeze(1) - torch.logsumexp(lg, 1)
    term2 = torch.zeros(inp.shape[0], device=dev).index_add_(0, tb, tw * (torch.log(lam[row] + 1e-8) + logq))
    return (w * (term1 - term2)).mean()

torch.manual_seed(0); dev = torch.device("cpu"); worst = 0.0
for ds in ("ts", "lm1b"):
    tok, off = T.load_split(ds, "iter")
    for lib in ("none", f"{T.TROOT}/libs/{ds}_hand.json", f"{T.TROOT}/libs/{ds}_mined.json"):
        sp = T.load_space(lib, 3.0)
        net = T.Net(len(sp.lib), 128, 2).to(dev)
        it = iter(T.Stream(tok, off, sp, 64, 1))
        for _ in range(3):
            b = next(it)
            a = old_loss(net, sp, b, dev).item(); n = T.loss_fn(net, sp, b, dev)[0].item()
            rel = abs(a - n) / max(abs(a), 1e-12); worst = max(worst, rel)
        print(ds, sp.name, "old %.10g new %.10g rel %.2e" % (a, n, rel), flush=True)
print("WORST relative difference %.3e -> %s" % (worst, "EQUIVALENT" if worst < 1e-5 else "DIFFERENT"))
sys.exit(0 if worst < 1e-5 else 1)
