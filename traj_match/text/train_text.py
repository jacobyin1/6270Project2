"""Train / sample / evaluate insertion flows on sentences. One file, so every action space runs identical code.

    python train_text.py --ds ts --lib none        --out RUN    # TokenInsert (Edit Flows, insertion-only)
    python train_text.py --ds ts --lib libs/ts_hand.json  ...   # RuleInsert-hand
    python train_text.py --ds ts --lib libs/ts_mined.json ...   # CompoInsert
    python train_text.py --sample_only --out RUN --nfe 8,16,32,64,128 ...

Model. Bidirectional transformer over [BOS] x_t [EOS], time added to every input. Gap g (between positions g and
g+1 of that padded sequence) gets h_g = MLP([z_g, z_{g+1}, time]); lambda_g = softplus(w . h_g) and
Q_g = softmax over V tokens (tied to the input embedding) + L templates. Rate u(g, ch) = (kappa_dot/(1-kappa)) *
lambda_g * Q_g(ch): the schedule factor is analytic, as the molecule trainer factors out 1/(1-t).
Loss (Edit Flows Eq. 23, with that factor pulled out):
    w(t) * [ sum_g lambda_g  -  sum_targets c * log(lambda_g Q_g(ch)) ],   w(t) = kappa_dot/(1-kappa), kappa = t^3
Sampler (Edit Flows first-order): every gap fires independently with prob min(1, h u_g), all simultaneously.
NFE = number of steps = number of forward passes; wall-clock is measured beside it (§6z: they can disagree).
"""
import argparse, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from space import Space, Template
from traj import sample_intermediate, kappa_weight

TROOT = "/shared_data0/edonson/traj_match/text"
V = 50257
BOS, EOS, PAD = V, V + 1, V + 2
MAX_LEN = 64


def load_split(ds, split):
    z = np.load(f"{TROOT}/data/{ds}/{split}.npz")
    return z["tok"], z["off"]


def load_space(lib_path, temperature):
    if lib_path in (None, "", "none"):
        return Space(V, [], max_len=MAX_LEN, name="tokeninsert")
    J = json.load(open(lib_path))
    lib = [Template(r["pieces"], weight=r.get("count", 1), src=r.get("kind", "")) for r in J["templates"]]
    return Space(V, lib, max_len=MAX_LEN, max_hole=16, temperature=temperature,
                 name=os.path.basename(lib_path).replace(".json", ""))


# ------------------------------------------------------------------ data
class Stream(torch.utils.data.IterableDataset):
    def __init__(self, tok, off, space, bs, seed):
        self.tok, self.off, self.space, self.bs, self.seed = tok, off, space, bs, seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        rng = random.Random(self.seed * 7919 + wid); nrng = np.random.RandomState(self.seed * 7919 + wid)
        n = len(self.off) - 1
        while True:
            items = []
            while len(items) < self.bs:
                i = rng.randrange(n)
                y = self.tok[self.off[i]:self.off[i + 1]].tolist()
                t = rng.uniform(0.0, 1.0 - 1e-3)
                r = sample_intermediate(self.space, y, t, rng, nrng)
                if r is None:
                    continue
                seq, targets, c, M, k = r
                items.append((seq, targets, c, t))
            yield collate(items)


def collate(items):
    B = len(items)
    Lmax = max(len(s) for s, _, _, _ in items)
    inp = torch.full((B, Lmax + 2), PAD, dtype=torch.long)
    lens = torch.zeros(B, dtype=torch.long); ts = torch.zeros(B)
    tb, tg, tc, tw = [], [], [], []
    for b, (seq, targets, c, t) in enumerate(items):
        L = len(seq)
        inp[b, 0] = BOS; inp[b, 1:L + 1] = torch.tensor(seq, dtype=torch.long) if L else inp[b, 1:1]; inp[b, L + 1] = EOS
        lens[b] = L; ts[b] = t
        for g, ch in targets:
            tb.append(b); tg.append(g); tc.append(ch); tw.append(c)
    return inp, lens, ts, torch.tensor(tb), torch.tensor(tg), torch.tensor(tc), torch.tensor(tw, dtype=torch.float32)


# ------------------------------------------------------------------ model
def tembed(t, d):
    half = d // 2
    f = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    a = t[:, None] * 1000.0 * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class Net(nn.Module):
    def __init__(self, n_tpl, d=512, layers=8, heads=8):
        super().__init__()
        self.d, self.n_tpl = d, n_tpl
        self.emb = nn.Embedding(V + 3, d)
        self.pos = nn.Embedding(MAX_LEN + 2, d)
        self.tmlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.gap = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.lam = nn.Linear(d, 1)
        self.tpl = nn.Parameter(torch.randn(max(n_tpl, 1), d) * 0.02)
        self.bias = nn.Parameter(torch.zeros(V + max(n_tpl, 1)))
        # GPT-2 init. PyTorch's default N(0,1) embedding, tied to the output head, gives initial logits with sd ~
        # sqrt(d) ~ 22: a saturated softmax that locks onto an arbitrary token (smoke test 2: "attendance" x N).
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, inp, lens, t):
        """Returns gap features for every valid gap, flattened: (h [Ng, d], lambda [Ng], gb [Ng] batch index, gi [Ng] gap index)."""
        B, S = inp.shape
        te = self.tmlp(tembed(t, self.d))
        x = self.emb(inp) + self.pos(torch.arange(S, device=inp.device))[None] + te[:, None]
        pad = inp == PAD
        z = self.norm(self.enc(x, src_key_padding_mask=pad))
        G = S - 1
        gm = torch.arange(G, device=inp.device)[None] < (lens + 1)[:, None]          # gaps 0..len
        gb, gi = gm.nonzero(as_tuple=True)
        h = self.gap(torch.cat([z[gb, gi], z[gb, gi + 1], te[gb]], -1))
        lam = F.softplus(self.lam(h).squeeze(-1))
        return h, lam, gb, gi

    def logits(self, h):
        W = torch.cat([self.emb.weight[:V], self.tpl[:self.n_tpl]], 0)
        return h @ W.t() + self.bias[:V + self.n_tpl]


def channel_mask(space, lens, dev):
    """[B, C] admissible channels: a token if len < MAX_LEN, a template if len + ntok <= MAX_LEN."""
    B = lens.shape[0]
    C = space.n_channels
    room = (MAX_LEN - lens).to(dev)
    m = torch.zeros(B, C, dtype=torch.bool, device=dev)
    m[:, :V] = (room >= 1)[:, None]
    if space.lib:
        nt = torch.tensor([t.ntok for t in space.lib], device=dev)
        m[:, V:] = room[:, None] >= nt[None]
    return m


def loss_fn(net, space, batch, dev):
    inp, lens, ts, tb, tg, tc, tw = (x.to(dev, non_blocking=True) for x in batch)
    h, lam, gb, gi = net(inp, lens, ts)
    full = (lens >= MAX_LEN)
    lam = lam * (~full[gb]).float()
    w = torch.tensor([kappa_weight(float(t)) for t in ts.cpu()], device=dev)
    term1 = torch.zeros(inp.shape[0], device=dev).index_add_(0, gb, lam)
    # targets: locate each (b, gap) in the flattened gap list
    offs = torch.zeros(inp.shape[0] + 1, dtype=torch.long, device=dev)
    offs[1:] = torch.cumsum(lens + 1, 0)
    row = offs[tb] + tg
    # One vocabulary row per DISTINCT target gap, not per target: early states have few gaps and many targets per
    # gap (LM1B: ~20 missing tokens/sample), so a [n_targets, V] matrix was the step's dominant cost. Same loss.
    urow, inv = torch.unique(row, return_inverse=True)
    lg = net.logits(h[urow]).float()
    cm = channel_mask(space, lens, dev)[gb[urow]]
    lg = lg.masked_fill(~cm, float("-inf"))
    logq = lg[inv, tc] - torch.logsumexp(lg, 1)[inv]
    term2 = torch.zeros(inp.shape[0], device=dev).index_add_(0, tb, tw * (torch.log(lam[row] + 1e-8) + logq))
    per = w * (term1 - term2)
    return per.mean(), {"term1": float((w * term1).mean()), "term2": float((w * term2).mean())}


# ------------------------------------------------------------------ sampling
@torch.no_grad()
def sample(net, space, n, nfe, dev, seed, bs=512):
    rng = np.random.RandomState(seed)
    out, t0 = [], time.time()
    usage = {"fired": 0, "template": 0, "frame": 0}
    while len(out) < n:
        b = min(bs, n - len(out))
        seqs = [[] for _ in range(b)]
        h_ = 1.0 / nfe
        for s in range(nfe):
            t = s * h_
            Lmax = max(len(x) for x in seqs)
            inp = torch.full((b, Lmax + 2), PAD, dtype=torch.long)
            lens = torch.tensor([len(x) for x in seqs])
            for k, x in enumerate(seqs):
                inp[k, 0] = BOS
                if x:
                    inp[k, 1:len(x) + 1] = torch.tensor(x)
                inp[k, len(x) + 1] = EOS
            inp, lensd = inp.to(dev), lens.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, lam, gb, gi = net(inp, lensd, torch.full((b,), t, device=dev))
            lam = lam.float() * (lensd[gb] < MAX_LEN).float()
            p = (h_ * kappa_weight(t) * lam).clamp(max=1.0)
            fire = torch.rand_like(p) < p
            if not fire.any():
                continue
            idx = fire.nonzero(as_tuple=True)[0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net.logits(h[idx]).float()
            cm = channel_mask(space, lens.to(dev), dev)[gb[idx]]
            lg = lg.masked_fill(~cm, float("-inf"))
            ch = torch.multinomial(torch.softmax(lg, -1), 1).squeeze(1).cpu().numpy()
            usage["fired"] += len(ch); usage["template"] += int((ch >= V).sum())
            if space.lib:
                usage["frame"] += sum(1 for c in ch if c >= V and space.lib[c - V].is_frame)
            fb, fg = gb[idx].cpu().numpy(), gi[idx].cpu().numpy()
            by = {}
            for k, g, c in zip(fb, fg, ch):
                by.setdefault(int(k), []).append((int(g), int(c)))
            for k, lst in by.items():
                # simultaneous edits: apply right-to-left so gap indices stay valid; drop any that overflow MAX_LEN
                room = MAX_LEN - len(seqs[k])
                order = rng.permutation(len(lst))
                keep = []
                for j in order:
                    nt = space.ntok(lst[j][1])
                    if nt <= room:
                        keep.append(lst[j]); room -= nt
                for g, c in sorted(keep, key=lambda z: -z[0]):
                    space.apply_channel(seqs[k], g, c)
        out += seqs
    if dev.type == "cuda":
        torch.cuda.synchronize()
    usage["template_share"] = usage["template"] / max(usage["fired"], 1)
    usage["frame_share"] = usage["frame"] / max(usage["fired"], 1)
    return out, time.time() - t0, usage


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="ts")
    ap.add_argument("--lib", default="none")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--ema", type=float, default=0.9999)
    ap.add_argument("--temperature", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_minutes", type=float, default=440)
    ap.add_argument("--ckpt_every", type=int, default=2000)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--traj_stats", type=int, default=2000)
    ap.add_argument("--sample_only", action="store_true")
    ap.add_argument("--nfe", default="8,16,32,64,128")
    ap.add_argument("--sample_n", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    space = load_space(a.lib, a.temperature)
    net = Net(len(space.lib), a.d, a.layers).to(dev)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(a.ema))
    nparam = sum(p.numel() for p in net.parameters())
    print(json.dumps({"space": space.name, "library": len(space.lib), "params": nparam, "args": vars(a)}), flush=True)

    tok, off = load_split(a.ds, "train")
    if a.traj_stats:                                    # decomposition statistics: the act/sentence analogue
        rng = random.Random(a.seed); n = len(off) - 1
        A = T_ = F_ = tokc = 0
        for _ in range(a.traj_stats):
            i = rng.randrange(n); y = tok[off[i]:off[i + 1]].tolist()
            acts, pre = space.decompose(y, rng)
            A += len(acts); tokc += len(y)
            T_ += sum(x[0] == "tpl" for x in acts)
            F_ += sum(x[0] == "tpl" and space.lib[x[1]].is_frame for x in acts)
        st = {"mean_tokens": tokc / a.traj_stats, "mean_actions": A / a.traj_stats,
              "template_share": T_ / max(A, 1), "frame_share": F_ / max(A, 1), "library": len(space.lib),
              "occ_cap_hits": space.stats["occ_cap_hits"]}
        json.dump(st, open(f"{a.out}/traj_stats.json", "w"), indent=1)
        print("TRAJ_STATS", json.dumps(st), flush=True)

    ck = f"{a.out}/ckpt.pt"
    step = 0
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    if os.path.exists(ck):
        S = torch.load(ck, map_location=dev)
        net.load_state_dict(S["net"]); ema.load_state_dict(S["ema"]); opt.load_state_dict(S["opt"]); step = S["step"]
        print(f"resumed from step {step}", flush=True)

    if not a.sample_only and step < a.steps:
        sched = lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))
        dl = torch.utils.data.DataLoader(Stream(tok, off, space, a.bs, a.seed + step), batch_size=None,
                                         num_workers=a.workers, pin_memory=True, prefetch_factor=4,
                                         persistent_workers=True)
        t_start, it = time.time(), iter(dl)
        net.train(); tl = 0.0; tn = 0; t_log = time.time()
        while step < a.steps:
            for g in opt.param_groups:
                g["lr"] = a.lr * sched(step)
            batch = next(it)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, parts = loss_fn(net, space, batch, dev)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if not torch.isfinite(loss):
                print(json.dumps({"step": step, "NONFINITE": float(loss)}), flush=True); sys.exit(3)
            opt.step(); ema.update_parameters(net)
            step += 1; tl += float(loss); tn += 1
            if step % a.log_every == 0:
                print(json.dumps({"step": step, "loss": tl / tn, "gnorm": float(gn), "lr": a.lr * sched(step),
                                  "it_s": a.log_every / (time.time() - t_log), **parts}), flush=True)
                tl = 0.0; tn = 0; t_log = time.time()
            stop = (time.time() - t_start) / 60 > a.max_minutes
            if step % a.ckpt_every == 0 or step == a.steps or stop:
                torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step},
                           ck + ".tmp")
                os.replace(ck + ".tmp", ck)
            if stop:
                print(f"time limit at step {step}; resubmit to resume", flush=True); sys.exit(0)

    init_frac = a.ema ** step
    print(json.dumps({"ema_init_fraction": init_frac}), flush=True)
    if init_frac > 0.05:
        print(f"WARNING: EMA still holds {init_frac:.1%} of the random init (decay {a.ema}, {step} steps); "
              f"sampling the raw weights instead. Set --ema so that ema**steps <= 0.05.", flush=True)
    model = ema.module if (step >= 1000 and init_frac <= 0.05) else net
    model.eval()
    res = {}
    for nfe in [int(x) for x in a.nfe.split(",") if x.strip()]:
        seqs, secs, usage = sample(model, space, a.sample_n, nfe, dev, seed=a.seed + 1000 * nfe)
        res[nfe] = {"seconds": secs, "ms_per_sentence": 1000 * secs / len(seqs), "usage": usage}
        np.save(f"{a.out}/samples_nfe{nfe}.npy", np.array([np.array(s, np.int32) for s in seqs], dtype=object),
                allow_pickle=True)
        print(json.dumps({"SAMPLED": nfe, **res[nfe], "mean_len": float(np.mean([len(s) for s in seqs]))}), flush=True)
    if res:
        res["gpu"] = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
        json.dump(res, open(f"{a.out}/latency.json", "w"), indent=1)


if __name__ == "__main__":
    main()
