"""Train / sample trajectory-matching rate networks (AtomGrow, BondEdit, FragGrow) on ZINC.

The backbone is DeFoG's GraphTransformer (the same backbone the TM paper used), with DeFoG RRWP and molecular extra features.
Rate head:
  - g = softplus(f), and the true rate is u = lambda(t) * g, where lambda = 1/(1-t) (kappa(t) = t).
  - Loss (proposal eq. 8, divided by lambda):
      sum_{applicable} g - sum_{frontier} w log g,
    where w = c * (multiplicity of the head entry).
Training runs in resumable chunks: --max_minutes stops cleanly with a checkpoint, and rerunning the same command resumes.
"""
import argparse, json, math, os, pickle, random, sys, time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "DeFoG", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "DeFoG"))
from models.transformer_model import GraphTransformer  # noqa: E402
from models.extra_features import ExtraFeatures  # noqa: E402
from models.extra_features_molecular import ExtraMolecularFeatures  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from actions import AtomGrow, BondEdit, N_ATOM, N_BOND, sample_intermediate, masks_torch  # noqa: E402
import data as tmdata  # noqa: E402

NMAX = 38
ZINC_INFO = SimpleNamespace(
    max_n_nodes=NMAX, remove_h=True, valencies=[4, 3, 2, 1, 5, 6, 1, 1, 1], max_weight=500,
    atom_weights={0: 12, 1: 14, 2: 16, 3: 19, 4: 30, 5: 32, 6: 35.5, 7: 78, 8: 127})
from data import ATOM_MARG, EDGE_MARG  # noqa: E402
N_NODES_DIST = None  # BondEdit only: filled from training data


def make_space(name, frag_lib=None, args=None):
    if name == "compogrow":
        from compogrow import CompoGrow
        return CompoGrow(max_size=getattr(args, "max_size", 4),
                         capacity=getattr(args, "lib_capacity", 256),
                         temperature=getattr(args, "temperature", 1.0))
    if name == "atomgrow":
        return AtomGrow()
    if name == "bondedit":
        m = np.array(ATOM_MARG); e = np.array(EDGE_MARG)
        return BondEdit(m / m.sum(), e / e.sum())
    if name == "fraggrow":
        from fraggrow import FragGrow
        return FragGrow(frag_lib)
    raise ValueError(name)


# ------------------------------------------------------------------ batching
def collate(graphs, space, rng, rng_np, t_eps=1e-3):
    B = len(graphs)
    atoms = np.full((B, NMAX), -1, np.int64)
    bonds = np.zeros((B, NMAX, NMAX), np.int64)
    wx = np.zeros((B, NMAX, space.DX_OUT), np.float32)
    we = np.zeros((B, NMAX, NMAX, space.DE_OUT), np.float32)
    ts = np.zeros(B, np.float32)
    keep = []
    for b, (a, e) in enumerate(graphs):
        t = rng.uniform(0, 1 - t_eps)
        r = sample_intermediate(space, a, e, t, NMAX, rng, rng_np)
        if r is None:
            continue
        s_atom, s_bond, targets, c, M, k = r
        atoms[b], bonds[b], ts[b] = s_atom, s_bond, t
        for head, i, j, ch in targets:
            if head == "X":
                wx[b, i, ch] += c
            else:
                we[b, i, j, ch] += c
        keep.append(b)
    keep = np.array(keep)
    return (torch.from_numpy(atoms[keep]), torch.from_numpy(bonds[keep]), torch.from_numpy(ts[keep]),
            torch.from_numpy(wx[keep]), torch.from_numpy(we[keep]))


class Net(torch.nn.Module):
    def __init__(self, space, n_layers, hid, extra=True):
        super().__init__()
        self.space = space
        self.extra = ExtraFeatures("rrwp", 20, ZINC_INFO) if extra else None
        self.mol = ExtraMolecularFeatures(ZINC_INFO) if extra else None
        self.dx_out, self.de_out = space.DX_OUT, space.DE_OUT
        # GraphTransformer adds input[..., :out] as a residual, so zero channels are placed first to make that a no-op.
        # Input dims come from a dummy pass through features().
        at = -torch.ones(1, NMAX, dtype=torch.long); at[0, :2] = 0
        bd = torch.zeros(1, NMAX, NMAX, dtype=torch.long); bd[0, 0, 1] = bd[0, 1, 0] = 1
        Xin, Ein, yin, _ = self.features(at, bd, torch.zeros(1))
        dx_in, de_in, dy_in = Xin.shape[-1], Ein.shape[-1], yin.shape[-1]
        self.dims = (dx_in, de_in, dy_in)
        self.tf = GraphTransformer(
            n_layers=n_layers, input_dims={"X": dx_in, "E": de_in, "y": dy_in},
            hidden_mlp_dims={"X": hid, "E": hid // 2, "y": hid},
            hidden_dims={"dx": hid, "de": hid // 4, "dy": hid // 2, "n_head": 8, "dim_ffX": hid, "dim_ffE": hid // 2, "dim_ffy": hid},
            output_dims={"X": self.dx_out, "E": self.de_out, "y": 0},
            act_fn_in=torch.nn.ReLU(), act_fn_out=torch.nn.ReLU())

    def features(self, atoms, bonds, t):
        B = atoms.shape[0]
        mask = atoms >= 0
        X = F.one_hot(atoms.clamp(min=0), N_ATOM).float() * mask[..., None]
        E = F.one_hot(bonds, N_BOND + 1).float()
        pair = (mask[:, :, None] & mask[:, None, :]).float()
        E = E * pair[..., None]
        n = mask.sum(1, keepdim=True).float() / NMAX
        xs, es, ys = [torch.zeros(*X.shape[:2], self.dx_out, device=X.device), X], \
                     [torch.zeros(*E.shape[:3], self.de_out, device=X.device), E], [n, torch.zeros_like(n)]
        if self.extra is not None:
            nd = {"X_t": X, "E_t": E, "node_mask": mask}
            ex = self.extra(nd)
            mo = self.mol(nd)
            xs += [ex.X, mo.X, mask[..., None].float()]
            es += [ex.E]
            ys += [ex.y, mo.y]
        ys += [t[:, None]]
        Xin, Ein, yin = torch.cat(xs, -1), torch.cat(es, -1), torch.cat(ys, -1)
        return Xin, Ein, yin, mask

    def forward(self, atoms, bonds, t):
        Xin, Ein, yin, mask = self.features(atoms, bonds, t)
        out = self.tf(Xin, Ein, yin, mask)
        return F.softplus(out.X), F.softplus(out.E), mask


def loss_fn(net, batch, dev):
    atoms, bonds, t, wx, we = batch
    atoms, bonds, t, wx, we = (z.to(dev, non_blocking=True) for z in (atoms, bonds, t, wx, we))
    mx, me = masks_torch(net.space, atoms, bonds)
    gx, ge, _ = net(atoms, bonds, t)
    ge = torch.triu(ge.permute(0, 3, 1, 2), 1).permute(0, 2, 3, 1)  # use i<j only
    eps = 1e-8
    lx = (gx * mx).sum((1, 2)) - (wx * torch.log(gx + eps)).sum((1, 2))
    le = (ge * me).sum((1, 2, 3)) - (we * torch.log(ge + eps)).sum((1, 2, 3))
    return (lx + le).mean()


# ------------------------------------------------------------------ sampling
@torch.no_grad()
def sample(net, n, steps, dev, rng_np, bs=1024, node_dist=None):
    """First-order sampler (proposal sec 4.5): at most one action per molecule per step,
    and P(fire) = min(1, h*Lambda) with Lambda = lambda(t) * sum g."""
    space = net.space
    # FragGrow's node head has ~10k channels, so cap the batch by head size to bound the [B,N,DX] tensors.
    bs = max(64, min(bs, int(1.5e8 / (NMAX * max(space.DX_OUT, 1)))))
    out = []
    while len(out) < n:
        b = min(bs, n - len(out))
        atoms = np.full((b, NMAX), -1, np.int64)
        bonds = np.zeros((b, NMAX, NMAX), np.int64)
        if space.name == "bondedit":
            sizes = rng_np.choice(len(node_dist), size=b, p=node_dist)
            for k in range(b):
                a0, e0 = space.sample_source(int(sizes[k]), rng_np)
                atoms[k, :sizes[k]] = a0; bonds[k, :sizes[k], :sizes[k]] = e0
        else:
            atoms[:, 0] = rng_np.choice(N_ATOM, size=b, p=np.array(ATOM_MARG) / sum(ATOM_MARG))
        h = 1.0 / steps
        for s in range(steps):
            t = s * h
            lam = 1.0 / (1.0 - t)
            A, Bt = torch.from_numpy(atoms).to(dev), torch.from_numpy(bonds).to(dev)
            gx, ge, _ = net(A, Bt, torch.full((b,), t, device=dev))
            mx, me = masks_torch(space, A, Bt)   # room checks are inside masks_torch
            gx = gx * mx
            ge = torch.triu(ge.permute(0, 3, 1, 2), 1).permute(0, 2, 3, 1) * me
            flat = torch.cat([gx.reshape(b, -1), ge.reshape(b, -1)], 1)
            tot = flat.sum(1)
            pfire = (h * lam * tot).clamp(max=1.0)
            fire = (torch.rand(b, device=dev) < pfire) & (tot > 0)
            if not fire.any():
                continue
            idx = torch.multinomial(flat[fire] + 1e-30, 1).squeeze(1).cpu().numpy()
            nX = NMAX * space.DX_OUT
            for k, ix in zip(torch.nonzero(fire).squeeze(1).cpu().numpy(), idx):
                if ix < nX:
                    i, ch = divmod(int(ix), space.DX_OUT)
                    space.decode("X", i, -1, ch, atoms[k], bonds[k])
                else:
                    r = int(ix) - nX
                    i, rem = divmod(r, NMAX * space.DE_OUT)
                    j, ch = divmod(rem, space.DE_OUT)
                    space.decode("E", i, j, ch, atoms[k], bonds[k])
        for k in range(b):
            m = atoms[k] >= 0
            out.append((atoms[k][m].copy(), bonds[k][np.ix_(m, m)].copy()))
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, choices=["atomgrow", "bondedit", "fraggrow", "compogrow"])
    ap.add_argument("--data", default="/shared_data0/edonson/traj_match/data/zinc")
    ap.add_argument("--subset", type=int, default=50000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--ema", type=float, default=0.9999)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max_minutes", type=float, default=450)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--ckpt_every", type=int, default=2000)
    ap.add_argument("--sample_n", type=int, default=0, help="after training: generate this many samples")
    ap.add_argument("--sample_steps", type=int, default=500)
    ap.add_argument("--sample_only", action="store_true")
    ap.add_argument("--check_masks", type=int, default=0, help="verify masks_torch == applicable_masks on N states, then continue")
    ap.add_argument("--bench", type=int, default=0, help="throughput pilot: run N steps, report it/s, exit")
    # E0 vocabulary variants (fraggrow only). With none of these set the phase-1 library is used unchanged.
    ap.add_argument("--lib_max_frags", type=int, default=None)
    ap.add_argument("--lib_min_count", type=int, default=None)
    ap.add_argument("--lib_max_atoms", type=int, default=None, help="drop ring systems larger than this")
    ap.add_argument("--lib_single_ring", action="store_true", help="keep simple cycles only, drop fused systems")
    # E1 / Idea 2 (compogrow): online discovery of composite actions
    ap.add_argument("--discovery", default="freq", choices=["random", "freq", "freqdep"],
                    help="composition selection rule (ablation 2: random / frequency-only / frequency+dependence)")
    ap.add_argument("--grow_every", type=int, default=2000, help="flow steps between growth rounds; 0 disables growth")
    ap.add_argument("--grow_m", type=int, default=8, help="compositions added per growth round")
    ap.add_argument("--lib_capacity", type=int, default=256, help="max composite templates; also the head size")
    ap.add_argument("--max_size", type=int, default=4, help="max atoms created by one composite action")
    ap.add_argument("--freeze_frac", type=float, default=0.25,
                    help="final fraction of training run with the library frozen (proposal 4.4)")
    ap.add_argument("--temperature", type=float, default=1.0, help="T in the omega^(1/T) trajectory weighting (Eq. 16)")
    ap.add_argument("--traj_stats", type=int, default=300,
                    help="measure mean actions/molecule on N molecules with the FINAL library (0 disables)")
    ap.add_argument("--lib_json", default=None,
                    help="compogrow: load a FIXED composite library from this JSON (an LLM proposal, E2/E3) "
                         "instead of discovering one; combine with --grow_every 0")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    frag_lib = None
    sub = tmdata.make_subset(a.data, a.subset, 0)
    graphs = tmdata.load_graphs(a.data, sub["train_rows"], cache=os.path.join(a.data, f"graphs_N{a.subset}_seed0.npz"))
    if a.space == "fraggrow":
        variant = (a.lib_max_frags is not None or a.lib_min_count is not None
                   or a.lib_max_atoms is not None or a.lib_single_ring)
        if variant:
            # E0: all variants are filters of one untruncated base count, so no variant re-scans the graphs.
            from fraggrow import base_library, filter_library
            base = base_library(graphs, os.path.join(a.data, f"fraglib_base_N{a.subset}_seed0.json"))
            frag_lib = filter_library(base, a.lib_max_frags, a.lib_min_count,
                                      a.lib_max_atoms, a.lib_single_ring)
            print(f"fraglib variant {frag_lib['filter']}: {len(frag_lib['fragments'])} of "
                  f"{len(base['fragments'])} fragments", flush=True)
        else:
            from fraggrow import build_library
            frag_lib = build_library(graphs, os.path.join(a.data, f"fraglib_N{a.subset}_seed0.json"))
    space = make_space(a.space, frag_lib, a)
    if a.space == "compogrow" and a.lib_json:
        _lj = json.load(open(a.lib_json))
        _keys = _lj["templates"] if isinstance(_lj, dict) else list(_lj)
        space.set_library(_keys, (_lj.get("weights") if isinstance(_lj, dict) else None))
        print(f"loaded fixed library from {a.lib_json}: {len(space.templates)} templates", flush=True)
    net = Net(space, a.layers, a.hid).to(dev)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(a.ema))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    ck = os.path.join(a.out, "ckpt.pt")
    step = 0
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev, weights_only=False)
        net.load_state_dict(st["net"]); ema.load_state_dict(st["ema"]); opt.load_state_dict(st["opt"]); step = st["step"]
        if a.space == "compogrow" and st.get("lib"):
            space.set_library(st["lib"], st.get("libw"))
            print(f"restored composite library: {len(space.templates)} templates", flush=True)
        print(f"resumed from step {step}", flush=True)
    if a.check_masks:
        rng_c, rng_cn = random.Random(7), np.random.default_rng(7)
        bad = 0
        for q in range(a.check_masks):
            g = graphs[rng_cn.integers(0, len(graphs))]
            r = sample_intermediate(space, g[0], g[1], rng_c.uniform(0, 0.99), NMAX, rng_c, rng_cn)
            if r is None:
                continue
            s_atom, s_bond = r[0], r[1]
            mx0, me0 = space.applicable_masks(s_atom, s_bond)
            A = torch.from_numpy(s_atom)[None].to(dev); B = torch.from_numpy(s_bond)[None].to(dev)
            mx1, me1 = masks_torch(space, A, B)
            if not (np.array_equal(mx0, mx1[0].cpu().numpy()) and np.array_equal(me0, me1[0].cpu().numpy())):
                bad += 1
                if bad < 3:
                    print(f"MASK MISMATCH state {q}: X diff {(mx0 != mx1[0].cpu().numpy()).sum()}, "
                          f"E diff {(me0 != me1[0].cpu().numpy()).sum()}", flush=True)
        if bad:
            print(f"CHECK FAILED masks: {bad}/{a.check_masks} states differ", flush=True); sys.exit(3)
        print(f"masks_torch == applicable_masks on {a.check_masks} states", flush=True)

    nparam = sum(p.numel() for p in net.parameters())
    print(json.dumps({"space": a.space, "params": nparam, "n_train": len(graphs), "args": vars(a)}), flush=True)

    sizes = np.bincount([len(g[0]) for g in graphs], minlength=NMAX + 1).astype(float)
    node_dist = sizes / sizes.sum()

    if not a.sample_only and step < a.steps:
        class DS(torch.utils.data.IterableDataset):
            def __iter__(self):
                wi = torch.utils.data.get_worker_info()
                s = a.seed * 1000 + step + (wi.id if wi else 0) * 7919
                rng, rng_np = random.Random(s), np.random.default_rng(s)
                while True:
                    idx = rng_np.integers(0, len(graphs), a.bs)
                    yield collate([graphs[i] for i in idx], space, rng, rng_np)

        # CompoGrow (Idea 2) grows its library during training. DataLoader workers hold a pickled copy of the
        # space, so a grown library only reaches them when the loader is rebuilt: training therefore runs in
        # segments between growth rounds. The last `freeze_frac` of training is one final segment with the
        # library fixed (proposal §4.4, "a final training stage with the selected library fixed").
        grow_at = []
        freeze_step = a.steps
        if a.space == "compogrow" and a.grow_every > 0:
            freeze_step = int(a.steps * (1.0 - a.freeze_frac))
            grow_at = list(range(a.grow_every, freeze_step + 1, a.grow_every))
            print(json.dumps({"growth_rounds": len(grow_at), "grow_every": a.grow_every,
                              "freeze_step": freeze_step, "rule": a.discovery,
                              "capacity": a.lib_capacity, "max_size": a.max_size}), flush=True)
        t0 = time.time(); tl = time.time(); acc = 0.0; nacc = 0
        net.train()
        growth_log = []

        def batch_stream():
            """Batches for the whole run, rebuilding the loader at each growth boundary so that worker
            processes pick up the new library. Growth happens between segments, never mid-segment."""
            rng_g, rng_gn = random.Random(a.seed + 999), np.random.default_rng(a.seed + 999)
            while True:
                seg_end = a.steps
                for g in grow_at:
                    if g > step:
                        seg_end = g
                        break
                dl = torch.utils.data.DataLoader(DS(), batch_size=None, num_workers=a.workers,
                                                 persistent_workers=a.workers > 0,
                                                 prefetch_factor=4 if a.workers else None, pin_memory=True)
                for b in dl:
                    yield b
                    if step >= seg_end:
                        break
                del dl
                if step >= a.steps:
                    return
                from compogrow import grow_library
                info = grow_library(space, graphs, rng_g, a.discovery, a.grow_m, a.lib_capacity,
                                    net=net if a.discovery == "freqdep" else None, device=dev,
                                    rng_np=rng_gn, nmax=NMAX)
                info["step"] = step
                info["sizes"] = dict(info.get("sizes", {}))
                growth_log.append(info)
                json.dump(growth_log, open(os.path.join(a.out, "growth_log.json"), "w"), indent=1)
                print("GROWTH " + json.dumps(info), flush=True)

        plain_dl = torch.utils.data.DataLoader(DS(), batch_size=None, num_workers=a.workers,
                                               persistent_workers=a.workers > 0,
                                               prefetch_factor=4 if a.workers else None, pin_memory=True)
        for batch in (batch_stream() if grow_at else plain_dl):
            loss = loss_fn(net, batch, dev)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if not torch.isfinite(loss):
                print(f"CHECK FAILED non-finite loss at step {step}", flush=True); sys.exit(3)
            opt.step()
            if step >= 1000:
                ema.update_parameters(net)
            step += 1; acc += loss.item(); nacc += 1
            if step % a.log_every == 0:
                dt = time.time() - tl; tl = time.time()
                print(json.dumps({"step": step, "loss": acc / nacc, "gnorm": float(gn), "it_s": a.log_every / dt,
                                  "mem_gb": torch.cuda.max_memory_allocated() / 1e9}), flush=True)
                acc = 0.0; nacc = 0
            if a.bench and step >= a.bench:
                print("BENCH done", flush=True); return
            stop = (time.time() - t0) / 60 > a.max_minutes or step >= a.steps
            if step % a.ckpt_every == 0 or stop:
                torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                            "lib": getattr(space, "templates", None), "libw": getattr(space, "weights", None)}, ck + ".tmp")
                os.replace(ck + ".tmp", ck)
            if stop:
                break
        if step < a.steps:
            print(f"CHUNK DONE step {step}/{a.steps} (resume to continue)", flush=True)
            return
    if a.traj_stats:
        rng_s, rng_sn = random.Random(1), np.random.default_rng(1)
        Ms, ncomp = [], []
        for _ in range(a.traj_stats):
            g = graphs[rng_sn.integers(0, len(graphs))]
            r = sample_intermediate(space, g[0], g[1], 0.0, NMAX, rng_s, rng_sn)
            if r is not None:
                Ms.append(r[4])
        st_out = {"mean_actions": float(np.mean(Ms)) if Ms else None, "n": len(Ms),
                  "coverage": len(Ms) / max(a.traj_stats, 1)}
        if a.space == "compogrow":
            st_out["library"] = len(space.templates)
            st_out["template_sizes"] = {str(k): v for k, v in __import__("collections").Counter(space.sizes).items()}
            from compogrow import library_overlap
            st_out["fraggrow_overlap"] = library_overlap(space, os.path.join(a.data, f"fraglib_N{a.subset}_seed0.json"))
            json.dump({"templates": space.templates, "weights": space.weights},
                      open(os.path.join(a.out, "final_library.json"), "w"), indent=1)
        json.dump(st_out, open(os.path.join(a.out, "traj_stats.json"), "w"), indent=1)
        print("TRAJ_STATS " + json.dumps(st_out), flush=True)
    if a.sample_n:
        model = ema.module if step >= 1000 else net
        model.eval()
        t0 = time.time()
        gen = sample(model, a.sample_n, a.sample_steps, dev, np.random.default_rng(a.seed + 12345), node_dist=node_dist)
        lat = time.time() - t0
        pickle.dump(gen, open(os.path.join(a.out, f"samples_{a.sample_n}_s{a.sample_steps}.pkl"), "wb"))
        json.dump({"n": a.sample_n, "steps": a.sample_steps, "seconds": lat, "gpu": torch.cuda.get_device_name(0)},
                  open(os.path.join(a.out, f"latency_{a.sample_n}_s{a.sample_steps}.json"), "w"))
        print(f"SAMPLED {a.sample_n} in {lat:.1f}s", flush=True)


if __name__ == "__main__":
    main()
