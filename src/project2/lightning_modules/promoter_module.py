import math
import time

import lightning as pl
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchmetrics import MeanMetric, MaxMetric, CatMetric
from lightning.pytorch.utilities import grad_norm

from project2.model.sei import NonStrandSpecific, Sei


class PromoterModule(pl.LightningModule):
    def __init__(self, model, method, lr, weight_decay, log_interval, compile, val_sampler=None, test_sampler=None,):
        super().__init__()

        self.model = model
        self.method = method
        self.val_sampler = val_sampler
        self.test_sampler = test_sampler
        for sampler in (val_sampler, test_sampler):      # library samplers read the method's library
            if hasattr(sampler, 'bind'):
                sampler.bind(method)
        self.save_hyperparameters(ignore=['model', 'val_sampler', 'test_sampler'])

        self.mean_loss = MeanMetric()
        self.mean_nelbo = MeanMetric()
        self.mean_gn = MeanMetric()
        self.max_gn = MaxMetric()

        self.val_nelbo = MeanMetric()

        # validation
        self.seifeatures = pd.read_csv('data/promoter_design/target.sei.names', sep='|', header=None)
        self.register_buffer(
            "h3k4me3_mask",
            torch.as_tensor(self.seifeatures[1].str.strip().values == 'H3K4me3'),
            persistent=False,
        )
        self.sei_cache = {}
        self._oracle = {}

        self.test_se = CatMetric()
        self.test_nelbo = MeanMetric()
        self._test_len = None

    @property
    def sei(self):
        return self._oracle['sei']

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.model.compile(mode="reduce-overhead")

    def on_train_start(self):
        self.last_log_time = time.perf_counter()

    def training_step(self, batch, batch_idx):
        xt, t, info = self.method.sample_path(batch)

        logits = self.model(xt, signal=batch['signal'], t=t)
        loss = self.method.loss(logits, batch, t, **info)

        self.mean_loss.update(loss.detach())
        self.mean_nelbo.update(self.method.nelbo(logits, batch, t, **info).mean())
        return loss

    def on_before_optimizer_step(self, optimizer):
        gn = grad_norm(self.model, norm_type=2)["grad_2.0_norm_total"]
        self.mean_gn.update(gn)
        self.max_gn.update(gn)

        n = self.hparams.log_interval
        if (self.global_step + 1) % n == 0:
            loss_mean = self.mean_loss.compute()
            gn_mean   = self.mean_gn.compute()
            gn_max    = self.max_gn.compute()
            ppl = torch.exp(self.mean_nelbo.compute() / 1024)
            now       = time.perf_counter()
            per_step  = (now - self.last_log_time) / n

            self.log("train/loss",     loss_mean)
            self.log("train/ppl", ppl)
            self.log("train/gn_mean",  gn_mean)
            self.log("train/gn_max",   gn_max)
            self.log("train/per_step", per_step)
            self.print(f"step {self.global_step + 1:>6} | loss {loss_mean:.4f} | ppl {ppl:.4f} | "
                       f"gn {gn_mean:.2f}/{gn_max:.2f} | {per_step:.3f}s")

            self.mean_loss.reset()
            self.mean_nelbo.reset()
            self.mean_gn.reset()
            self.max_gn.reset()
            self.last_log_time = now

    # validation
    def validation_step(self, batch, batch_idx):
        seq_one_hot, signal = batch['x'], batch['signal']
        B, L, A = seq_one_hot.shape
        seq = seq_one_hot.argmax(-1)

        # likelihood bound
        xt, t, info = self.method.sample_path(batch)
        logits = self.model(xt, signal=signal, t=t)
        nelbo = self.method.nelbo(logits, batch, t, **info)
        self.val_nelbo.update(nelbo.mean())

        x0 = F.one_hot(torch.full_like(seq, A), A+1).float()
        with torch.random.fork_rng(devices=[seq.device]):
            torch.manual_seed(1000 + batch_idx)
            seq_pred = self.val_sampler(self.model, x0, signal)
        seq_pred_one_hot = F.one_hot(seq_pred, num_classes=A).float()

        if batch_idx not in self.sei_cache:
            sei_profile = self.get_sei_profile(seq_one_hot)
            self.sei_cache[batch_idx] = sei_profile
        else:
            sei_profile = self.sei_cache[batch_idx]

        sei_profile_pred = self.get_sei_profile(seq_pred_one_hot)
        self.log('val/sp-mse', ((sei_profile - sei_profile_pred) ** 2).mean(), batch_size=B, on_step=True, on_epoch=True)
        self.log('val/recovery', seq_pred.eq(seq).float().mean(), batch_size=B, on_step=True, on_epoch=True)

    def get_sei_profile(self, seq_one_hot):
        B = seq_one_hot.shape[0]
        pad = torch.full((B, 4, 1536), 0.25, device=self.device)
        sei_inp = torch.cat([pad, seq_one_hot.transpose(1, 2), pad], dim=2)

        with torch.autocast(device_type=self.device.type, enabled=False):
            sei_out = self.sei(sei_inp.float())

        sei_out = sei_out[:, self.h3k4me3_mask] # batchsize x 2,350
        return sei_out.mean(dim=1)

    def _setup_sei(self):
        if 'sei' not in self._oracle:
            sei = NonStrandSpecific(Sei(4096, 21907))
            state_dict = torch.load('data/promoter_design/sei_weights.pt', map_location='cpu')

            sei.load_state_dict(state_dict)
            sei.eval()
            for p in sei.parameters():
                p.requires_grad_(False)
            self._oracle['sei'] = sei

        self.sei.to(self.device)

    def _teardown_sei(self):
        self.sei.cpu()
        torch.cuda.empty_cache()

    def on_validation_epoch_start(self) -> None:
        self._setup_sei()
        self.val_start_time = time.perf_counter()

    def on_validation_epoch_end(self) -> None:
        self.log('val/ppl', torch.exp(self.val_nelbo.compute() / 1024))
        self.log('val/time', time.perf_counter() - self.val_start_time)
        self.val_nelbo.reset()
        self._teardown_sei()

    # test
    def test_step(self, batch, batch_idx):
        seq_one_hot, signal = batch['x'], batch['signal']
        B, L, A = seq_one_hot.shape
        seq = torch.argmax(seq_one_hot, dim=-1)

        # likelihood bound, one Monte Carlo draw of t per sequence. Its own seeded RNG stream,
        # so adding it does not change the sampler's draws below.
        with torch.random.fork_rng(devices=[seq.device]):
            torch.manual_seed(2000 + batch_idx)
            xt, t, info = self.method.sample_path(batch)
            logits = self.model(xt, signal=signal, t=t)
            nelbo = self.method.nelbo(logits, batch, t, **info)          # (B,) nats per sequence
        self.test_nelbo.update(nelbo.float())                              # per-sequence mean
        self._test_len = L

        x0 = F.one_hot(torch.full_like(seq, A), A+1).float()
        seq_pred = self.test_sampler(self.model, x0, signal)
        seq_pred_one_hot = torch.nn.functional.one_hot(seq_pred, num_classes=A).float()
        
        sei_profile = self.get_sei_profile(seq_one_hot)
        sei_profile_pred = self.get_sei_profile(seq_pred_one_hot)

        self.log('test/sp-mse', ((sei_profile - sei_profile_pred) ** 2).mean(), batch_size=seq.size(0))
        self.test_se.update((sei_profile - sei_profile_pred) ** 2)
        self.log('test/recovery', seq_pred.eq(seq).float().mean(), batch_size=seq.size(0))

    def on_test_epoch_start(self):
        self._setup_sei()

    def on_test_epoch_end(self):
        self._teardown_sei()
        v = self.test_se.compute()
        self.log("test/sp-mse_std", v.std())
        self.log("test/sp-mse_n",   float(v.numel()))
        self.test_se.reset()

        nelbo = self.test_nelbo.compute()                                  # nats per sequence
        self.log("test/nelbo", nelbo)
        self.log("test/ppl", torch.exp(nelbo / self._test_len))           # per base, as val/ppl
        self.log("test/bpb", nelbo / (self._test_len * math.log(2)))      # bits per base
        self.test_nelbo.reset()


    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), 
                                 lr=self.hparams.lr, 
                                 weight_decay=self.hparams.weight_decay)

    def on_save_checkpoint(self, checkpoint):
        if hasattr(self.method, 'state_dict'):
            checkpoint['method_state'] = self.method.state_dict()

    def on_load_checkpoint(self, checkpoint):
        if 'method_state' in checkpoint:
            self.method.load_state_dict(checkpoint['method_state'])

    def export_ds_info(self):
        return self.method.export_ds_info()
    
    