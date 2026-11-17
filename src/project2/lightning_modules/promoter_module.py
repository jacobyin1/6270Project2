import time

import lightning as pl
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchmetrics import MeanMetric, MaxMetric
from lightning.pytorch.utilities import grad_norm

from project2.model.sei import NonStrandSpecific, Sei


class PromoterModule(pl.LightningModule):
    def __init__(self, model, method, sampler, lr, weight_decay, log_interval, compile):
        super().__init__()

        self.model = model
        self.method = method
        self.sampler = sampler
        self.save_hyperparameters(ignore=['model', 'method', 'sampler'])

        self.mean_loss = MeanMetric()
        self.mean_gn = MeanMetric()
        self.max_gn = MaxMetric()

        # validation
        self.seifeatures = pd.read_csv('data/promoter_design/target.sei.names', sep='|', header=None)
        self.sei_cache = {}
        self._oracle = {}

    @property
    def sei(self):
        return self._oracle['sei']

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.model.compile()

    def on_train_start(self):
        self.last_log_time = time.perf_counter()

    def training_step(self, batch, batch_idx):
        seq_one_hot = batch[:, :, :4]
        signal = batch[:, :, 4:5]
        xt, t, info = self.method.sample_path(seq_one_hot)

        logits = self.model(xt, signal=signal, t=t)
        loss = self.method.loss(logits, seq_one_hot, t, info)

        self.mean_loss.update(loss.detach())
        return loss / 1024

    def on_before_optimizer_step(self, optimizer):
        gn = grad_norm(self.model, norm_type=2)["grad_2.0_norm_total"]
        self.mean_gn.update(gn)
        self.max_gn.update(gn)

        n = self.hparams.log_interval
        if (self.global_step + 1) % n == 0:
            loss_mean = self.mean_loss.compute()
            gn_mean   = self.mean_gn.compute()
            gn_max    = self.max_gn.compute()
            now       = time.perf_counter()
            per_step  = (now - self.last_log_time) / n

            self.log("train/loss",     loss_mean)
            self.log("train/gn_mean",  gn_mean)
            self.log("train/gn_max",   gn_max)
            self.log("train/per_step", per_step)
            self.print(f"step {self.global_step + 1:>6} | loss {loss_mean:.4f} | ppl {torch.exp(loss_mean / 1024):.4f} | "
                       f"gn {gn_mean:.2f}/{gn_max:.2f} | {per_step:.3f}s")

            self.mean_loss.reset()
            self.mean_gn.reset()
            self.max_gn.reset()
            self.last_log_time = now
    
    def validation_step(self, batch, batch_idx):
        seq_one_hot = batch[:, :, :4]
        signal = batch[:, :, 4:5]
        seq = torch.argmax(seq_one_hot, dim=-1)

        x0 = F.one_hot(torch.full_like(seq, 4)).float()
        seq_pred = self.sampler(self.model, x0, signal)
        seq_pred_one_hot = torch.nn.functional.one_hot(seq_pred, num_classes=self.model.alphabet_size).float()

        if batch_idx not in self.sei_cache:
            sei_profile = self.get_sei_profile(seq_one_hot)
            self.sei_cache[batch_idx] = sei_profile
        else:
            sei_profile = self.sei_cache[batch_idx]

        sei_profile_pred = self.get_sei_profile(seq_pred_one_hot)
        self.log('val/sp-mse', ((sei_profile - sei_profile_pred) ** 2).mean(), batch_size=seq.size(0))
        self.log('val/recovery', seq_pred.eq(seq).float().mean(), batch_size=seq.size(0))

    def get_sei_profile(self, seq_one_hot):
        B, L, K = seq_one_hot.shape
        sei_inp = torch.cat([torch.ones((B, 4, 1536), device=self.device) * 0.25,
                             seq_one_hot.transpose(1, 2),
                             torch.ones((B, 4, 1536), device=self.device) * 0.25], 2) # batchsize x 4 x 4,096
        sei_out = self.sei(sei_inp).cpu().detach().numpy() # batchsize x 21,907
        sei_out = sei_out[:, self.seifeatures[1].str.strip().values == 'H3K4me3'] # batchsize x 2,350
        predh3k4me3 = sei_out.mean(axis=1) # batchsize
        return predh3k4me3

    @torch.no_grad()
    def on_validation_epoch_start(self) -> None:
        if 'sei' not in self._oracle:
            sei = NonStrandSpecific(Sei(4096, 21907))
            with torch.serialization.safe_globals([np.core.multiarray.scalar]):
                state_dict = torch.load('data/promoter_design/sei_weights.pt', map_location='cpu')

            sei.load_state_dict(state_dict)
            sei.eval()
            for p in sei.parameters():
                p.requires_grad_(False)
            self._oracle['sei'] = sei

        self.sei.to(self.device)
        self.val_start_time = time.perf_counter()

    def on_validation_epoch_end(self) -> None:
        self.log('val/time', time.perf_counter() - self.val_start_time)
        self.sei.cpu()
        torch.cuda.empty_cache()

    def test_step(self, batch, batch_idx):
        ...

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), 
                                 lr=self.hparams.lr, 
                                 weight_decay=self.hparams.weight_decay)
    