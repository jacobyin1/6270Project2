import lightning as pl
import torch


class LibraryGrowth(pl.Callback):
    def __init__(self, n=5, cap=8, k_new=8, tau=0.01, n_cand=200, buffer_size=4096):
        self.n, self.cap, self.k_new, self.tau, self.n_cand = n, cap, k_new, tau, n_cand
        self.buffer_size = buffer_size

    def update_pair_counts(self, start_piece):
        for d in range(1, self.max_span):
            a, b = start_piece[:, :-d], start_piece[:, d:]
            ok = (a >= 0) & (b >= 0)
            self.pair_counts[a[ok], d, b[ok]] += 1 

    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.current_epoch % self.n == 0:
            P = pl_module.method.P_max
            self.counts = torch.zeros(P, device=pl_module.device)
            self.pairs  = torch.zeros(P, self.cap, P, device=pl_module.device)
            self.buffer = Reservoir(self.buffer_size)
        ds_version = trainer.train_dataloader.dataset.library_version
        assert ds_version == pl_module.library_version

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        sp = batch["z"]
        self.counts += torch.bincount(sp[sp >= 0], minlength=pl_module.method.P_max).float()
        accumulate_pairs(self.pairs, sp, self.cap)
        if trainer.is_global_zero:
            self.buffer.add(batch["x1"], sp, batch["owner"])