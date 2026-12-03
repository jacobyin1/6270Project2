from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
import lightning as pl
from lightning import Trainer
from lightning.pytorch.loggers import CSVLogger
import torch

torch.set_float32_matmul_precision("high")


@hydra.main(version_base=None, config_path='../../configs', config_name='config')
def eval(cfg: DictConfig):
    if cfg.get("seed"):
        pl.seed_everything(cfg.seed, workers=True)
    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    method = hydra.utils.instantiate(cfg.method)
    sampler = hydra.utils.instantiate(cfg.test_sampler)
    l_module = hydra.utils.instantiate(cfg.l_module, model=model, method=method, test_sampler=sampler)

    parent_path = Path(f'outputs/{HydraConfig.get().runtime.choices.experiment}/train')
    if cfg.eval.run_dir:
        run_path = parent_path / cfg.eval.run_dir
    else:
        latest_day = max(f for f in parent_path.iterdir() if f.is_dir())
        run_path = max(f for f in latest_day.iterdir() if f.is_dir())

    ckpt_path = run_path / 'checkpoints' / (cfg.eval.ckpt or 'last.ckpt')

    logger = CSVLogger(save_dir=HydraConfig.get().runtime.output_dir, name='', version='')
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger)
    trainer.test(model=l_module, datamodule=datamodule, ckpt_path=ckpt_path, weights_only=False)


if __name__ == '__main__':
    eval()

