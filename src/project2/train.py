import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
import lightning as pl
from lightning import Trainer
from lightning.pytorch.loggers import CSVLogger
import torch

torch.set_float32_matmul_precision("high")


@hydra.main(version_base=None, config_path='../../configs', config_name='config')
def train(cfg: DictConfig):
    if cfg.get("seed"):
        pl.seed_everything(cfg.seed, workers=True)
    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    method = hydra.utils.instantiate(cfg.method)
    sampler = hydra.utils.instantiate(cfg.val_sampler)
    l_module = hydra.utils.instantiate(cfg.l_module, model=model, method=method, val_sampler=sampler)
    callbacks = [hydra.utils.instantiate(cb_conf) 
                 for _, cb_conf in cfg.callbacks.items()
                 if isinstance(cb_conf, DictConfig)]
    logger = CSVLogger(save_dir=HydraConfig.get().runtime.output_dir, name='', version='')
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger, callbacks=callbacks)
    trainer.fit(model=l_module, datamodule=datamodule, ckpt_path=cfg.get('ckpt_path'), weights_only=False)


if __name__ == '__main__':
    train()

