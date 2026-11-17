import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from lightning import Trainer
from lightning.pytorch.loggers import CSVLogger
import torch

torch.set_float32_matmul_precision("high")


@hydra.main(version_base=None, config_path='../../configs', config_name='train')
def train(cfg: DictConfig):
    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    method = hydra.utils.instantiate(cfg.method)
    sampler = hydra.utils.instantiate(cfg.sampler)
    l_module = hydra.utils.instantiate(cfg.l_module, model=model, method=method, sampler=sampler)
    callbacks = [hydra.utils.instantiate(cb_conf) 
                 for _, cb_conf in cfg.callbacks.items()
                 if isinstance(cb_conf, DictConfig)]
    logger = CSVLogger(save_dir=HydraConfig.get().runtime.output_dir, name='', version='')
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger, callbacks=callbacks)
    trainer.fit(model=l_module, datamodule=datamodule)


if __name__ == '__main__':
    train()

