import hydra
from omegaconf import DictConfig


@hydra.main(config_path='configs', config_name='train')
def train(cfg: DictConfig):
    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)


if __name__ == '__main__':
    train()

