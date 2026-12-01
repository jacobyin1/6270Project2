# https://github.com/olsdavis/fisher-flow/blob/master/src/data/promoter_datamodule.py

from typing import Any
from hydra.utils import get_class
from torch.utils.data import DataLoader, Dataset, default_collate
from lightning import LightningDataModule

from project2.data.dna.promoter_dataset import PromoterDataset

"""
test module loading:

python -m src.data.promoter_datamodule
"""

class PromoterDesignDataModule(LightningDataModule):
    """
    Promoter Design data module.
    """

    def __init__(
        self,
        dataset_cls: str,
        data_dir: str = "data/promoter_design",
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        mmap: bool = True,
        drop_last: bool = True,
    ):
        """Initialize a `PromoterDesignDataModule`.

        :param data_dir: The data directory, passed to `PromoterDataset`.
        :param mmap: Whether the genome is read from the memmapped one-hot file. Defaults to `True`.
        :param train_val_test_split: Not used. The train, validation and test split. Defaults to `(55_000, 5_000, 10_000)`.
        :param batch_size: The batch size. Defaults to `64`.
        :param num_workers: The number of workers. Defaults to `0`.
        :param pin_memory: Whether to pin memory. Defaults to `False`.
        """
        super().__init__()
        self.dataset_cls = get_class(dataset_cls)
        self.collate_fn = getattr(self.dataset_cls, 'collate_fn', default_collate)

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)
        self.batch_size_per_device = batch_size

    def prepare_data(self):
        """Nothing to download."""

    def setup(self, stage: str | None = None) -> None:
        """
        Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`.
        """
        # Divide batch size by the number of devices.
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

    def train_dataloader(self) -> DataLoader[Any]:
        """Create and return the train dataloader.

        :return: The train dataloader.
        """
        ds_info = self.trainer.lightning_module.export_ds_info()
        data_train = self.dataset_cls(
            data_dir=self.hparams.data_dir,
            mmap=self.hparams.mmap,
            n_tsses=100000,
            rand_offset=10, 
            split="train", 
            **ds_info
        )
        return DataLoader(
            dataset=data_train,
            batch_size=self.batch_size_per_device,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            drop_last=self.hparams.drop_last,
            collate_fn = self.collate_fn,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader.

        :return: The validation dataloader.
        """
        ds_info = self.trainer.lightning_module.export_ds_info()
        data_val = self.dataset_cls(
            data_dir=self.hparams.data_dir,
            mmap=self.hparams.mmap,
            n_tsses=100000,
            rand_offset=0, 
            split="valid", 
            **ds_info
        )
        return DataLoader(
            dataset=data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn = self.collate_fn,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        """Create and return the test dataloader.

        :return: The test dataloader.
        """
        ds_info = self.trainer.lightning_module.export_ds_info()
        data_test = self.dataset_cls(
            data_dir=self.hparams.data_dir,
            mmap=self.hparams.mmap,
            n_tsses=100000,
            rand_offset=0, 
            split="test", 
            **ds_info
        )
        return DataLoader(
            dataset=data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn = self.collate_fn,
        )

    def teardown(self, stage: str | None = None):
        """Lightning hook for cleaning up after `trainer.fit()`, `trainer.validate()`,
        `trainer.test()`, and `trainer.predict()`.

        :param stage: The stage being torn down. Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
            Defaults to ``None``.
        """

    def state_dict(self) -> dict[Any, Any]:
        """Called when saving a checkpoint. Implement to generate and save the datamodule state.

        :return: A dictionary containing the datamodule state that you want to save.
        """
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Called when loading a checkpoint. Implement to reload datamodule state given datamodule
        `state_dict()`.

        :param state_dict: The datamodule state returned by `self.state_dict()`.
        """