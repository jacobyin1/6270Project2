
import torch

from project2.data.dna.promoter_datamodule import PromoterDesignDataModule
from project2.data.dna.promoter_dataset import PromoterDataset


common = dict(data_dir='data/promoter_design', mmap=True, n_tsses=100000)
valid_train = PromoterDataset(rand_offset=10, split="valid", **common)
print(len(valid_train))