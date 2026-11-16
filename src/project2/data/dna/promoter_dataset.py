# https://github.com/HannesStark/dirichlet-flow-matching/blob/main/utils/promoter_dataset.py

import os

import numpy as np
import torch
import pandas as pd
import tabix
import pyBigWig

from project2.data.dna.genome import MemmapGenome


class GenomicSignalFeatures:
    """
    #Accept a list of cooler files as input.
    """

    def __init__(self, input_paths, features, shape, blacklists=None, blacklists_indices=None,
                 replacement_indices=None, replacement_scaling_factors=None):
        """
        Constructs a new `GenomicFeatures` object.
        """
        self.input_paths = input_paths
        self.initialized = False
        self.blacklists = blacklists
        self.blacklists_indices = blacklists_indices
        self.replacement_indices = replacement_indices
        self.replacement_scaling_factors = replacement_scaling_factors

        self.n_features = len(features)
        self.feature_index_dict = dict(
            [(feat, index) for index, feat in enumerate(features)])
        self.shape = (len(input_paths), *shape)

    def get_feature_data(self, chrom, start, end, nan_as_zero=True, feature_indices=None):
        if not self.initialized:
            self.data = [pyBigWig.open(path) for path in self.input_paths]
            if self.blacklists is not None:
                self.blacklists = [tabix.open(blacklist) for blacklist in self.blacklists]
            self.initialized = True

        if feature_indices is None:
            feature_indices = np.arange(len(self.data))

        wigmat = np.zeros((len(feature_indices), end - start), dtype=np.float32)
        for i in feature_indices:
            try:
                wigmat[i, :] = self.data[i].values(chrom, start, end, numpy=True)
            except:
                print(chrom, start, end, self.input_paths[i], flush=True)
                raise

        if self.blacklists is not None:
            if self.replacement_indices is None:
                if self.blacklists_indices is not None:
                    for blacklist, blacklist_indices in zip(self.blacklists, self.blacklists_indices):
                        for _, s, e in blacklist.query(chrom, start, end):
                            wigmat[blacklist_indices, np.fmax(int(s) - start, 0): int(e) - start] = 0
                else:
                    for blacklist in self.blacklists:
                        for _, s, e in blacklist.query(chrom, start, end):
                            wigmat[:, np.fmax(int(s) - start, 0): int(e) - start] = 0
            else:
                for blacklist, blacklist_indices, replacement_indices, replacement_scaling_factor in zip(
                        self.blacklists, self.blacklists_indices, self.replacement_indices,
                        self.replacement_scaling_factors):
                    for _, s, e in blacklist.query(chrom, start, end):
                        wigmat[blacklist_indices, np.fmax(int(s) - start, 0): int(e) - start] = wigmat[
                                                                                                replacement_indices,
                                                                                                np.fmax(int(s) - start,
                                                                                                        0): int(
                                                                                                    e) - start] * replacement_scaling_factor

        if nan_as_zero:
            wigmat[np.isnan(wigmat)] = 0
        return wigmat


REF_FILE = "Homo_sapiens.GRCh38.dna.primary_assembly.fa"
TSSES_FILE = "FANTOM_CAT.lv3_robust.tss.sortedby_fantomcage.hg38.v4.tsv"
FANTOM_FILES = ["agg.plus.bw.bedgraph.bw", "agg.minus.bw.bedgraph.bw"]
FANTOM_BLACKLIST_FILES = ["fantom.blacklist8.plus.bed.gz", "fantom.blacklist8.minus.bed.gz"]


class PromoterDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir="data/promoter_design", seqlength=1024, split="train",
                 n_tsses=100000, rand_offset=0, mmap=True, sep_x_y=False):
        """
        :param data_dir: Directory containing the promoter_design files.
        :param sep_x_y: If True, `__getitem__` returns `(seq, signal)` with shapes
            `(seqlength, 4)` and `(seqlength, 2)`; otherwise one `(seqlength, 6)` array.
        :param mmap: If True, read the one-hot genome from `<ref_file>.mmap` in `data_dir`
            (created on first use if missing; see scripts/make_genome_mmap.py). If False,
            encode the whole genome into RAM on first access (~50 GB for hg38).
        """
        self.shuffle = False
        self.data_dir = data_dir

        ref_file = os.path.join(data_dir, REF_FILE)
        self.genome = MemmapGenome(
            input_path=ref_file,
            memmapfile=ref_file + ".mmap" if mmap else None,
        )
        self.tfeature = GenomicSignalFeatures(
            [os.path.join(data_dir, f) for f in FANTOM_FILES],
            ['cage_plus', 'cage_minus'],
            (2000,),
            [os.path.join(data_dir, f) for f in FANTOM_BLACKLIST_FILES],
        )

        self.tsses = pd.read_table(os.path.join(data_dir, TSSES_FILE), sep='\t')
        self.tsses = self.tsses.iloc[:n_tsses, :]

        self.chr_lens = self.genome.get_chr_lens()
        self.split = split
        if split == "train":
            self.tsses = self.tsses.iloc[~np.isin(self.tsses['chr'].values, ['chr8', 'chr9', 'chr10'])]
        elif split == "valid":
            self.tsses = self.tsses.iloc[np.isin(self.tsses['chr'].values, ['chr10'])]
        elif split == "test":
            self.tsses = self.tsses.iloc[np.isin(self.tsses['chr'].values, ['chr8', 'chr9'])]
        else:
            raise ValueError
        self.rand_offset = rand_offset
        self.seqlength = seqlength
        self.sep_x_y = sep_x_y  # whether to return x and y separately

    def __len__(self):
        return self.tsses.shape[0]

    def __getitem__(self, tssi):
        chrm, pos, strand = self.tsses['chr'].values[tssi], self.tsses['TSS'].values[tssi], self.tsses['strand'].values[
            tssi]
        offset = 1 if strand == '-' else 0

        offset = offset + np.random.randint(-self.rand_offset, self.rand_offset + 1)
        seq = self.genome.get_encoding_from_coords(chrm, pos - int(self.seqlength / 2) + offset,
                                                   pos + int(self.seqlength / 2) + offset, strand)

        signal = self.tfeature.get_feature_data(chrm, pos - int(self.seqlength / 2) + offset,
                                                pos + int(self.seqlength / 2) + offset)
        if strand == '-':
            signal = signal[::-1, ::-1]
        if self.sep_x_y:
            return seq.astype(np.float32), signal.T.astype(np.float32)
        return np.concatenate([seq, signal.T], axis=-1).astype(np.float32)

    def reset(self):
        np.random.seed(0)