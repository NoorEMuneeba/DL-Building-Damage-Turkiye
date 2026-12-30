"""Patch storage, preprocessing, dataset and epoch sampler."""
import json
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from .config import PATCH, LOCAL_PATCHES
from .patches import unpack_mask

IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)


def sar_to_db(x):
    """8-bit SAR amplitude -> dB."""
    return 20.0 * np.log10(x.astype(np.float32) + 1.0)


def preprocess(opt_u8, sar_u8, mask01, sar_lo, sar_hi):
    """Optical (RGB+mask, 4 ch) and SAR (SAR+mask, 2 ch) inputs for one building."""
    o = opt_u8.transpose(2, 0, 1).astype(np.float32) / 255.0
    o = (o - IMNET_MEAN) / IMNET_STD
    s = (np.clip(sar_to_db(sar_u8), sar_lo, sar_hi) - sar_lo) / (sar_hi - sar_lo)
    s = (s - 0.5) / 0.5
    m = mask01.astype(np.float32)[None]
    return np.concatenate([o, m], 0), np.concatenate([s[None], m], 0)


class PatchStore:
    """Memory-mapped patch groups with combined metadata."""

    def __init__(self, root=LOCAL_PATCHES, groups=None, patch=PATCH):
        if groups is None:
            groups = sorted(f[:-9] for f in os.listdir(root) if f.endswith('_meta.csv'))
        self.groups, self.patch = groups, patch
        self.opt, self.sar, self.mask, metas = [], [], [], []
        for gi, g in enumerate(groups):
            self.opt.append(np.load(f'{root}/{g}_opt.npy', mmap_mode='r'))
            self.sar.append(np.load(f'{root}/{g}_sar.npy', mmap_mode='r'))
            self.mask.append(np.load(f'{root}/{g}_mask.npy', mmap_mode='r'))
            m = pd.read_csv(f'{root}/{g}_meta.csv')
            m['gidx'] = gi
            metas.append(m)
        self.meta = pd.concat(metas, ignore_index=True)
        self._g = self.meta.gidx.values
        self._r = self.meta.row.values
        self.labels = self.meta.label.values.astype(np.int64)

    def raw(self, i):
        """Raw optical, SAR and mask of building i."""
        g, r = self._g[i], self._r[i]
        return (np.asarray(self.opt[g][r]), np.asarray(self.sar[g][r]),
                unpack_mask(np.asarray(self.mask[g][r]), self.patch))


def load_sar_stats(path):
    s = json.load(open(path))
    return s['p01_db'], s['p99_db']


class BuildingDataset(Dataset):
    """(x_opt, x_sar, label, index); training augmentation: flips and 90-degree rotations."""

    def __init__(self, store, indices, sar_lo, sar_hi, augment=False):
        self.store, self.idx = store, np.asarray(indices)
        self.lo, self.hi, self.augment = sar_lo, sar_hi, augment

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, n):
        i = int(self.idx[n])
        o, s, m = self.store.raw(i)
        xo, xs = preprocess(o, s, m, self.lo, self.hi)
        if self.augment:
            k = int(torch.randint(0, 4, (1,)))
            flip_h, flip_v = bool(torch.randint(0, 2, (1,))), bool(torch.randint(0, 2, (1,)))
            xo, xs = np.rot90(xo, k, axes=(1, 2)), np.rot90(xs, k, axes=(1, 2))
            if flip_h:
                xo, xs = xo[:, :, ::-1], xs[:, :, ::-1]
            if flip_v:
                xo, xs = xo[:, ::-1], xs[:, ::-1]
        return (torch.from_numpy(np.ascontiguousarray(xo)), torch.from_numpy(np.ascontiguousarray(xs)),
                int(self.store.labels[i]), i)


class EpochSampler(Sampler):
    """Fixed number of random buildings per epoch (equal steps for both label budgets)."""

    def __init__(self, n_items, epoch_size, seed):
        self.n, self.size, self.seed, self.epoch = n_items, epoch_size, seed, 0

    def set_epoch(self, e):
        self.epoch = e

    def __iter__(self):
        rng = np.random.default_rng(self.seed * 1000 + self.epoch)
        if self.n >= self.size:
            idx = rng.permutation(self.n)[:self.size]
        else:
            idx = rng.integers(0, self.n, self.size)
        return iter(idx.tolist())

    def __len__(self):
        return self.size


def class_weights(labels, n_classes=3):
    """Class weights 1/sqrt(freq), mean 1."""
    freq = np.bincount(labels, minlength=n_classes).astype(np.float64)
    freq = np.maximum(freq, 1) / freq.sum()
    w = 1.0 / np.sqrt(freq)
    return (w / w.mean()).astype(np.float32)
