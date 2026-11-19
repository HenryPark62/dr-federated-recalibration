"""Manifest-based data loading, per-site stratified 5-fold splits, and in-memory batching.

All images are pre-resized to 224x224 (scripts/03_cache_images.py) and held in RAM as one uint8 array
(~3 GB for 20,444 images). Augmentation (horizontal flip, rotation within +-10 degrees) and ImageNet
normalization run on the GPU, so no DataLoader worker processes are needed.
"""
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def cache_path(cache_dir, dataset, split, image_path):
    stem = os.path.splitext(os.path.basename(str(image_path)))[0]
    return Path(cache_dir) / dataset / str(split) / f"{stem}.png"


def load_manifest(manifest, cache_dir):
    df = pd.read_csv(manifest)
    df = df[(df["ok"] == True) & df["grade"].between(0, 4)].copy()  # noqa: E712
    df["label"] = df["grade"].astype(int)
    df["path"] = [str(cache_path(cache_dir, d, s, p)) for d, s, p in zip(df["dataset"], df["split"], df["image_path"])]
    missing = (~df["path"].map(os.path.exists)).sum()
    if missing:
        raise FileNotFoundError(f"{missing} cached images missing; run scripts/03_cache_images.py")
    # deterministic order so folds are reproducible on any machine
    df = df.sort_values(["dataset", "split", "image_path"]).reset_index(drop=True)
    df["row"] = np.arange(len(df))
    return df


def load_array(df, cache_dir):
    """uint8 array (N,224,224,3) aligned with df['row']; built once from the PNG cache, then reused."""
    npy = Path(cache_dir).with_suffix(".npy")
    idx = Path(cache_dir).with_name(Path(cache_dir).name + "_index.txt")
    paths = df["path"].tolist()
    if npy.exists() and idx.exists() and idx.read_text(encoding="utf-8").splitlines() == paths:
        return np.load(npy)
    with ThreadPoolExecutor(16) as ex:
        arr = np.stack(list(ex.map(lambda p: np.asarray(Image.open(p).convert("RGB")), paths)))
    np.save(npy, arr)
    idx.write_text("\n".join(paths), encoding="utf-8")
    return arr


def site_folds(df_site, n_splits, seed):
    """Stratified K folds for one site. Returns list of (train_df, val_df)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(df_site.iloc[tr].reset_index(drop=True), df_site.iloc[va].reset_index(drop=True))
            for tr, va in skf.split(np.zeros(len(df_site)), df_site["label"].values)]


def pooled_holdout(df, sites, val_ratio, seed):
    """Per-site stratified train/val split, pooled (backbone selection only)."""
    tr, va = [], []
    for s in sites:
        d = df[df["dataset"] == s]
        a, b = train_test_split(d, test_size=val_ratio, stratify=d["label"], random_state=seed)
        tr.append(a)
        va.append(b)
    return pd.concat(tr).reset_index(drop=True), pd.concat(va).reset_index(drop=True)


def gpu_augment(x, gen):
    """Random horizontal flip and rotation in [-10, 10] degrees (nearest, zero fill), like torchvision."""
    b = x.shape[0]
    flip = torch.rand(b, generator=gen) < 0.5
    ang = (torch.rand(b, generator=gen) * 20 - 10) * math.pi / 180
    x = torch.where(flip.to(x.device).view(b, 1, 1, 1), x.flip(-1), x)
    cos, sin = torch.cos(ang), torch.sin(ang)
    mat = torch.stack([torch.stack([cos, -sin, torch.zeros(b)], 1), torch.stack([sin, cos, torch.zeros(b)], 1)], 1)
    grid = F.affine_grid(mat.to(x.device, x.dtype), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="nearest", padding_mode="zeros", align_corners=False)


class Split:
    """A set of rows of the in-memory image array, iterated in GPU batches."""

    def __init__(self, arr, df, name=""):
        self.arr = arr
        self.rows = df["row"].to_numpy()
        self.labels = df["label"].to_numpy().astype(np.int64)
        self.name = name

    def __len__(self):
        return len(self.rows)

    def batches(self, bs, dev, train=False, gen=None):
        order = torch.randperm(len(self), generator=gen).numpy() if train else np.arange(len(self))
        mean, std = MEAN.to(dev), STD.to(dev)
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            x = torch.from_numpy(self.arr[self.rows[b]]).to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
            if train:
                x = gpu_augment(x, gen)
            yield (x - mean) / std, torch.from_numpy(self.labels[b]).to(dev, non_blocking=True)


def class_prior(labels, k=5):
    c = np.bincount(np.asarray(labels, dtype=int), minlength=k).astype(float)
    return c / c.sum()
