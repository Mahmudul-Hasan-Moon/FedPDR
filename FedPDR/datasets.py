"""Datasets, Dirichlet non-IID partitioning and data loaders.

MNIST and CIFAR-10 are downloaded by torchvision. Purchase must be placed in
<data_root>/purchase/ either as
  * dataset_purchase       : the standard comma-separated file, one sample per line,
                             "label,f1,...,f600" with labels 1..100, or
  * purchase.npz           : arrays X (n, 600) and y (n,) with labels 0..99.
The first 180,000 samples (after a fixed shuffle) are used for training and the
remaining 17,324 for testing.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset


@dataclass
class DataBundle:
    name: str
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    num_classes: int
    is_image: bool


def _torchvision_to_tensors(ds, mean, std):
    x = torch.tensor(np.asarray(ds.data), dtype=torch.float32) / 255.0
    if x.dim() == 3:                    # MNIST: (n, 28, 28) -> (n, 1, 28, 28)
        x = x.unsqueeze(1)
    else:                               # CIFAR: (n, 32, 32, 3) -> (n, 3, 32, 32)
        x = x.permute(0, 3, 1, 2)
    mean = torch.tensor(mean).view(1, -1, 1, 1)
    std = torch.tensor(std).view(1, -1, 1, 1)
    return (x - mean) / std, torch.tensor(np.asarray(ds.targets), dtype=torch.long)


def load_dataset(name: str, root: str = "./data", seed: int = 0) -> DataBundle:
    if name in ("mnist", "cifar10"):
        from torchvision import datasets
        if name == "mnist":
            cls, mean, std = datasets.MNIST, (0.1307,), (0.3081,)
        else:
            cls, mean, std = datasets.CIFAR10, (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        tr = cls(root, train=True, download=True)
        te = cls(root, train=False, download=True)
        xtr, ytr = _torchvision_to_tensors(tr, mean, std)
        xte, yte = _torchvision_to_tensors(te, mean, std)
        return DataBundle(name, xtr, ytr, xte, yte, 10, True)

    if name == "purchase":
        d = os.path.join(root, "purchase")
        npz, raw = os.path.join(d, "purchase.npz"), os.path.join(d, "dataset_purchase")
        if os.path.exists(npz):
            arr = np.load(npz)
            X, y = arr["X"].astype(np.float32), arr["y"].astype(np.int64)
        elif os.path.exists(raw):
            data = np.loadtxt(raw, delimiter=",", dtype=np.float32)
            X, y = data[:, 1:], data[:, 0].astype(np.int64) - 1
        else:
            raise FileNotFoundError(f"Place purchase.npz or dataset_purchase in {d}")
        perm = np.random.RandomState(seed).permutation(len(y))
        X, y = X[perm], y[perm]
        n_train = 180_000
        return DataBundle(name, torch.from_numpy(X[:n_train]), torch.from_numpy(y[:n_train]),
                          torch.from_numpy(X[n_train:]), torch.from_numpy(y[n_train:]), 100, False)

    raise ValueError(f"unknown dataset {name}")


def dirichlet_partition(labels: torch.Tensor, num_clients: int, alpha: float,
                        seed: int = 0, min_size: int = 2) -> List[np.ndarray]:
    """Label-skewed non-IID partition: each class is split across clients ~ Dir(alpha)."""
    rng = np.random.RandomState(seed)
    y = labels.numpy()
    if len(y) < num_clients * min_size:
        raise ValueError("not enough samples for the requested number of clients")
    parts: List[List[int]] = [[] for _ in range(num_clients)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        p = rng.dirichlet(alpha * np.ones(num_clients))
        cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
        for k, chunk in enumerate(np.split(idx, cuts)):
            parts[k].extend(chunk.tolist())
    # With small alpha some clients can receive (almost) no data; move samples
    # from the largest clients so that every client holds at least `min_size`.
    for k in range(num_clients):
        while len(parts[k]) < min_size:
            donor = max(range(num_clients), key=lambda j: len(parts[j]))
            parts[k].append(parts[donor].pop())
    return [np.array(rng.permutation(p), dtype=np.int64) for p in parts]


def client_datasets(bundle: DataBundle, parts: List[np.ndarray]) -> Dict[int, TensorDataset]:
    return {k: TensorDataset(bundle.x_train[idx].clone(), bundle.y_train[idx].clone())
            for k, idx in enumerate(parts)}


def make_loader(ds: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)
