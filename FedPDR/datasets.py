from __future__ import annotations

import csv
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


@dataclass
class DatasetBundle:
    train_dataset: Dataset
    test_dataset: Dataset
    num_classes: int
    input_channels: Optional[int] = None
    vocab_size: Optional[int] = None
    pad_idx: int = 0
    task_type: str = "image"  # image or text


class TokenizedTextDataset(Dataset):
    def __init__(self, sequences: List[List[int]], labels: List[int], max_len: int, pad_idx: int = 0):
        self.sequences = sequences
        self.labels = labels
        self.max_len = max_len
        self.pad_idx = pad_idx

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        seq = self.sequences[idx][: self.max_len]
        if len(seq) < self.max_len:
            seq = seq + [self.pad_idx] * (self.max_len - len(seq))
        return torch.tensor(seq, dtype=torch.long), int(self.labels[idx])


def simple_tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    return [tok for tok in text.split() if tok]


def build_vocab(texts: Sequence[str], min_freq: int = 2, max_vocab_size: int = 20000) -> Dict[str, int]:
    counter = Counter()
    for t in texts:
        counter.update(simple_tokenize(t))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, freq in counter.most_common(max_vocab_size - len(vocab)):
        if freq < min_freq:
            break
        vocab[word] = len(vocab)
    return vocab


def encode_texts(texts: Sequence[str], vocab: Dict[str, int]) -> List[List[int]]:
    unk = vocab["<unk>"]
    return [[vocab.get(tok, unk) for tok in simple_tokenize(t)] for t in texts]


def load_csv_text_dataset(path: str, text_col: str = "text", label_col: str = "label", test_ratio: float = 0.2, seed: int = 42, max_len: int = 128) -> DatasetBundle:
    texts: List[str] = []
    labels_raw: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row[text_col])
            labels_raw.append(row[label_col])
    label_map = {lbl: i for i, lbl in enumerate(sorted(set(labels_raw)))}
    labels = [label_map[lbl] for lbl in labels_raw]
    vocab = build_vocab(texts)
    sequences = encode_texts(texts, vocab)

    rng = np.random.default_rng(seed)
    indices = np.arange(len(labels))
    rng.shuffle(indices)
    split = int(len(indices) * (1 - test_ratio))
    tr_idx = indices[:split]
    te_idx = indices[split:]

    train_dataset = TokenizedTextDataset([sequences[i] for i in tr_idx], [labels[i] for i in tr_idx], max_len=max_len)
    test_dataset = TokenizedTextDataset([sequences[i] for i in te_idx], [labels[i] for i in te_idx], max_len=max_len)
    return DatasetBundle(train_dataset, test_dataset, len(label_map), vocab_size=len(vocab), pad_idx=0, task_type="text")


def load_image_dataset(name: str, root: str = "./data") -> DatasetBundle:
    name = name.lower()
    if name in {"mnist", "fashionmnist", "fashion-mnist"}:
        transform = transforms.Compose([transforms.ToTensor()])
        ds_cls = datasets.MNIST if name == "mnist" else datasets.FashionMNIST
        train_dataset = ds_cls(root=root, train=True, transform=transform, download=True)
        test_dataset = ds_cls(root=root, train=False, transform=transform, download=True)
        return DatasetBundle(train_dataset, test_dataset, num_classes=10, input_channels=1, task_type="image")
    elif name in {"cifar10", "cifar-10"}:
        transform_train = transforms.Compose([
            transforms.ToTensor(),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
        ])
        train_dataset = datasets.CIFAR10(root=root, train=True, transform=transform_train, download=True)
        test_dataset = datasets.CIFAR10(root=root, train=False, transform=transform_test, download=True)
        return DatasetBundle(train_dataset, test_dataset, num_classes=10, input_channels=3, task_type="image")
    else:
        raise ValueError(f"Unsupported image dataset: {name}")


def load_dataset(dataset_name: str, data_root: str = "./data", text_csv_path: Optional[str] = None) -> DatasetBundle:
    if dataset_name.lower() in {"mnist", "fashionmnist", "fashion-mnist", "cifar10", "cifar-10"}:
        return load_image_dataset(dataset_name, root=data_root)
    if dataset_name.lower() in {"csvtext", "textcsv", "text"}:
        if text_csv_path is None:
            raise ValueError("text_csv_path must be provided for text datasets.")
        return load_csv_text_dataset(text_csv_path)
    raise ValueError(f"Unknown dataset_name={dataset_name}")


def _get_targets(dataset: Dataset) -> List[int]:
    if hasattr(dataset, "targets"):
        targets = dataset.targets
        if isinstance(targets, list):
            return [int(x) for x in targets]
        return [int(x) for x in targets.tolist()]
    labels = []
    for i in range(len(dataset)):
        _, y = dataset[i]
        labels.append(int(y))
    return labels


def partition_dataset_iid(dataset: Dataset, num_clients: int, seed: int = 42) -> Dict[int, List[int]]:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(dataset))
    rng.shuffle(indices)
    splits = np.array_split(indices, num_clients)
    return {i: split.tolist() for i, split in enumerate(splits)}


def partition_dataset_dirichlet(dataset: Dataset, num_clients: int, alpha: float = 0.5, seed: int = 42) -> Dict[int, List[int]]:
    targets = np.array(_get_targets(dataset))
    num_classes = len(np.unique(targets))
    class_indices = [np.where(targets == y)[0] for y in range(num_classes)]
    rng = np.random.default_rng(seed)
    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        idx_c = class_indices[c].copy()
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(alpha=np.repeat(alpha, num_clients))
        proportions = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        splits = np.split(idx_c, proportions)
        for client_id, split in enumerate(splits):
            client_indices[client_id].extend(split.tolist())

    return {i: idxs for i, idxs in enumerate(client_indices)}


def make_client_loaders(
    dataset: Dataset,
    client_partitions: Dict[int, List[int]],
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
) -> Dict[int, DataLoader]:
    loaders: Dict[int, DataLoader] = {}
    for client_id, indices in client_partitions.items():
        subset = Subset(dataset, indices)
        loaders[client_id] = DataLoader(subset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return loaders


def make_test_loader(dataset: Dataset, batch_size: int = 128, num_workers: int = 0) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
