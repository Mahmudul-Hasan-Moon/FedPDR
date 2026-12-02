"""Model architectures from Section 5.1.2 of the manuscript."""
from __future__ import annotations

import torch.nn as nn


class MnistCNN(nn.Module):
    """Two 3x3 conv layers (30, 50 channels) + ReLU + 2x2 max-pool, FC-100, 10 classes."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 30, 3), nn.ReLU(), nn.MaxPool2d(2),   # 28 -> 26 -> 13
            nn.Conv2d(30, 50, 3), nn.ReLU(), nn.MaxPool2d(2),  # 13 -> 11 -> 5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(50 * 5 * 5, 100), nn.ReLU(), nn.Linear(100, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))  # softmax is applied inside the loss


class CifarCNN(nn.Module):
    """Two 3x3 conv layers (32, 64 channels) + ReLU + 2x2 max-pool, FC-512, 10 classes."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32 -> 16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16 -> 8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 8 * 8, 512), nn.ReLU(), nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class PurchaseMLP(nn.Module):
    """One hidden layer with 1,024 Tanh units (as in MPAF), 100 classes."""

    def __init__(self, in_features: int = 600, num_classes: int = 100):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_features, 1024), nn.Tanh(), nn.Linear(1024, num_classes))

    def forward(self, x):
        return self.net(x)


def build_model(dataset: str) -> nn.Module:
    if dataset == "mnist":
        return MnistCNN()
    if dataset == "cifar10":
        return CifarCNN()
    if dataset == "purchase":
        return PurchaseMLP()
    raise ValueError(f"unknown dataset {dataset}")
