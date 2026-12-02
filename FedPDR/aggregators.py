"""Simple baseline aggregation rules on stacked flat updates U of shape (n, d)."""
from __future__ import annotations

import torch


def fedavg(U: torch.Tensor) -> torch.Tensor:
    return U.mean(dim=0)


def median(U: torch.Tensor) -> torch.Tensor:
    return U.median(dim=0).values


def trimmed_mean(U: torch.Tensor, trim_ratio: float = 0.2) -> torch.Tensor:
    n = U.shape[0]
    k = min(int(trim_ratio * n), (n - 1) // 2)
    if k == 0:
        return U.mean(dim=0)
    S = U.sort(dim=0).values
    return S[k:n - k].mean(dim=0)


def krum(U: torch.Tensor, num_byzantine: int) -> torch.Tensor:
    """Return the update with the smallest sum of squared distances to its n - f - 2 nearest neighbours."""
    n = U.shape[0]
    if n == 1:
        return U[0]
    k = max(1, n - num_byzantine - 2)
    D = torch.cdist(U, U) ** 2
    scores = D.sort(dim=1).values[:, 1:k + 1].sum(dim=1)
    return U[scores.argmin()]
