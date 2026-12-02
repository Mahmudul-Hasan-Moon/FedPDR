"""Local client training. Returns the flat model update Delta_k^t = w_k^t - w^t."""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import flatten_params, load_flat_params

PoisonFn = Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]


def local_update(model: nn.Module, global_vec: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
                 epochs: int, lr: float, batch_size: int, device: torch.device,
                 momentum: float = 0.0, poison_fn: Optional[PoisonFn] = None,
                 generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Train `model` (initialised to `global_vec`) on (x, y) with SGD; return w_k - w."""
    load_flat_params(model, global_vec)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    n = x.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, generator=generator)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = x[idx], y[idx]
            if poison_fn is not None:
                xb, yb = poison_fn(xb, yb)
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
    return flatten_params(model) - global_vec


@torch.no_grad()
def loss_at(model: nn.Module, vec: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
            device: torch.device, batch_size: int = 512) -> float:
    """Average cross-entropy of the model with parameters `vec` on (x, y)."""
    load_flat_params(model, vec)
    model.eval()
    total, n = 0.0, 0
    for i in range(0, x.shape[0], batch_size):
        xb, yb = x[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
        total += F.cross_entropy(model(xb), yb, reduction="sum").item()
        n += xb.shape[0]
    return total / max(n, 1)
