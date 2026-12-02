"""Evaluation metrics (Section 5.1.4): TACC, ASR, and the recovery metrics RR, RE, PRR, CPS."""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from utils import load_flat_params


@torch.no_grad()
def test_accuracy(model: nn.Module, vec: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
                  device: torch.device, batch_size: int = 1000) -> float:
    load_flat_params(model, vec)
    model.eval()
    correct = 0
    for i in range(0, x.shape[0], batch_size):
        xb, yb = x[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
        correct += (model(xb).argmax(dim=1) == yb).sum().item()
    return correct / x.shape[0]


@torch.no_grad()
def attack_success_rate(model: nn.Module, vec: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
                        trigger, target: int, device: torch.device, batch_size: int = 1000) -> float:
    """Fraction of non-target test samples with the full trigger classified as `target`."""
    keep = y != target
    x = trigger.apply(x[keep], part=None)
    load_flat_params(model, vec)
    model.eval()
    hits = 0
    for i in range(0, x.shape[0], batch_size):
        hits += (model(x[i:i + batch_size].to(device)).argmax(dim=1) == target).sum().item()
    return hits / max(x.shape[0], 1)


# ------------------------------------------------------------------ recovery metrics
def recovery_rounds(acc: Sequence[float], acc_clean: Sequence[float], t_s: int,
                    tol: float = 0.01) -> Optional[int]:
    """RR = min{t : Acc(w^{t_s+t}) >= Acc(w_clean^{t_s+t}) - tol}; None if never reached."""
    for t in range(len(acc) - t_s):
        if acc[t_s + t] >= acc_clean[t_s + t] - tol:
            return t
    return None


def recovery_error(w_recovered: torch.Tensor, w_clean: torch.Tensor) -> float:
    """RE = ||w_recovered - w_clean||_2."""
    return torch.norm(w_recovered - w_clean).item()


def performance_restoration_ratio(acc_full: float, acc_poisoned: float, acc_clean: float) -> float:
    """PRR (%) = (Acc_full - Acc_poisoned) / (Acc_clean - Acc_poisoned) * 100."""
    denom = acc_clean - acc_poisoned
    return float("nan") if abs(denom) < 1e-12 else 100.0 * (acc_full - acc_poisoned) / denom


def contamination_persistence(acc_recovered: Sequence[float], acc_clean: Sequence[float],
                              t_s: int, K: int) -> float:
    """CPS = sum_{t=t_s}^{t_s+K} |Acc_clean^t - Acc_recovered^t|."""
    end = min(t_s + K, len(acc_recovered) - 1, len(acc_clean) - 1)
    return float(sum(abs(acc_clean[t] - acc_recovered[t]) for t in range(t_s, end + 1)))
