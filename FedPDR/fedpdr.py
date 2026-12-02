"""FedPDR: poisoning detection, reliability-weighted aggregation, and recovery.

Implements Section 3 of the manuscript and Algorithms 1-2:

* Round t = 0: geometric-median bootstrap,
      Delta_hat^0 = GeoMed(U^0),  Delta_tilde^0 = Delta_hat^0            (Eq. 9)
* Round t >= 1:
      reference  Delta_hat^t = mean of the last min(t, H) corrected updates  (Eqs. 10-11)
      C_k = cos(Delta_k, Delta_hat),  D_k = ||Delta_k - Delta_hat||          (Eqs. 12-13)
      R_k = [C_k]_+ * exp(-lambda * D_k)                                     (Eq. 14)
      alpha_k = R_k if R_k >= tau else 0, normalized over I^t                (Eqs. 15-16)
      Delta^t = sum_k alpha_k Delta_k                                        (Eq. 17)
      G^t = ||Delta^t - Delta_hat^t||                                        (Eq. 18)
      gamma^t = gamma * mean(||Delta_tilde^{t-i}||, i = 1..min(t, H))        (Eq. 19)
      Delta_tilde^t = (1-beta) Delta^t + beta Delta_hat^t  if G^t > gamma^t   (Eq. 20)
                    = Delta^t                              otherwise          (Eq. 21)
* Fallbacks: if ||Delta_hat^t|| = 0, or no update passes tau, the server uses
  Delta_tilde^t = GeoMed(U^t) for that round.

All updates are flat 1-D tensors (see utils.flatten_params).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Sequence

import torch
from torch import Tensor


def geometric_median(points: Tensor, max_iter: int = 100, tol: float = 1e-6,
                     eps: float = 1e-8) -> Tensor:
    """Weiszfeld's algorithm for argmin_v sum_i ||points_i - v||_2.

    points: tensor of shape (n, d).
    """
    if points.dim() != 2 or points.shape[0] == 0:
        raise ValueError("points must have shape (n, d) with n >= 1")
    if points.shape[0] == 1:
        return points[0].clone()
    median = points.mean(dim=0)
    for _ in range(max_iter):
        dist = torch.norm(points - median, dim=1).clamp_min(eps)
        weights = 1.0 / dist
        new_median = (weights[:, None] * points).sum(dim=0) / weights.sum()
        if torch.norm(new_median - median) <= tol * max(1.0, torch.norm(median).item()):
            median = new_median
            break
        median = new_median
    return median


@dataclass
class FedPDRConfig:
    H: int = 5              # history window
    lam: float = 0.5        # deviation sensitivity (lambda)
    tau: float = 0.5        # detection threshold
    gamma: float = 0.05     # recovery-threshold multiplier
    beta: float = 0.5       # recovery coefficient
    eps: float = 1e-12


@dataclass
class RoundLog:
    round: int
    mode: str                         # "bootstrap" | "fedpdr" | "geomed_fallback"
    reliability: List[float] = field(default_factory=list)
    weights: List[float] = field(default_factory=list)
    num_retained: int = 0
    global_deviation: Optional[float] = None   # G^t
    gamma_t: Optional[float] = None            # adaptive recovery threshold
    recovery_applied: bool = False


class FedPDR:
    """Server-side FedPDR defense. Call `aggregate` once per round."""

    def __init__(self, cfg: FedPDRConfig):
        if cfg.H < 1:
            raise ValueError("H must be >= 1")
        if not 0.0 <= cfg.beta <= 1.0:
            raise ValueError("beta must lie in [0, 1]")
        self.cfg = cfg
        self.history: Deque[Tensor] = deque(maxlen=cfg.H)  # corrected updates
        self.t = 0
        self.last_log: Optional[RoundLog] = None

    # ----------------------------------------------------------------- state
    def reference(self) -> Optional[Tensor]:
        """Historical reference Delta_hat^t (Eqs. 10-11); None before round 1."""
        if len(self.history) == 0:
            return None
        return torch.stack(list(self.history)).mean(dim=0)

    def adaptive_gamma(self) -> float:
        """gamma^t = gamma * mean norm of the corrected updates in the window (Eq. 19)."""
        norms = [torch.norm(u).item() for u in self.history]
        return self.cfg.gamma * (sum(norms) / len(norms))

    # ---------------------------------------------------------------- scores
    def reliability_scores(self, updates: Tensor, reference: Tensor) -> Tensor:
        """R_k = [C_k]_+ exp(-lambda D_k); updates with zero norm get R_k = 0."""
        ref_norm = torch.norm(reference)
        upd_norm = torch.norm(updates, dim=1)
        cos = (updates @ reference) / (upd_norm * ref_norm).clamp_min(self.cfg.eps)
        cos = torch.where(upd_norm > self.cfg.eps, cos, torch.zeros_like(cos))
        dev = torch.norm(updates - reference[None, :], dim=1)
        return cos.clamp_min(0.0) * torch.exp(-self.cfg.lam * dev)

    # ------------------------------------------------------------- aggregate
    def aggregate(self, updates: Sequence[Tensor] | Tensor) -> Tensor:
        """Return the corrected global update Delta_tilde^t for the received updates U^t."""
        U = updates if isinstance(updates, Tensor) else torch.stack(list(updates))
        if U.dim() != 2 or U.shape[0] == 0:
            raise ValueError("updates must be a non-empty (n, d) tensor or list of 1-D tensors")

        reference = self.reference()

        # Round t = 0 (or a zero-norm reference): geometric-median bootstrap / fallback.
        if reference is None or torch.norm(reference) <= self.cfg.eps:
            corrected = geometric_median(U)
            self.last_log = RoundLog(self.t, "bootstrap" if self.t == 0 else "geomed_fallback")
            return self._finish(corrected)

        R = self.reliability_scores(U, reference)
        w = torch.where(R >= self.cfg.tau, R, torch.zeros_like(R))
        log = RoundLog(self.t, "fedpdr", R.tolist(), [], int((w > 0).sum().item()))

        # No update passes the detection threshold: GeoMed fallback.
        if w.sum() <= self.cfg.eps:
            log.mode = "geomed_fallback"
            log.weights = [0.0] * len(R)
            self.last_log = log
            return self._finish(geometric_median(U))

        alpha = w / w.sum()                               # Eq. 16
        aggregated = (alpha[:, None] * U).sum(dim=0)      # Eq. 17
        G = torch.norm(aggregated - reference).item()     # Eq. 18
        gamma_t = self.adaptive_gamma()                   # Eq. 19
        if self.cfg.beta > 0 and G > gamma_t:             # Eq. 20 (beta = 0 disables recovery)
            corrected = (1.0 - self.cfg.beta) * aggregated + self.cfg.beta * reference
            log.recovery_applied = True
        else:                                             # Eq. 21
            corrected = aggregated
        log.weights, log.global_deviation, log.gamma_t = alpha.tolist(), G, gamma_t
        self.last_log = log
        return self._finish(corrected)

    def _finish(self, corrected: Tensor) -> Tensor:
        self.history.append(corrected.detach().clone())
        self.t += 1
        return corrected
