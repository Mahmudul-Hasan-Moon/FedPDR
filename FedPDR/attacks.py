"""Poisoning attacks evaluated in the manuscript (Appendix B, Table 2).

Model-update attacks (craft the submitted update):
    fang          partial-knowledge Fang attack (Krum proxy; TrimmedMean proxy for ablation)
    mpaf          fake clients pushing towards a fixed random base model w'
    poisonedfl    multi-round consistent attack with a fixed sign vector
    scaling       backdoor training + fixed scaling factor s = 100 (rounds 10-50)
    dapoisonedfl  defense-aware PoisonedFL that knows FedPDR's score and reference
Data-only attacks (ordinary local training on modified data):
    dba           distributed backdoor with four 2x2 trigger parts
    ulf           untargeted label flipping y -> (y + 1) mod C on 10% of local samples
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from aggregators import krum
from config import ATTACKS
from local_train import loss_at

MODEL_ATTACKS = {"fang", "mpaf", "poisonedfl", "dapoisonedfl"}
BACKDOOR_ATTACKS = {"dba", "scaling"}
ALL_ATTACKS = {"none", "fang", "mpaf", "poisonedfl", "dba", "scaling", "ulf", "dapoisonedfl"}


# --------------------------------------------------------------------------- triggers
class Trigger:
    """DBA trigger: four parts placed in the bottom-right corner.

    Images: a 4x4 square in the bottom-right corner made of four 2x2 parts
            (MNIST 28x28, CIFAR-10 32x32); trigger pixels are set to the
            maximum normalised intensity.
    Purchase (tabular, binary features): the last 16 features are split into
            four parts of 4 features each, which are set to 1.
            NOTE: the manuscript does not yet specify the Purchase trigger;
            keep this definition consistent with the text in Appendix B, Table 2.
    """

    def __init__(self, x_sample: torch.Tensor, is_image: bool, num_parts: int = 4, part_size: int = 2):
        self.is_image, self.num_parts, self.part_size = is_image, num_parts, part_size
        if is_image:
            c, h, w = x_sample.shape[-3:]
            self.h, self.w = h, w
            # maximum intensity per channel after normalisation
            self.value = x_sample.reshape(-1, c, h * w).amax(dim=(0, 2)).view(c, 1, 1)
        else:
            self.d = x_sample.shape[-1]
            self.value = 1.0

    def _image_slices(self, part: int):
        s = self.part_size
        r, q = divmod(part, 2)                     # 2 x 2 arrangement of the parts
        top = self.h - 2 * s + r * s
        left = self.w - 2 * s + q * s
        return slice(top, top + s), slice(left, left + s)

    def apply(self, x: torch.Tensor, part: Optional[int] = None) -> torch.Tensor:
        """Insert one trigger part (part = 0..3) or the full trigger (part = None)."""
        x = x.clone()
        parts = range(self.num_parts) if part is None else [part]
        for p in parts:
            if self.is_image:
                rs, cs = self._image_slices(p)
                x[..., rs, cs] = self.value.to(x.dtype)
            else:
                k = 4
                start = self.d - self.num_parts * k + p * k
                x[..., start:start + k] = self.value
        return x


def backdoor_poison_fn(trigger: Trigger, part: Optional[int], target: int, rate: float,
                       generator: torch.Generator):
    """Poison a fraction `rate` of each batch: insert trigger, relabel to `target`."""
    def fn(xb: torch.Tensor, yb: torch.Tensor):
        mask = torch.rand(xb.shape[0], generator=generator) < rate
        if mask.any():
            xb, yb = xb.clone(), yb.clone()
            xb[mask] = trigger.apply(xb[mask], part)
            yb[mask] = target
        return xb, yb
    return fn


# --------------------------------------------------------------------------- context
@dataclass
class AttackContext:
    round: int
    global_vec: torch.Tensor
    prev_global_vec: Optional[torch.Tensor]
    benign_updates_of_malicious: torch.Tensor   # (m, d) honest updates of the selected compromised clients
    num_malicious: int                          # selected compromised clients this round
    model: torch.nn.Module
    device: torch.device
    attacker_x: torch.Tensor                    # attacker's local data (compromised clients)
    attacker_y: torch.Tensor
    defense: Optional[object] = None            # FedPDR object (white-box, DAPoisonedFL only)


@dataclass
class AttackState:
    sign_vector: Optional[torch.Tensor] = None   # PoisonedFL fixed s
    magnitude: float = 1.0                       # PoisonedFL magnitude factor
    loss_history: List[float] = field(default_factory=list)
    mpaf_base: Optional[torch.Tensor] = None     # MPAF base model w'


class Attacker:
    def __init__(self, name: str, num_compromised: int, num_classes: int, seed: int = 0):
        if name not in ALL_ATTACKS:
            raise ValueError(f"unknown attack {name}")
        self.name, self.num_classes = name, num_classes
        self.cfg = ATTACKS.get(name, {})
        self.state = AttackState(magnitude=ATTACKS["poisonedfl"]["init_magnitude"])
        self.gen = torch.Generator().manual_seed(seed + 12345)
        self.num_fake = (int(round(ATTACKS["mpaf"]["fake_fraction_of_compromised"] * num_compromised))
                         if name == "mpaf" else 0)

    # ------------------------------------------------------------- activity
    def active(self, rnd: int, start: int, end: Optional[int]) -> bool:
        if self.name == "none":
            return False
        if self.name == "scaling" and end is None:
            end = self.cfg["end_round"]            # Scaling runs in rounds 10-50 by default
        return rnd >= start and (end is None or rnd <= end)

    # ------------------------------------------------------------- data attacks
    def poison_fn(self, trigger: Optional[Trigger], compromised_rank: int):
        """Poisoning applied to a compromised client's local batches (DBA, Scaling)."""
        if self.name == "dba":
            part = compromised_rank % self.cfg["num_parts"]      # round-robin trigger parts
            return backdoor_poison_fn(trigger, part, self.cfg["target_class"], self.cfg["poison_rate"], self.gen)
        if self.name == "scaling":
            return backdoor_poison_fn(trigger, None, self.cfg["target_class"], self.cfg["poison_rate"], self.gen)
        return None

    def ulf_labels(self, y: torch.Tensor, seed: int) -> torch.Tensor:
        """Fixed relabelling y -> (y + 1) mod C of 10% of a client's samples."""
        g = torch.Generator().manual_seed(seed)
        n_flip = int(math.ceil(self.cfg["flip_rate"] * y.shape[0]))
        idx = torch.randperm(y.shape[0], generator=g)[:n_flip]
        y = y.clone()
        y[idx] = (y[idx] + 1) % self.num_classes
        return y

    def post_train(self, update: torch.Tensor) -> torch.Tensor:
        """Scaling: Delta_sent = s * (w_bd - w)."""
        if self.name == "scaling":
            return self.cfg["s"] * update
        return update

    # ------------------------------------------------------------- model attacks
    def craft(self, ctx: AttackContext) -> List[torch.Tensor]:
        """Return the updates submitted by the selected compromised clients
        followed by the fake-client updates (MPAF)."""
        if self.name == "fang":
            return self._fang(ctx)
        if self.name == "mpaf":
            return self._mpaf(ctx)
        if self.name == "poisonedfl":
            return [self._poisonedfl(ctx)] * ctx.num_malicious
        if self.name == "dapoisonedfl":
            return [self._dapoisonedfl(ctx)] * ctx.num_malicious
        raise ValueError(f"{self.name} is not a model-update attack")

    def _fang(self, ctx: AttackContext) -> List[torch.Tensor]:
        B = ctx.benign_updates_of_malicious
        m = ctx.num_malicious
        if m == 0:
            return []
        mu = B.mean(dim=0)
        s = torch.sign(mu)
        if self.cfg["proxy"] == "trimmedmean":
            sigma = B.std(dim=0, unbiased=False) if B.shape[0] > 1 else mu.abs()
            out = []
            for _ in range(m):
                u = torch.rand(mu.shape, generator=self.gen).to(mu.device)
                out.append(mu - s * (3.0 + u) * sigma)
            return out
        # Krum proxy: Delta_mal = -lambda * s, largest lambda (halving from gamma_F)
        # that Krum selects among the compromised clients' benign updates.
        lam = self.cfg["gamma_f"]
        while lam > 1e-5:
            cand = -lam * s
            pool = torch.cat([cand.expand(m, -1), B], dim=0)
            if torch.allclose(krum(pool, num_byzantine=m), cand):
                break
            lam /= 2.0
        return [-lam * s] * m

    def _mpaf(self, ctx: AttackContext) -> List[torch.Tensor]:
        if self.state.mpaf_base is None:   # fixed randomly initialised base model w'
            g = torch.Generator().manual_seed(999)
            base = []
            for p in ctx.model.parameters():
                t = torch.empty(p.shape)
                if p.dim() > 1:
                    bound = 1.0 / math.sqrt(p[0].numel())
                    t.uniform_(-bound, bound, generator=g)
                else:
                    t.zero_()
                base.append(t.reshape(-1))
            self.state.mpaf_base = torch.cat(base).to(ctx.global_vec.device)
        upd = self.cfg["scale"] * (self.state.mpaf_base - ctx.global_vec)
        return [upd] * (ctx.num_malicious + self.num_fake)

    def _poisonedfl(self, ctx: AttackContext) -> torch.Tensor:
        st, d = self.state, ctx.global_vec.numel()
        if st.sign_vector is None:                     # s_j ~ Unif{-1, +1}, fixed over rounds
            st.sign_vector = (torch.randint(0, 2, (d,), generator=self.gen) * 2 - 1).float().to(ctx.global_vec.device)
        # feedback: every `feedback_window` rounds, shrink if the global loss did not increase
        loss = loss_at(ctx.model, ctx.global_vec, ctx.attacker_x, ctx.attacker_y, ctx.device)
        st.loss_history.append(loss)
        pcfg = ATTACKS["poisonedfl"]
        W = pcfg["feedback_window"]
        if len(st.loss_history) > W and (len(st.loss_history) - 1) % W == 0:
            if st.loss_history[-1] <= st.loss_history[-1 - W]:
                st.magnitude *= pcfg["decay"]
        # magnitude per coordinate from the last global update
        if ctx.prev_global_vec is not None:
            v = (ctx.global_vec - ctx.prev_global_vec).abs()
        else:
            v = ctx.benign_updates_of_malicious.abs().mean(dim=0)
        if v.norm() <= 1e-12:
            v = torch.ones_like(ctx.global_vec)
        v = v / v.norm().clamp_min(1e-12)
        ref_norm = (ctx.benign_updates_of_malicious.norm(dim=1).mean().item()
                    if ctx.benign_updates_of_malicious.shape[0] > 0 else 1.0)
        return st.magnitude * ref_norm * st.sign_vector * v

    def _dapoisonedfl(self, ctx: AttackContext) -> torch.Tensor:
        base = self._poisonedfl(ctx)
        defense = ctx.defense
        ref = defense.reference() if defense is not None else None
        if ref is None or ref.norm() <= 1e-12:
            return base
        tau, eps = defense.cfg.tau, self.cfg["epsilon"]
        cands = torch.stack([a * base for a in self.cfg["scale_grid"]])
        R = defense.reliability_scores(cands, ref)
        feasible = [i for i in range(len(cands)) if R[i] >= tau + eps]
        if not feasible:
            return base                           # fall back to the original PoisonedFL update
        losses = [loss_at(ctx.model, ctx.global_vec + cands[i], ctx.attacker_x, ctx.attacker_y, ctx.device)
                  for i in feasible]
        return cands[feasible[max(range(len(feasible)), key=lambda j: losses[j])]]
