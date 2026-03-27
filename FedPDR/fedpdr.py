from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import math

import torch
from torch import Tensor

StateDict = Mapping[str, Tensor]


@dataclass
class FedPDRConfig:
    history_size: int = 5
    lambda_dev: float = 1.0
    detection_threshold: float = 0.05
    recovery_threshold: float = 1.25
    recovery_beta: float = 0.5
    eps: float = 1e-12
    device: Union[str, torch.device] = "cpu"
    dtype: torch.dtype = torch.float32
    ignore_non_trainable: bool = True
    adaptive_recovery_threshold: bool = True
    clamp_negative_consistency: bool = True
    min_retained_clients: int = 2
    fallback_topk: int = 2
    normalize_weights: bool = True


@dataclass
class ClientScore:
    client_id: Any
    consistency: float
    deviation: float
    reliability: float
    weight: float


@dataclass
class FedPDRRoundOutput:
    new_global_state: Dict[str, Tensor]
    aggregated_update_vector: Tensor
    corrected_update_vector: Tensor
    historical_reference_vector: Tensor
    global_deviation: float
    recovery_applied: bool
    client_scores: List[ClientScore] = field(default_factory=list)
    retained_client_ids: List[Any] = field(default_factory=list)


def _is_float_tensor(x: Tensor) -> bool:
    return torch.is_floating_point(x)


def _filter_state_dict(state_dict: StateDict, ignore_non_trainable: bool = True) -> Dict[str, Tensor]:
    filtered: Dict[str, Tensor] = {}
    for k, v in state_dict.items():
        if not isinstance(v, Tensor):
            continue
        if ignore_non_trainable and not _is_float_tensor(v):
            continue
        filtered[k] = v.detach().clone()
    return filtered


def flatten_state_dict(
    state_dict: StateDict,
    keys: Optional[Sequence[str]] = None,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
    ignore_non_trainable: bool = True,
) -> Tuple[Tensor, List[str], List[torch.Size]]:
    sd = _filter_state_dict(state_dict, ignore_non_trainable=ignore_non_trainable)
    used_keys = list(sd.keys()) if keys is None else [k for k in keys if k in sd]
    if len(used_keys) == 0:
        raise ValueError("No valid floating-point tensors found in state_dict.")
    flat_parts: List[Tensor] = []
    shapes: List[torch.Size] = []
    for k in used_keys:
        t = sd[k].to(device=device, dtype=dtype).contiguous()
        shapes.append(t.shape)
        flat_parts.append(t.view(-1))
    return torch.cat(flat_parts, dim=0), used_keys, shapes


def unflatten_vector_to_state_dict(
    vector: Tensor,
    reference_state_dict: StateDict,
    keys: Sequence[str],
    shapes: Sequence[torch.Size],
) -> Dict[str, Tensor]:
    out: Dict[str, Tensor] = {k: v.detach().clone() for k, v in reference_state_dict.items()}
    pointer = 0
    for k, shape in zip(keys, shapes):
        numel = math.prod(shape)
        chunk = vector[pointer:pointer + numel].view(shape)
        out[k] = chunk.to(device=reference_state_dict[k].device, dtype=reference_state_dict[k].dtype).clone()
        pointer += numel
    if pointer != vector.numel():
        raise ValueError(f"Unflattening mismatch: consumed {pointer}, vector has {vector.numel()}.")
    return out


def apply_update_to_state_dict(global_state: StateDict, update_vector: Tensor, keys: Sequence[str], shapes: Sequence[torch.Size]) -> Dict[str, Tensor]:
    global_vec, _, _ = flatten_state_dict(
        global_state, keys=keys, device=update_vector.device, dtype=update_vector.dtype, ignore_non_trainable=True
    )
    new_vec = global_vec + update_vector
    return unflatten_vector_to_state_dict(new_vec, global_state, keys, shapes)


class FedPDRDefense:
    def __init__(self, config: FedPDRConfig):
        self.cfg = config
        self.history: Deque[Tensor] = deque(maxlen=config.history_size)
        self.keys: Optional[List[str]] = None
        self.shapes: Optional[List[torch.Size]] = None

    def reset(self) -> None:
        self.history.clear()
        self.keys = None
        self.shapes = None

    def _ensure_structure_from_global_state(self, global_state: StateDict) -> None:
        if self.keys is None or self.shapes is None:
            _, self.keys, self.shapes = flatten_state_dict(
                global_state, device=self.cfg.device, dtype=self.cfg.dtype, ignore_non_trainable=self.cfg.ignore_non_trainable
            )

    def _flatten_update_from_local_and_global(self, local_state: StateDict, global_state: StateDict) -> Tensor:
        self._ensure_structure_from_global_state(global_state)
        assert self.keys is not None
        local_vec, _, _ = flatten_state_dict(local_state, keys=self.keys, device=self.cfg.device, dtype=self.cfg.dtype, ignore_non_trainable=self.cfg.ignore_non_trainable)
        global_vec, _, _ = flatten_state_dict(global_state, keys=self.keys, device=self.cfg.device, dtype=self.cfg.dtype, ignore_non_trainable=self.cfg.ignore_non_trainable)
        return local_vec - global_vec

    def _build_reference(self) -> Tensor:
        assert self.shapes is not None
        total_dim = sum(math.prod(s) for s in self.shapes)
        if len(self.history) == 0:
            return torch.zeros(total_dim, device=self.cfg.device, dtype=self.cfg.dtype)
        return torch.stack(list(self.history), dim=0).mean(dim=0)

    def _compute_consistency(self, update: Tensor, reference: Tensor) -> Tensor:
        ref_norm = torch.norm(reference)
        upd_norm = torch.norm(update)
        if ref_norm <= self.cfg.eps or upd_norm <= self.cfg.eps:
            return torch.tensor(1.0, device=update.device, dtype=update.dtype)
        cos = torch.dot(update, reference) / (upd_norm * ref_norm + self.cfg.eps)
        if self.cfg.clamp_negative_consistency:
            cos = torch.clamp(cos, min=0.0)
        return cos

    def _compute_reliability(self, update: Tensor, reference: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        consistency = self._compute_consistency(update, reference)
        deviation = torch.norm(update - reference)
        reliability = consistency * torch.exp(-self.cfg.lambda_dev * deviation)
        return consistency, deviation, reliability

    def _adaptive_recovery_gamma(self) -> float:
        if len(self.history) == 0:
            return self.cfg.recovery_threshold
        norms = torch.tensor([torch.norm(u).item() for u in self.history], device=self.cfg.device, dtype=self.cfg.dtype)
        return self.cfg.recovery_threshold * max(torch.mean(norms).item(), self.cfg.eps)

    def defend_from_local_states(self, global_state: StateDict, client_local_states: Sequence[StateDict], client_ids: Optional[Sequence[Any]] = None) -> FedPDRRoundOutput:
        updates = [self._flatten_update_from_local_and_global(local_state, global_state) for local_state in client_local_states]
        return self.defend_from_update_vectors(global_state, updates, client_ids)

    def defend_from_update_vectors(self, global_state: StateDict, client_updates: Sequence[Tensor], client_ids: Optional[Sequence[Any]] = None) -> FedPDRRoundOutput:
        self._ensure_structure_from_global_state(global_state)
        assert self.keys is not None and self.shapes is not None
        if len(client_updates) == 0:
            raise ValueError("client_updates must contain at least one update vector.")
        if client_ids is None:
            client_ids = list(range(len(client_updates)))
        if len(client_ids) != len(client_updates):
            raise ValueError("client_ids and client_updates must have the same length.")

        updates = [u.detach().to(device=self.cfg.device, dtype=self.cfg.dtype).clone() for u in client_updates]
        reference = self._build_reference()

        raw_scores: List[Tuple[Any, Tensor, Tensor, Tensor]] = []
        for cid, update in zip(client_ids, updates):
            if torch.norm(reference) <= self.cfg.eps:
                c = torch.tensor(1.0, device=self.cfg.device, dtype=self.cfg.dtype)
                d = torch.tensor(0.0, device=self.cfg.device, dtype=self.cfg.dtype)
                r = torch.tensor(1.0, device=self.cfg.device, dtype=self.cfg.dtype)
            else:
                c, d, r = self._compute_reliability(update, reference)
            raw_scores.append((cid, c, d, r))

        weights: List[float] = []
        client_scores: List[ClientScore] = []
        for cid, c, d, r in raw_scores:
            w = float(r.item()) if float(r.item()) >= self.cfg.detection_threshold else 0.0
            weights.append(w)
            client_scores.append(ClientScore(cid, float(c.item()), float(d.item()), float(r.item()), w))

        retained_count = sum(1 for w in weights if w > 0.0)
        if retained_count < self.cfg.min_retained_clients:
            topk = min(self.cfg.fallback_topk, len(weights))
            sorted_idx = sorted(range(len(client_scores)), key=lambda i: client_scores[i].reliability, reverse=True)[:topk]
            new_weights = [0.0] * len(weights)
            for i in sorted_idx:
                new_weights[i] = max(client_scores[i].reliability, self.cfg.eps)
            weights = new_weights
            for i, cs in enumerate(client_scores):
                cs.weight = weights[i]

        weight_tensor = torch.tensor(weights, device=self.cfg.device, dtype=self.cfg.dtype)
        if self.cfg.normalize_weights:
            denom = torch.sum(weight_tensor)
            if denom <= self.cfg.eps:
                weight_tensor = torch.ones_like(weight_tensor) / len(weight_tensor)
            else:
                weight_tensor = weight_tensor / denom
        else:
            if torch.sum(weight_tensor) <= self.cfg.eps:
                weight_tensor = torch.ones_like(weight_tensor) / len(weight_tensor)
        for i, cs in enumerate(client_scores):
            cs.weight = float(weight_tensor[i].item())

        aggregated_update = torch.zeros_like(updates[0])
        for alpha, update in zip(weight_tensor, updates):
            aggregated_update = aggregated_update + alpha * update

        if self.cfg.adaptive_recovery_threshold:
            gamma = self._adaptive_recovery_gamma()
        else:
            gamma = self.cfg.recovery_threshold

        if torch.norm(reference) <= self.cfg.eps:
            corrected_update = aggregated_update.clone()
            global_deviation = 0.0
            recovery_applied = False
        else:
            global_deviation = float(torch.norm(aggregated_update - reference).item())
            if global_deviation > gamma:
                corrected_update = (1.0 - self.cfg.recovery_beta) * aggregated_update + self.cfg.recovery_beta * reference
                recovery_applied = True
            else:
                corrected_update = aggregated_update.clone()
                recovery_applied = False

        self.history.append(corrected_update.detach().clone())
        new_global_state = apply_update_to_state_dict(global_state, corrected_update, self.keys, self.shapes)
        retained_client_ids = [cs.client_id for cs in client_scores if cs.weight > 0.0]

        return FedPDRRoundOutput(
            new_global_state=new_global_state,
            aggregated_update_vector=aggregated_update,
            corrected_update_vector=corrected_update,
            historical_reference_vector=reference,
            global_deviation=global_deviation,
            recovery_applied=recovery_applied,
            client_scores=client_scores,
            retained_client_ids=retained_client_ids,
        )
