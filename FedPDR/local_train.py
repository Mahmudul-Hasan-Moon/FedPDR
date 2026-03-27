from __future__ import annotations

from copy import deepcopy
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def train_one_client(
    global_model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    local_epochs: int = 1,
    lr: float = 0.01,
    optimizer_name: str = "sgd",
    momentum: float = 0.9,
    weight_decay: float = 0.0,
    attack: Optional[Dict] = None,
) -> nn.Module:
    """
    Local client training with optional poisoning.

    Supported attacks
    -----------------
    None
    {'type': 'sign_flip', 'scale': 5.0}
    {'type': 'gaussian_noise', 'std': 0.1}
    {'type': 'model_replacement', 'scale': 5.0}
    {'type': 'targeted_label_flip', 'source_label': 1, 'target_label': 7}
    """
    model = deepcopy(global_model).to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()

    if optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)

    attack_type = None if attack is None else attack.get("type", None)
    source_label = None if attack is None else attack.get("source_label", None)
    target_label = None if attack is None else attack.get("target_label", None)

    for _ in range(local_epochs):
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            if attack_type == "targeted_label_flip":
                if source_label is not None and target_label is not None:
                    y = torch.where(y == source_label, torch.full_like(y, target_label), y)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

    if attack_type is not None:
        _apply_post_training_attack(model, global_model, attack, device)
    return model.cpu()


def _apply_post_training_attack(local_model: nn.Module, global_model: nn.Module, attack: Dict, device: torch.device) -> None:
    attack_type = attack.get("type", None)
    if attack_type is None:
        return
    local_sd = local_model.state_dict()
    global_sd = global_model.state_dict()

    if attack_type == "sign_flip":
        scale = float(attack.get("scale", 5.0))
        for k in local_sd:
            if torch.is_floating_point(local_sd[k]):
                update = local_sd[k] - global_sd[k].cpu()
                local_sd[k] = global_sd[k].cpu() - scale * update

    elif attack_type == "gaussian_noise":
        std = float(attack.get("std", 0.05))
        for k in local_sd:
            if torch.is_floating_point(local_sd[k]):
                noise = torch.randn_like(local_sd[k]) * std
                local_sd[k] = local_sd[k] + noise

    elif attack_type == "model_replacement":
        scale = float(attack.get("scale", 5.0))
        for k in local_sd:
            if torch.is_floating_point(local_sd[k]):
                update = local_sd[k] - global_sd[k].cpu()
                local_sd[k] = global_sd[k].cpu() + scale * update

    else:
        raise ValueError(f"Unsupported attack type: {attack_type}")

    local_model.load_state_dict(local_sd)
