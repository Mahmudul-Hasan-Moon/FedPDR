from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fedpdr import FedPDRDefense, FedPDRRoundOutput
from local_train import train_one_client


def evaluate_model(model: nn.Module, data_loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model = model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total = 0
    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total += x.size(0)
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": total_correct / max(total, 1),
    }


def evaluate_targeted_asr(model: nn.Module, data_loader: DataLoader, device: torch.device, source_label: int, target_label: int) -> float:
    model = model.to(device)
    model.eval()
    total_source = 0
    success = 0
    with torch.no_grad():
        for x, y in data_loader:
            mask = (y == source_label)
            if mask.sum().item() == 0:
                continue
            x_src = x[mask].to(device)
            logits = model(x_src)
            preds = logits.argmax(dim=1).cpu()
            success += (preds == target_label).sum().item()
            total_source += x_src.size(0)
    return success / max(total_source, 1)


def select_clients(num_clients: int, fraction: float, rng: random.Random) -> List[int]:
    m = max(1, int(num_clients * fraction))
    return rng.sample(list(range(num_clients)), m)


def run_federated_training(
    global_model: nn.Module,
    client_loaders: Dict[int, DataLoader],
    test_loader: DataLoader,
    fedpdr: FedPDRDefense,
    device: torch.device,
    rounds: int,
    client_fraction: float,
    local_epochs: int,
    lr: float,
    optimizer_name: str,
    malicious_ratio: float = 0.0,
    attack_cfg: Optional[Dict] = None,
    seed: int = 42,
    targeted_eval_cfg: Optional[Dict] = None,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    num_clients = len(client_loaders)
    history: List[Dict[str, Any]] = []

    for rnd in range(rounds):
        selected_clients = select_clients(num_clients, client_fraction, rng)
        num_malicious = int(len(selected_clients) * malicious_ratio)
        malicious_clients = set(rng.sample(selected_clients, num_malicious)) if num_malicious > 0 else set()

        local_models: List[nn.Module] = []
        client_ids: List[int] = []
        for cid in selected_clients:
            local_attack = attack_cfg if cid in malicious_clients else None
            local_model = train_one_client(
                global_model=global_model,
                train_loader=client_loaders[cid],
                device=device,
                local_epochs=local_epochs,
                lr=lr,
                optimizer_name=optimizer_name,
                attack=local_attack,
            )
            local_models.append(local_model)
            client_ids.append(cid)

        round_output: FedPDRRoundOutput = fedpdr.defend_from_local_states(
            global_state=global_model.state_dict(),
            client_local_states=[m.state_dict() for m in local_models],
            client_ids=client_ids,
        )
        global_model.load_state_dict(round_output.new_global_state)

        metrics = evaluate_model(global_model, test_loader, device)
        record: Dict[str, Any] = {
            "round": rnd + 1,
            "loss": metrics["loss"],
            "accuracy": metrics["accuracy"],
            "recovery_applied": round_output.recovery_applied,
            "global_deviation": round_output.global_deviation,
            "selected_clients": selected_clients,
            "malicious_clients": sorted(list(malicious_clients)),
            "retained_client_ids": round_output.retained_client_ids,
            "client_scores": [cs.__dict__ for cs in round_output.client_scores],
        }
        if targeted_eval_cfg is not None:
            record["asr"] = evaluate_targeted_asr(
                global_model,
                test_loader,
                device,
                source_label=targeted_eval_cfg["source_label"],
                target_label=targeted_eval_cfg["target_label"],
            )
        history.append(record)
        print(
            f"Round {rnd+1:03d} | acc={record['accuracy']:.4f} | loss={record['loss']:.4f} | "
            f"dev={record['global_deviation']:.4f} | recovery={record['recovery_applied']}"
        )
    return history
