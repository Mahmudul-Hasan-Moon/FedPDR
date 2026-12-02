"""Federated training loop (Algorithm 1) with the evaluated attacks and defenses.

Client population (Section 5.1.3):
  * N genuine clients; a fixed fraction r (default 20%, i.e. 240 of 1,200) are
    compromised and never switch identity.
  * Each round the server selects `clients_per_round` clients (default 240) uniformly
    at random; the compromised clients among them act maliciously while the attack
    is active.
  * MPAF additionally injects fake clients equal to 10% of the compromised clients
    (24 by default), so the server receives 240 + 24 = 264 updates per round.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

import aggregators
from attacks import BACKDOOR_ATTACKS, MODEL_ATTACKS, AttackContext, Attacker, Trigger
from config import ATTACKS
from fedpdr import FedPDR, FedPDRConfig
from local_train import local_update
from metrics import attack_success_rate, test_accuracy
from utils import flatten_params


def run(bundle, parts: List[np.ndarray], model: torch.nn.Module, *, defense: str,
        fedpdr_cfg: Optional[FedPDRConfig], attack: str, rounds: int, clients_per_round: int,
        malicious_ratio: float, local_epochs: int, lr: float, batch_size: int, server_lr: float,
        attack_start: int, attack_end: Optional[int], device: torch.device, seed: int,
        eval_every: int = 10, momentum: float = 0.0, log_fn=print) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    torch_gen = torch.Generator().manual_seed(seed)
    N = len(parts)
    num_compromised = int(round(malicious_ratio * N))
    compromised = set(np.random.RandomState(seed + 1).permutation(N)[:num_compromised].tolist())
    compromised_rank = {cid: i for i, cid in enumerate(sorted(compromised))}

    xs = {k: bundle.x_train[idx] for k, idx in enumerate(parts)}
    ys = {k: bundle.y_train[idx] for k, idx in enumerate(parts)}

    attacker = Attacker(attack, num_compromised, bundle.num_classes, seed)
    trigger = Trigger(bundle.x_train[:1000], bundle.is_image) if attack in BACKDOOR_ATTACKS else None
    ys_ulf = ({k: attacker.ulf_labels(ys[k], seed + k) for k in compromised} if attack == "ulf" else {})
    if attack in MODEL_ATTACKS and compromised:
        # data held by the compromised clients (attacker knowledge), used to estimate the loss
        att_x = torch.cat([xs[k] for k in sorted(compromised)])[:2000]
        att_y = torch.cat([ys[k] for k in sorted(compromised)])[:2000]
    else:
        att_x = att_y = None

    model = model.to(device)
    global_vec = flatten_params(model).to(device)
    prev_global_vec: Optional[torch.Tensor] = None
    fedpdr = FedPDR(fedpdr_cfg) if defense in ("fedpdr", "fedpdr_norecovery") else None

    history: List[Dict[str, Any]] = []
    t0 = time.time()
    for t in range(rounds):
        selected = rng.choice(N, size=clients_per_round, replace=False).tolist()
        active = attacker.active(t, attack_start, attack_end)
        mal_selected = [k for k in selected if k in compromised] if active else []

        benign_updates, mal_benign_updates, data_poisoned_updates = [], [], []
        for k in selected:
            is_mal = k in mal_selected
            poison = attacker.poison_fn(trigger, compromised_rank[k]) if (is_mal and attack in BACKDOOR_ATTACKS) else None
            y_k = ys_ulf[k] if (is_mal and attack == "ulf") else ys[k]
            upd = local_update(model, global_vec, xs[k], y_k, local_epochs, lr, batch_size, device,
                               momentum=momentum, poison_fn=poison, generator=torch_gen)
            if not is_mal:
                benign_updates.append(upd)
            elif attack in MODEL_ATTACKS:
                mal_benign_updates.append(upd)                     # attacker's own honest update
            else:
                data_poisoned_updates.append(attacker.post_train(upd))  # DBA / ULF / Scaling

        malicious_updates: List[torch.Tensor] = list(data_poisoned_updates)
        if active and attack in MODEL_ATTACKS and (mal_selected or attacker.num_fake > 0):
            d = global_vec.numel()
            B = torch.stack(mal_benign_updates) if mal_benign_updates else torch.zeros(0, d, device=device)
            ctx = AttackContext(t, global_vec, prev_global_vec, B, len(mal_selected), model, device,
                                att_x, att_y, defense=fedpdr)
            if attack in ("poisonedfl", "dapoisonedfl") and not mal_selected:
                crafted = []
            else:
                crafted = attacker.craft(ctx)
            malicious_updates.extend(crafted)

        U = torch.stack(benign_updates + malicious_updates)
        is_malicious = [False] * len(benign_updates) + [True] * len(malicious_updates)

        if fedpdr is not None:
            agg = fedpdr.aggregate(U)
        elif defense == "fedavg":
            agg = aggregators.fedavg(U)
        elif defense == "median":
            agg = aggregators.median(U)
        elif defense == "trimmed_mean":
            agg = aggregators.trimmed_mean(U)
        elif defense == "krum":
            agg = aggregators.krum(U, num_byzantine=len(malicious_updates))
        else:
            raise ValueError(f"unknown defense {defense}")

        prev_global_vec = global_vec
        global_vec = global_vec + server_lr * agg

        rec: Dict[str, Any] = {"round": t, "attack_active": active,
                               "num_updates": len(is_malicious), "num_malicious": sum(is_malicious)}
        if fedpdr is not None and fedpdr.last_log is not None:
            lg = fedpdr.last_log
            w = lg.weights or [0.0] * len(is_malicious)
            rec.update(mode=lg.mode, recovery_applied=lg.recovery_applied,
                       global_deviation=lg.global_deviation, gamma_t=lg.gamma_t,
                       retained=lg.num_retained,
                       retained_malicious_weight=float(sum(wi for wi, m in zip(w, is_malicious) if m)))
        if (t + 1) % eval_every == 0 or t == rounds - 1:
            rec["tacc"] = test_accuracy(model, global_vec, bundle.x_test, bundle.y_test, device)
            if trigger is not None:
                rec["asr"] = attack_success_rate(model, global_vec, bundle.x_test, bundle.y_test, trigger,
                                                 ATTACKS[attack]["target_class"], device)
            log_fn(f"round {t + 1:5d} | TACC {rec['tacc']:.4f}"
                   + (f" | ASR {rec['asr']:.4f}" if "asr" in rec else "")
                   + (f" | recovery {rec.get('recovery_applied')}" if fedpdr is not None else "")
                   + f" | {time.time() - t0:.1f}s")
        history.append(rec)

    return {"history": history, "final_params": global_vec.cpu(),
            "num_compromised": num_compromised, "num_fake": attacker.num_fake}
