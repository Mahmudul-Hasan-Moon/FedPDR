"""Entry point.

Examples
--------
FedPDR under MPAF on MNIST (paper defaults: 1,200 clients, 240 per round,
20% compromised, 24 fake clients, alpha = 1.0, 6,000 rounds):
    python main.py --dataset mnist --attack mpaf

FedPDR without recovery (ablation, beta = 0) under PoisonedFL on CIFAR-10, alpha = 0.1:
    python main.py --dataset cifar10 --attack poisonedfl --defense fedpdr_norecovery --alpha 0.1

Early-onset attack (starts in round 1, i.e. t = 0):
    python main.py --dataset cifar10 --attack fang --alpha 0.1 --attack_start 0
"""
from __future__ import annotations

import argparse
import os

import torch

from attacks import ALL_ATTACKS
from config import FEDPDR_HPARAMS, FL, TRAINING
from datasets import dirichlet_partition, load_dataset
from fedpdr import FedPDRConfig
from models import build_model
from server import run
from utils import save_json, set_seed

DEFENSES = ["fedpdr", "fedpdr_norecovery", "fedavg", "median", "trimmed_mean", "krum"]


def parse_args():
    p = argparse.ArgumentParser(description="FedPDR experiments")
    p.add_argument("--dataset", choices=["mnist", "cifar10", "purchase"], default="mnist")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--attack", choices=sorted(ALL_ATTACKS), default="none")
    p.add_argument("--defense", choices=DEFENSES, default="fedpdr")
    p.add_argument("--alpha", type=float, default=FL["dirichlet_alpha"], help="Dirichlet non-IID level")
    p.add_argument("--num_clients", type=int, default=FL["num_clients"])
    p.add_argument("--clients_per_round", type=int, default=FL["clients_per_round"])
    p.add_argument("--malicious_ratio", type=float, default=FL["malicious_ratio"])
    p.add_argument("--rounds", type=int, default=None, help="default: dataset-specific (Section 5.1.3)")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--local_epochs", type=int, default=FL["local_epochs"])
    p.add_argument("--momentum", type=float, default=0.0)
    p.add_argument("--server_lr", type=float, default=FL["server_lr"])
    p.add_argument("--attack_start", type=int, default=FL["attack_start_round"], help="0-based round index")
    p.add_argument("--attack_end", type=int, default=None, help="last attacked round (for recovery metrics)")
    # FedPDR hyperparameters (default: Appendix B, Table 1)
    p.add_argument("--H", type=int, default=None)
    p.add_argument("--lam", type=float, default=None)
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--gamma", type=float, default=None, help="recovery-threshold multiplier")
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=None, help="output JSON path")
    return p.parse_args()


def main():
    a = parse_args()
    set_seed(a.seed)
    tr = TRAINING[a.dataset]
    hp = dict(FEDPDR_HPARAMS[a.dataset])
    for k in ("H", "lam", "tau", "gamma", "beta"):
        if getattr(a, k) is not None:
            hp[k] = getattr(a, k)
    if a.defense == "fedpdr_norecovery":
        hp["beta"] = 0.0              # recovery disabled: Delta_tilde = Delta

    bundle = load_dataset(a.dataset, a.data_root, seed=a.seed)
    parts = dirichlet_partition(bundle.y_train, a.num_clients, a.alpha, seed=a.seed)
    model = build_model(a.dataset)

    result = run(bundle, parts, model, defense=a.defense, fedpdr_cfg=FedPDRConfig(**hp),
                 attack=a.attack, rounds=a.rounds or tr["rounds"], clients_per_round=a.clients_per_round,
                 malicious_ratio=a.malicious_ratio, local_epochs=a.local_epochs, lr=a.lr or tr["lr"],
                 batch_size=a.batch_size or tr["batch_size"], server_lr=a.server_lr,
                 attack_start=a.attack_start, attack_end=a.attack_end, device=torch.device(a.device),
                 seed=a.seed, eval_every=a.eval_every, momentum=a.momentum)

    out = a.out or os.path.join("outputs", f"{a.dataset}_{a.attack}_{a.defense}_a{a.alpha}_s{a.seed}.json")
    save_json({"args": vars(a), "fedpdr_hparams": hp, "num_compromised": result["num_compromised"],
               "num_fake_per_round": result["num_fake"], "history": result["history"]}, out)
    torch.save(result["final_params"], out.replace(".json", "_final.pt"))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
