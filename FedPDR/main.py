from __future__ import annotations

import argparse
from copy import deepcopy
from typing import Dict

import torch

from config import DEFAULT_CONFIG
from datasets import (
    load_dataset,
    make_client_loaders,
    make_test_loader,
    partition_dataset_dirichlet,
    partition_dataset_iid,
)
from fedpdr import FedPDRConfig, FedPDRDefense
from models import SimpleCNN, TextClassifier
from server import run_federated_training
from utils import save_json, set_seed


def build_model(cfg: Dict, bundle):
    model_type = cfg["model"]["type"]
    if model_type == "auto":
        model_type = "text" if bundle.task_type == "text" else "cnn"

    if model_type == "cnn":
        return SimpleCNN(in_channels=bundle.input_channels or 1, num_classes=bundle.num_classes)
    elif model_type == "text":
        return TextClassifier(
            vocab_size=bundle.vocab_size,
            num_classes=bundle.num_classes,
            embed_dim=cfg["model"]["embed_dim"],
            hidden_dim=cfg["model"]["hidden_dim"],
            pad_idx=bundle.pad_idx,
        )
    else:
        raise ValueError(f"Unsupported model_type={model_type}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run FedPDR federated learning.")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--text_csv_path", type=str, default=None)
    parser.add_argument("--partition", type=str, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--num_clients", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--client_fraction", type=float, default=None)
    parser.add_argument("--local_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--optimizer", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--malicious_ratio", type=float, default=None)
    parser.add_argument("--attack_type", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main():
    cfg = deepcopy(DEFAULT_CONFIG)
    args = parse_args()

    if args.dataset is not None:
        cfg["dataset"]["name"] = args.dataset
    if args.text_csv_path is not None:
        cfg["dataset"]["text_csv_path"] = args.text_csv_path
    if args.partition is not None:
        cfg["dataset"]["partition"] = args.partition
    if args.alpha is not None:
        cfg["dataset"]["dirichlet_alpha"] = args.alpha
    if args.num_clients is not None:
        cfg["dataset"]["num_clients"] = args.num_clients
    if args.rounds is not None:
        cfg["training"]["rounds"] = args.rounds
    if args.client_fraction is not None:
        cfg["training"]["client_fraction"] = args.client_fraction
    if args.local_epochs is not None:
        cfg["training"]["local_epochs"] = args.local_epochs
    if args.batch_size is not None:
        cfg["dataset"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["training"]["lr"] = args.lr
    if args.optimizer is not None:
        cfg["training"]["optimizer"] = args.optimizer
    if args.device is not None:
        cfg["training"]["device"] = args.device
    if args.malicious_ratio is not None:
        cfg["attack"]["malicious_ratio"] = args.malicious_ratio
    if args.attack_type is not None:
        cfg["attack"]["type"] = args.attack_type
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed

    set_seed(cfg["training"]["seed"])
    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")

    bundle = load_dataset(
        cfg["dataset"]["name"],
        data_root=cfg["dataset"]["data_root"],
        text_csv_path=cfg["dataset"]["text_csv_path"],
    )

    if cfg["dataset"]["partition"] == "iid":
        partitions = partition_dataset_iid(bundle.train_dataset, cfg["dataset"]["num_clients"], seed=cfg["training"]["seed"])
    else:
        partitions = partition_dataset_dirichlet(
            bundle.train_dataset,
            cfg["dataset"]["num_clients"],
            alpha=cfg["dataset"]["dirichlet_alpha"],
            seed=cfg["training"]["seed"],
        )

    client_loaders = make_client_loaders(
        bundle.train_dataset,
        partitions,
        batch_size=cfg["dataset"]["batch_size"],
        shuffle=True,
        num_workers=cfg["dataset"]["num_workers"],
    )
    test_loader = make_test_loader(bundle.test_dataset, batch_size=128, num_workers=cfg["dataset"]["num_workers"])

    global_model = build_model(cfg, bundle)

    fedpdr_cfg = FedPDRConfig(
        history_size=cfg["fedpdr"]["history_size"],
        lambda_dev=cfg["fedpdr"]["lambda_dev"],
        detection_threshold=cfg["fedpdr"]["detection_threshold"],
        recovery_threshold=cfg["fedpdr"]["recovery_threshold"],
        recovery_beta=cfg["fedpdr"]["recovery_beta"],
        adaptive_recovery_threshold=cfg["fedpdr"]["adaptive_recovery_threshold"],
        device=device,
    )
    fedpdr = FedPDRDefense(fedpdr_cfg)

    attack_cfg = None
    targeted_eval_cfg = None
    if cfg["attack"]["enabled"]:
        attack_cfg = dict(cfg["attack"])
        if attack_cfg["type"] == "targeted_label_flip":
            targeted_eval_cfg = {
                "source_label": attack_cfg["source_label"],
                "target_label": attack_cfg["target_label"],
            }

    history = run_federated_training(
        global_model=global_model,
        client_loaders=client_loaders,
        test_loader=test_loader,
        fedpdr=fedpdr,
        device=device,
        rounds=cfg["training"]["rounds"],
        client_fraction=cfg["training"]["client_fraction"],
        local_epochs=cfg["training"]["local_epochs"],
        lr=cfg["training"]["lr"],
        optimizer_name=cfg["training"]["optimizer"],
        malicious_ratio=cfg["attack"]["malicious_ratio"] if cfg["attack"]["enabled"] else 0.0,
        attack_cfg=attack_cfg,
        seed=cfg["training"]["seed"],
        targeted_eval_cfg=targeted_eval_cfg,
    )

    if cfg["output"]["save_history"]:
        save_json({"config": cfg, "history": history}, cfg["output"]["history_path"])
        print(f"Saved history to {cfg['output']['history_path']}")


if __name__ == "__main__":
    main()
