from __future__ import annotations

DEFAULT_CONFIG = {
    "dataset": {
        "name": "mnist",           # mnist | fashionmnist | cifar10 | text
        "data_root": "./data",
        "text_csv_path": None,      # required if dataset name is text
        "partition": "dirichlet",  # iid | dirichlet
        "dirichlet_alpha": 0.5,
        "num_clients": 20,
        "batch_size": 32,
        "num_workers": 0,
    },
    "model": {
        "type": "auto",           # auto | cnn | text
        "embed_dim": 128,
        "hidden_dim": 128,
    },
    "training": {
        "rounds": 20,
        "client_fraction": 0.3,
        "local_epochs": 1,
        "lr": 0.01,
        "optimizer": "sgd",
        "device": "cuda",
        "seed": 42,
    },
    "attack": {
        "enabled": True,
        "malicious_ratio": 0.2,
        "type": "sign_flip",   # sign_flip | gaussian_noise | model_replacement | targeted_label_flip
        "scale": 5.0,
        "std": 0.1,
        "source_label": 1,
        "target_label": 7,
    },
    "fedpdr": {
        "history_size": 5,
        "lambda_dev": 0.5,
        "detection_threshold": 0.05,
        "recovery_threshold": 1.25,
        "recovery_beta": 0.5,
        "adaptive_recovery_threshold": True,
    },
    "output": {
        "save_history": True,
        "history_path": "./outputs/history.json",
    },
}
