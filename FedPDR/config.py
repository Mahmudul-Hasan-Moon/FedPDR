"""Experimental configuration for FedPDR.

All values follow Section 5.1 of the manuscript and Tables 1-2 of Appendix B.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# FedPDR hyperparameters (Appendix B, Table 1).
#   H      : history window
#   lam    : deviation sensitivity (lambda)
#   tau    : detection threshold
#   gamma  : recovery-threshold MULTIPLIER; the threshold used in round t is
#            gamma_t = gamma * mean(||corrected update|| over the history window)
#   beta   : recovery coefficient
# ---------------------------------------------------------------------------
FEDPDR_HPARAMS = {
    "mnist":    {"H": 5,  "lam": 0.5, "tau": 0.5, "gamma": 0.05, "beta": 0.5},
    "cifar10":  {"H": 5,  "lam": 0.8, "tau": 0.6, "gamma": 0.08, "beta": 0.4},
    "purchase": {"H": 10, "lam": 1.0, "tau": 0.5, "gamma": 0.10, "beta": 0.3},
}

# Hyperparameter search grids (Appendix B, Table 1).
SEARCH_GRID = {
    "H": [3, 5, 10, 15],
    "lam": [0.25, 0.5, 0.8, 1.0, 1.25],
    "tau": [0.3, 0.4, 0.5, 0.6, 0.7],
    "gamma": [0.025, 0.05, 0.08, 0.10, 0.15],
    "beta": [0.2, 0.3, 0.4, 0.5, 0.6],
}

# ---------------------------------------------------------------------------
# Training settings (Section 5.1.3).
# ---------------------------------------------------------------------------
TRAINING = {
    "mnist":    {"lr": 0.01, "rounds": 6000,  "batch_size": 32},
    "cifar10":  {"lr": 0.03, "rounds": 10000, "batch_size": 32},
    "purchase": {"lr": 0.1,  "rounds": 2000,  "batch_size": 128},
}

FL = {
    "num_clients": 1200,          # N genuine clients
    "clients_per_round": 240,     # 20% of N selected every round
    "malicious_ratio": 0.20,      # fixed compromised identities (240 by default)
    "local_epochs": 1,            # E
    "server_lr": 1.0,             # eta_s
    "dirichlet_alpha": 1.0,       # non-IID level (1.0, 0.5, 0.3, 0.1)
    "attack_start_round": 10,     # attacks run from round 10 to the final round
}

# ---------------------------------------------------------------------------
# Attack settings (Appendix B, Table 2).
# ---------------------------------------------------------------------------
ATTACKS = {
    "fang": {"proxy": "krum", "gamma_f": 1.0},
    # 10% of the compromised clients: 0.10 * 240 = 24 fake clients per round
    "mpaf": {"fake_fraction_of_compromised": 0.10, "scale": 10.0},
    "poisonedfl": {"init_magnitude": 1.0, "feedback_window": 5, "decay": 0.9},
    "dba": {"num_parts": 4, "part_size": 2, "target_class": 0, "poison_rate": 0.10},
    "scaling": {"s": 100.0, "start_round": 10, "end_round": 50,
                "target_class": 0, "poison_rate": 0.10},
    "ulf": {"flip_rate": 0.10},
    "dapoisonedfl": {"epsilon": 0.05,
                     "scale_grid": [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]},
}
