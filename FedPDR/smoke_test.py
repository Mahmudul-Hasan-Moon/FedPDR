"""Quick end-to-end check on small synthetic data (no downloads).

Runs every attack against every defense for a few rounds on image (MNIST-shaped,
CIFAR-shaped) and tabular (Purchase-shaped) data, and checks the FedPDR rules:
GeoMed bootstrap at t = 0, GeoMed fallback, adaptive gamma^t, contraction by (1-beta).
Usage: python smoke_test.py
"""
from __future__ import annotations

import torch

from attacks import ALL_ATTACKS
from datasets import DataBundle, dirichlet_partition
from fedpdr import FedPDR, FedPDRConfig, geometric_median
from models import build_model
from server import run


def synthetic(name: str, n_train=1200, n_test=200) -> DataBundle:
    g = torch.Generator().manual_seed(0)
    shape, C, img = {"mnist": ((1, 28, 28), 10, True), "cifar10": ((3, 32, 32), 10, True),
                     "purchase": ((600,), 100, False)}[name]
    xtr = torch.randn(n_train, *shape, generator=g)
    xte = torch.randn(n_test, *shape, generator=g)
    if not img:
        xtr, xte = (xtr > 0).float(), (xte > 0).float()
    ytr = torch.randint(0, C, (n_train,), generator=g)
    yte = torch.randint(0, C, (n_test,), generator=g)
    return DataBundle(name, xtr, ytr, xte, yte, C, img)


def unit_tests():
    # geometric median of collinear points is the middle point
    P = torch.tensor([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]])
    assert torch.allclose(geometric_median(P), torch.tensor([1.0, 0.0]), atol=1e-3)

    d = FedPDR(FedPDRConfig(H=3, lam=0.1, tau=0.5, gamma=0.05, beta=0.5))
    U0 = torch.tensor([[1.0, 0.0], [1.1, 0.0], [100.0, 100.0]])
    out0 = d.aggregate(U0)
    assert d.last_log.mode == "bootstrap" and torch.allclose(out0, geometric_median(U0))

    # normal round: adaptive gamma and contraction by (1 - beta)
    ref = d.reference()
    U1 = torch.tensor([[1.0, 0.3], [0.9, 0.2]])
    out1 = d.aggregate(U1)
    lg = d.last_log
    assert lg.mode == "fedpdr" and lg.num_retained == 2
    assert abs(lg.gamma_t - 0.05 * out0.norm().item()) < 1e-6
    alpha = torch.tensor(lg.weights)
    agg = (alpha[:, None] * U1).sum(0)
    assert lg.recovery_applied == ((agg - ref).norm().item() > lg.gamma_t)
    if lg.recovery_applied:
        assert torch.allclose((out1 - ref).norm(), 0.5 * (agg - ref).norm(), atol=1e-6)

    # all updates opposite to the reference -> rejected -> GeoMed fallback
    U2 = torch.tensor([[-1.0, 0.0], [-1.2, 0.1]])
    out2 = d.aggregate(U2)
    assert d.last_log.mode == "geomed_fallback" and torch.allclose(out2, geometric_median(U2))
    print("unit tests passed")


def integration():
    attacks = sorted(ALL_ATTACKS)
    defenses = ["fedpdr", "fedpdr_norecovery", "fedavg", "median", "trimmed_mean", "krum"]
    for ds in ["mnist", "cifar10", "purchase"]:
        bundle = synthetic(ds)
        parts = dirichlet_partition(bundle.y_train, 50, alpha=0.5, seed=0)
        for atk in attacks:
            for dfn in (defenses if ds == "mnist" else ["fedpdr"]):
                res = run(bundle, parts, build_model(ds), defense=dfn,
                          fedpdr_cfg=FedPDRConfig(H=3, lam=0.5, tau=0.1, gamma=0.05, beta=0.5),
                          attack=atk, rounds=4, clients_per_round=10, malicious_ratio=0.2,
                          local_epochs=1, lr=0.01, batch_size=16, server_lr=1.0,
                          attack_start=1, attack_end=None, device=torch.device("cpu"),
                          seed=0, eval_every=4, log_fn=lambda *_: None)
                h = res["history"]
                assert len(h) == 4 and "tacc" in h[-1]
                assert torch.isfinite(res["final_params"]).all(), (ds, atk, dfn)
                if atk == "mpaf":
                    assert res["num_fake"] == 1   # 10% of 10 compromised (of 50) clients
                    assert h[-1]["num_updates"] == 10 + 1
                print(f"ok  {ds:8s} {atk:12s} {dfn:17s} TACC={h[-1]['tacc']:.3f}"
                      + (f" ASR={h[-1]['asr']:.3f}" if "asr" in h[-1] else ""))
    print("integration tests passed")


if __name__ == "__main__":
    unit_tests()
    integration()
