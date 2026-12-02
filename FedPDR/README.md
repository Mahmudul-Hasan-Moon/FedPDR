# FedPDR: Poisonous Model Detection and Recovery

PyTorch implementation of FedPDR as described in the manuscript
"FedPDR: A Unified Robust Federated Learning Method for Poisonous Model Detection and Recovery".

## Method (Section 3, Algorithms 1-2)

| Step | Rule | Code |
|---|---|---|
| Round t = 0 | Geometric-median bootstrap: Δ̂⁰ = GeoMed(U⁰), Δ̃⁰ = Δ̂⁰ | `fedpdr.py` `FedPDR.aggregate` |
| Reference (t ≥ 1) | Mean of the last min(t, H) corrected updates | `FedPDR.reference` |
| Reliability | Rₖ = [Cₖ]₊ · exp(−λ Dₖ); zero-norm update → Rₖ = 0 | `FedPDR.reliability_scores` |
| Detection | αₖ = Rₖ if Rₖ ≥ τ else 0, normalized over all received updates Iᵗ | `FedPDR.aggregate` |
| Fallback | No update passes τ, or ‖Δ̂ᵗ‖ = 0 → Δ̃ᵗ = GeoMed(Uᵗ) | `FedPDR.aggregate` |
| Adaptive threshold | γᵗ = γ · mean‖Δ̃ᵗ⁻ⁱ‖ over the history window | `FedPDR.adaptive_gamma` |
| Recovery | If Gᵗ = ‖Δᵗ − Δ̂ᵗ‖ > γᵗ: Δ̃ᵗ = (1−β)Δᵗ + βΔ̂ᵗ, else Δ̃ᵗ = Δᵗ | `FedPDR.aggregate` |
| Model update | wᵗ⁺¹ = wᵗ + Δ̃ᵗ | `server.py` |

## Experimental setting (Section 5.1, Appendix B)

* 1,200 genuine clients; a fixed 20% (240) are compromised (`--malicious_ratio`, varied 0.1-0.5 in the malicious-ratio study).
* Each round the server selects 240 clients (20%) uniformly at random; the compromised clients among them act maliciously while the attack is active (round 10 to the final round by default).
* MPAF injects fake clients equal to 10% of the compromised clients: 0.10 × 240 = **24 per round**, so the server receives 240 + 24 = **264** updates.
* Scaling uses a **fixed factor s = 100** (η_s = 1.0) in rounds 10-50.
* E = 1 local epoch of SGD; learning rate 0.01 / 0.03 / 0.1 and batch size 32 / 32 / 128 for MNIST / CIFAR-10 / Purchase.
* FedPDR hyperparameters (Appendix B, Table 1) are in `config.py`:

| Dataset | H | λ | τ | γ (multiplier) | β |
|---|---|---|---|---|---|
| MNIST | 5 | 0.5 | 0.5 | 0.05 | 0.5 |
| CIFAR-10 | 5 | 0.8 | 0.6 | 0.08 | 0.4 |
| Purchase | 10 | 1.0 | 0.5 | 0.10 | 0.3 |

## Attacks (`attacks.py`)

`fang` (partial knowledge, Krum proxy), `mpaf`, `poisonedfl`, `dba`, `scaling`, `ulf`, `dapoisonedfl` (defense-aware; knows FedPDR's score and exact reference, requires R ≥ τ + 0.05, falls back to PoisonedFL if no candidate is feasible). Settings are in `config.py` (`ATTACKS`).

## Files

```
config.py       hyperparameters, training and attack settings
fedpdr.py       FedPDR defense (GeoMed bootstrap/fallback, scoring, adaptive recovery)
aggregators.py  FedAvg, Median, Trimmed Mean, Krum
attacks.py      the seven attacks
datasets.py     MNIST, CIFAR-10, Purchase; Dirichlet non-IID partition
models.py       CNNs for MNIST/CIFAR-10, MLP for Purchase (Section 5.1.2)
local_train.py  local SGD training
server.py       federated training loop (Algorithm 1)
metrics.py      TACC, ASR, RR, RE, PRR, CPS
main.py         command-line entry point
smoke_test.py   quick end-to-end test on synthetic data
```

## Usage

```bash
pip install -r requirements.txt
python smoke_test.py                                   # sanity check, no downloads

python main.py --dataset mnist --attack mpaf            # FedPDR under MPAF, alpha = 1.0
python main.py --dataset cifar10 --attack poisonedfl --alpha 0.1
python main.py --dataset cifar10 --attack dba --defense fedpdr_norecovery   # ablation (beta = 0)
python main.py --dataset cifar10 --attack fang --alpha 0.1 --attack_start 0  # early-onset attack
python main.py --dataset purchase --attack scaling
```

Purchase: place `dataset_purchase` (comma-separated, label first, labels 1-100) or
`purchase.npz` (arrays `X`, `y`) in `./data/purchase/`.

Each run writes `outputs/<dataset>_<attack>_<defense>_a<alpha>_s<seed>.json` with per-round
logs (TACC, ASR, recovery activations, γᵗ, retained malicious weight) and the final model.
For the recovery metrics (RR, CPS), run with `--attack_end <round> --eval_every 1` and pass the
accuracy curves of the attacked and clean runs to the functions in `metrics.py`.

`../Existing/` contains the baseline code used for the comparison defenses.
