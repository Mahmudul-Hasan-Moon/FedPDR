# FedPDR

Source code for **FedPDR: A Unified Robust Federated Learning Method for Poisonous Model Detection and Recovery** (IEEE TDSC).

## Repository layout

| Folder | Content |
|---|---|
| `FedPDR/` | PyTorch implementation of FedPDR, the evaluated attacks (Fang, MPAF, PoisonedFL, DBA, Scaling, ULF, DAPoisonedFL), and the experiment runner. See `FedPDR/README.md`. |
| `Existing/` | MXNet code (based on the PoisonedFL release) used for the comparison of existing defenses. |
| `scripts/` | Launch scripts for the `Existing/` baseline code. |

## Quick start

```bash
cd FedPDR
pip install -r requirements.txt
python smoke_test.py                       # end-to-end check on synthetic data
python main.py --dataset mnist --attack mpaf
bash run_paper_experiments.sh              # all FedPDR experiments in the paper
```

## Datasets

MNIST and CIFAR-10 are downloaded automatically by torchvision. The Purchase dataset is available at
https://www.kaggle.com/c/acquire-valued-shoppers-challenge/data (place the processed file in `FedPDR/data/purchase/`).
