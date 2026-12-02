#!/usr/bin/env bash
# Main robustness results (Table 3): every attack x dataset with FedPDR, alpha = 1.0.
set -e
for ds in mnist cifar10 purchase; do
  for atk in none fang mpaf poisonedfl dba scaling ulf dapoisonedfl; do
    python main.py --dataset "$ds" --attack "$atk" --defense fedpdr --alpha 1.0
  done
done

# Recovery ablation across non-IID levels (Table 4).
for ds in mnist cifar10 purchase; do
  for a in 1.0 0.5 0.1; do
    for atk in fang mpaf poisonedfl dba scaling ulf dapoisonedfl; do
      python main.py --dataset "$ds" --attack "$atk" --defense fedpdr            --alpha "$a"
      python main.py --dataset "$ds" --attack "$atk" --defense fedpdr_norecovery --alpha "$a"
    done
  done
done

# Malicious-ratio study (Fig. 2).
for r in 0.1 0.2 0.3 0.4 0.5; do
  python main.py --dataset mnist   --attack mpaf       --malicious_ratio "$r"
  python main.py --dataset mnist   --attack dba        --malicious_ratio "$r"
  python main.py --dataset cifar10 --attack poisonedfl --malicious_ratio "$r"
  python main.py --dataset cifar10 --attack scaling    --malicious_ratio "$r"
done

# Early-onset attacks on CIFAR-10, alpha = 0.1 (Fig. 4); start rounds 1-10 (0-based 0-9).
for s in 0 1 2 3 4 5 6 7 8 9; do
  for atk in fang dba dapoisonedfl; do
    python main.py --dataset cifar10 --attack "$atk" --alpha 0.1 --attack_start "$s" --defense fedpdr
    python main.py --dataset cifar10 --attack "$atk" --alpha 0.1 --attack_start "$s" --defense fedpdr_norecovery
  done
done
