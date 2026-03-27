# FedPDR project

## Files
- `main.py`: entry point
- `fedpdr.py`: defense implementation
- `datasets.py`: dataset loading and partitioning
- `models.py`: image and text models
- `local_train.py`: local client training and attacks
- `server.py`: FL loop and evaluation
- `config.py`: default configuration
- `utils.py`: helpers

## Run image example
```bash
python main.py --dataset mnist --partition dirichlet --alpha 0.5 --rounds 20 --num_clients 20 --malicious_ratio 0.2 --attack_type sign_flip
```

## Run text example
Prepare a CSV file with columns `text,label`, then run:
```bash
python main.py --dataset text --text_csv_path ./data/text_dataset.csv --rounds 10 --num_clients 10 --attack_type targeted_label_flip
```

## Notes
- The defense is model-agnostic because it runs on PyTorch `state_dict`s.
- The text pipeline uses a local CSV dataset to avoid external dependencies.
- For serious experiments, tune `lambda_dev`, `detection_threshold`, `recovery_threshold`, and `recovery_beta`.
