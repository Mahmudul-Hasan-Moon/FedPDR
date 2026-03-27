# FedPDR

The source code for the FedPDR defence method.

Comparison of exsiting attacks.

## Preparation

Our code is based on MXNet. Requried package:

> + mxnet (should match the cuda version)
> + numpy
> + scikit-learn

## Dataset
The Cifar-10, FashionMNIST, MNIST datasets are available in MXNet Data.

The purchase dataset is available at https://www.kaggle.com/c/acquire-valued-shoppers-challenge/data.

The FEMNIST dataset is available at https://github.com/TalwalkarLab/leaf.

## Run

python main.py --dataset mnist --partition dirichlet --alpha 0.5 --rounds 20 --num_clients 20 --malicious_ratio 0.2 --attack_type dba

python main.py --dataset text --text_csv_path ./data/text_dataset.csv --rounds 10 --num_clients 10 --attack_type mpaf


## Usage
For reproduction of the experiments, please refer to scripts.

Example
```
$ python test_agr.py --dataset FashionMNIST --gpu 0 --net cnn --niter 6000 --nworkers 1200 --nfake 240 --aggregation median --byz_type poisonedfl --sf 8 --local_epoch 1
```
