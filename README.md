# FedGDC: A Guiding-Gradient Directional Correction Method for Federated Optimization under Non-IID Data

This repository provides the PyTorch implementation of FedGDC for MNIST, Fashion-MNIST, SVHN, and CIFAR-10. Each participating client computes a sample-weighted guide over all its local batches at the broadcast global model. The guide pass uses evaluation mode, with fixed batch-normalization statistics and dropout disabled. During local SGD, FedGDC corrects mini-batch gradients whose cosine with the previous round's global guide falls below the correction threshold. The first round runs without a global guide. The server builds the next guide by averaging participating clients' latest uploaded records, weighted by client sample counts.

## Installation

Use Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
```

For GPU training, install a matching PyTorch and TorchVision build for your CUDA environment using the [PyTorch installation guide](https://pytorch.org/get-started/locally/). The training entry point selects CUDA automatically when available and accepts `--device cpu` for CPU execution. TorchVision downloads datasets to `data/` by default.

## Run an experiment

```bash
python main.py
```

The default run uses SVHN, 100 clients, 10 randomly selected participants per round, Dirichlet concentration `0.1`, and 50 communication rounds. Each participating client trains for three local epochs with batches of 64 and SGD using learning rate `0.01`, momentum `0.9`, and zero weight decay. The default correction and upload thresholds are `-0.2` and `0.9`, respectively.

```bash
# Extended partial-participation run
python main.py --dataset svhn --beta 0.1 --rounds 500

# Ten-client full-participation run
python main.py --dataset cifar10 --num-clients 10 --participation-rate 1 --beta 0.05

# List configuration options
python main.py --help
```

Use `--dataset mnist`, `--dataset fashionmnist`, `--dataset svhn`, or `--dataset cifar10`.

The preprocessing converts images to tensors and normalizes them by dataset-specific channel statistics. The models use three convolutional stages for MNIST, Fashion-MNIST, and CIFAR-10 and four for SVHN. The entry point reports validation accuracy per round and evaluates the final global model on the official test set.

## Repeat an experiment

For each configuration in the main and extended experiments, run six independent repetitions with seeds `42`, `43`, `44`, `45`, `46`, and `47`. The `--seed` option controls data splitting, client selection, model initialization, and training randomness. A single run defaults to seed `42`.

### Bash

```bash
for seed in 42 43 44 45 46 47; do
    python main.py --seed "$seed"
done
```

### PowerShell

```powershell
foreach ($seed in 42, 43, 44, 45, 46, 47) {
    python main.py --seed $seed
}
```

Pass the same configuration options to each run. For example, add `--rounds 500` for the 500-round default SVHN configuration.

## Validation and thresholds

A stratified 10% holdout from the original training set serves as the global validation set. Only the remaining samples enter the Dirichlet partition, local training, and guide computation. Use `--validation-only` for threshold sweeps and retain the same seed across candidates to share the data partition and initial model. The paper considers validation accuracy and communication cost when selecting thresholds. This release reports accuracy. The communication cost used for selection comes from separate experimental measurements.

- Correction threshold `--tau` runs from `-0.4` to `0.4` in steps of `0.1`.
- Upload threshold `--upload-tau` runs from `0.5` to `0.9` in steps of `0.1`.
- `--always-upload` runs AU, where every participating client uploads its newly computed guide each round.

```bash
python main.py --dataset svhn --tau -0.1 --validation-only
python main.py --dataset svhn --always-upload --validation-only
```

Run the selected configuration without `--validation-only` for final test evaluation.

## Source files

| File | Purpose |
| --- | --- |
| `main.py` | Experiment defaults, command-line configuration, and round orchestration |
| `client.py` | Full local guide, selective upload, directional correction, and local SGD |
| `server.py` | Sample-weighted model and guide aggregation and global evaluation |
| `data.py` | Dataset loading, stratified holdout, and Dirichlet partitioning |
| `models.py` | Dataset-specific CNN architectures |

## Citation

```bibtex
@misc{liu_fedgdc,
  title  = {{FedGDC}: A Guiding-Gradient Directional Correction Method
            for Federated Optimization under Non-IID Data},
  author = {Liu, Chuntong and Fan, Jinmei and Zhou, Rui and Chen, Han
            and Zhang, Yanhai},
  url    = {https://github.com/Liu-Chuntong/FedGDC}
}
```
