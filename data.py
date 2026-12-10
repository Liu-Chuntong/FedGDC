from pathlib import Path

import numpy as np
from torch.utils.data import Subset
from torchvision import datasets, transforms


DATASETS = {
    "mnist": (datasets.MNIST, (0.1307,), (0.3081,)),
    "fashionmnist": (datasets.FashionMNIST, (0.2860,), (0.3530,)),
    "svhn": (datasets.SVHN, (0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
    "cifar10": (datasets.CIFAR10, (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
}


def load_dataset(name: str, root: Path, train: bool):
    dataset_class, mean, std = DATASETS[name]
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    split = {"split": "train" if train else "test"} if name == "svhn" else {"train": train}
    return dataset_class(root=root, download=True, transform=transform, **split)


def stratified_split(labels: np.ndarray, fraction: float, rng: np.random.Generator):
    _, class_ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
    quotas = counts * fraction
    holdout_counts = np.floor(quotas).astype(int)
    remainder = round(len(labels) * fraction) - holdout_counts.sum()
    order = np.argsort(holdout_counts - quotas, kind="stable")
    holdout_counts[order[:remainder]] += 1

    train_parts, validation_parts = [], []
    for class_id, holdout_count in enumerate(holdout_counts):
        indices = rng.permutation(np.flatnonzero(class_ids == class_id))
        validation_parts.append(indices[:holdout_count])
        train_parts.append(indices[holdout_count:])
    return rng.permutation(np.concatenate(train_parts)), rng.permutation(
        np.concatenate(validation_parts)
    )


def dirichlet_partition(
    labels: np.ndarray,
    indices: np.ndarray,
    num_clients: int,
    beta: float,
    rng: np.random.Generator,
    min_size: int = 10,
    max_attempts: int = 1000,
) -> list[list[int]]:
    if len(indices) < num_clients * min_size:
        raise ValueError(f"Partition requires at least {min_size} examples per client.")
    classes = np.unique(labels[indices])
    class_indices = [indices[labels[indices] == label] for label in classes]
    for _ in range(max_attempts):
        class_proportions = rng.dirichlet(np.full(len(classes), beta), size=num_clients)
        class_totals = class_proportions.sum(axis=0)
        if not np.all(class_totals > 0):
            continue
        class_proportions /= class_totals

        assignments = [[] for _ in range(num_clients)]
        for examples, proportions in zip(class_indices, class_proportions.T):
            counts = rng.multinomial(len(examples), proportions)
            groups = np.split(rng.permutation(examples), np.cumsum(counts)[:-1])
            for assignment, group in zip(assignments, groups):
                assignment.extend(group.tolist())
        if min(map(len, assignments)) >= min_size:
            return assignments

    raise ValueError(
        f"Could not partition the data with beta={beta} and at least "
        f"{min_size} examples per client after {max_attempts} attempts."
    )


def load_client_data(name: str, root: Path, num_clients: int, beta: float, seed: int):
    dataset = load_dataset(name, root, train=True)
    labels = np.asarray(dataset.labels if name == "svhn" else dataset.targets)
    split_seed, partition_seed = np.random.SeedSequence(seed).spawn(2)
    train_indices, validation_indices = stratified_split(
        labels, fraction=0.10, rng=np.random.default_rng(split_seed)
    )
    partitions = dirichlet_partition(
        labels, train_indices, num_clients, beta, np.random.default_rng(partition_seed)
    )
    return [Subset(dataset, indices) for indices in partitions], Subset(
        dataset, validation_indices.tolist()
    )
