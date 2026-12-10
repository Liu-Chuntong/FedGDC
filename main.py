import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from client import FederatedClient
from data import DATASETS, load_client_data, load_dataset
from models import build_model
from server import FederatedServer, evaluate


DEFAULT_DATASET = "svhn"     # Dataset used when no selection is supplied.
NUM_CLIENTS = 100            # Total number of clients.
PARTICIPATION_RATE = 0.1     # Fraction of clients sampled each round.
BETA = 0.1                  # Dirichlet concentration parameter.
ROUNDS = 50                 # Number of communication rounds.
LOCAL_EPOCHS = 3            # SGD epochs per participating client and round.
BATCH_SIZE = 64             # Mini-batch size for training and guide computation.
LEARNING_RATE = 0.01        # Local SGD learning rate.
MOMENTUM = 0.9              # Local SGD momentum. Weight decay is zero.
TAU = -0.2                  # Cosine threshold for directional correction.
UPLOAD_TAU = 0.9            # Cosine threshold for refreshing a stored guide.
SEED = 42                   # Seed for data splits, client sampling, and training.


def parse_args():
    parser = argparse.ArgumentParser(description="Train FedGDC on an image classification task.")
    parser.add_argument("--dataset", choices=tuple(DATASETS), default=DEFAULT_DATASET)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--num-clients", type=int, default=NUM_CLIENTS)
    parser.add_argument("--participation-rate", type=float, default=PARTICIPATION_RATE)
    parser.add_argument("--beta", type=float, default=BETA)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--local-epochs", type=int, default=LOCAL_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--momentum", type=float, default=MOMENTUM)
    parser.add_argument("--tau", type=float, default=TAU)
    parser.add_argument("--upload-tau", type=float, default=UPLOAD_TAU)
    parser.add_argument("--always-upload", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="auto", help="PyTorch device (auto, cpu, cuda, cuda:0).")
    parser.add_argument(
        "--validation-only", action="store_true", help="Skip loading and evaluating the test set."
    )
    args = parser.parse_args()
    if min(args.num_clients, args.rounds, args.local_epochs, args.batch_size) < 1:
        parser.error("Client count, round count, local epochs, and batch size must be positive.")
    if not 0 < args.participation_rate <= 1:
        parser.error("--participation-rate must be in (0, 1].")
    if not (0 < args.beta < float("inf") and 0 < args.learning_rate < float("inf")):
        parser.error("--beta and --learning-rate must be finite and positive.")
    if not (-1 < args.tau < 1 and -1 <= args.upload_tau <= 1):
        parser.error("--tau must be in (-1, 1) and --upload-tau in [-1, 1].")
    if not (0 <= args.momentum < 1 and 0 <= args.seed < 2 ** 63 - args.num_clients):
        parser.error("--momentum must be in [0, 1) and --seed must be a nonnegative 63-bit integer.")
    return args


def main():
    args = parse_args()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    torch.manual_seed(args.seed)
    sampling_rng = np.random.default_rng(args.seed)

    client_datasets, validation_set = load_client_data(
        args.dataset, args.data_root, args.num_clients, args.beta, args.seed
    )
    clients = [
        FederatedClient(dataset, args.batch_size, args.seed + client_id + 1)
        for client_id, dataset in enumerate(client_datasets)
    ]
    validation_loader = DataLoader(validation_set, batch_size=args.batch_size)
    server = FederatedServer(build_model(args.dataset).to(device))
    participants = max(1, int(args.num_clients * args.participation_rate))
    print(f"FedGDC | {args.dataset} | {device} | {participants}/{args.num_clients} clients per round")
    print(f"Configuration: {vars(args)}", flush=True)

    for round_number in range(1, args.rounds + 1):
        selected = sampling_rng.choice(args.num_clients, size=participants, replace=False)
        updates = (
            (int(client_id), clients[client_id].train(
                server.model,
                server.guide,
                device=device,
                local_epochs=args.local_epochs,
                learning_rate=args.learning_rate,
                momentum=args.momentum,
                tau=args.tau,
                upload_tau=args.upload_tau,
                always_upload=args.always_upload,
            ))
            for client_id in selected
        )
        server.aggregate(updates)
        accuracy = evaluate(server.model, validation_loader, device)
        print(f"Round {round_number:03d}/{args.rounds} | Validation accuracy: {accuracy:.6%}", flush=True)

    if not args.validation_only:
        test_set = load_dataset(args.dataset, args.data_root, train=False)
        test_loader = DataLoader(test_set, batch_size=args.batch_size)
        print(f"Final test accuracy: {evaluate(server.model, test_loader, device):.2%}")


if __name__ == "__main__":
    main()
