from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from client import ClientUpdate


class FederatedServer:
    def __init__(self, model: nn.Module):
        self.model = model
        self.guide: Tensor | None = None
        self.guide_records: dict[int, Tensor] = {}

    def aggregate(self, updates: Iterable[tuple[int, ClientUpdate]]) -> None:
        model_state = self.model.state_dict()
        device = next(self.model.parameters()).device
        state_sum = {
            name: torch.zeros_like(value, dtype=(
                value.dtype if value.is_floating_point() else torch.float64
            ))
            for name, value in model_state.items()
        }
        guide_sum = None
        total_samples = 0
        for client_id, update in updates:
            sample_count = update.sample_count
            total_samples += sample_count
            if update.uploaded_guide is not None:
                self.guide_records[client_id] = update.uploaded_guide.clone()
            record = self.guide_records[client_id].to(device)
            if guide_sum is None:
                guide_sum = torch.zeros_like(record)
            guide_sum.add_(record, alpha=sample_count)
            for name, value in update.model_state.items():
                state_sum[name].add_(value, alpha=sample_count)

        if guide_sum is None:
            raise ValueError("Aggregation requires at least one participating client.")
        self.model.load_state_dict({
            name: value.div_(total_samples).to(model_state[name].dtype)
            for name, value in state_sum.items()
        })
        self.guide = guide_sum.div_(total_samples)


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for images, labels in loader:
        predictions = model(images.to(device)).argmax(dim=1)
        correct += (predictions == labels.to(device)).sum()
    return correct.item() / len(loader.dataset)
