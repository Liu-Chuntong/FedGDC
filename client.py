from copy import deepcopy
from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


@dataclass
class ClientUpdate:
    model_state: dict[str, Tensor]
    sample_count: int
    uploaded_guide: Tensor | None


@torch.no_grad()
def exact_cosine_boundary_correction(
    raw_gradient: Tensor, guide_gradient: Tensor, tau: float
) -> tuple[Tensor, bool]:
    raw_norm = torch.linalg.vector_norm(raw_gradient)
    guide_norm = torch.linalg.vector_norm(guide_gradient)
    if raw_norm <= 1e-8 or guide_norm <= 1e-8:
        return raw_gradient, False

    cosine = (torch.dot(raw_gradient, guide_gradient) / (raw_norm * guide_norm)).clamp(-1, 1)
    if cosine >= tau:
        return raw_gradient, False

    boundary_sine = sqrt(1.0 - tau ** 2)
    if cosine == -1:
        guide_unit = guide_gradient / guide_norm
        pivot = torch.argmin(guide_unit.abs())
        orthogonal = torch.zeros_like(guide_unit)
        orthogonal[pivot] = 1
        orthogonal -= guide_unit[pivot] * guide_unit
        orthogonal /= torch.linalg.vector_norm(orthogonal)
        return raw_norm * (tau * guide_unit + boundary_sine * orthogonal), True

    coefficient = (raw_norm / guide_norm) * (
        tau * torch.sqrt(1.0 - cosine ** 2) / boundary_sine - cosine
    )
    return raw_gradient + coefficient * guide_gradient, True


def compute_local_guide(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tensor:
    model.eval()
    parameters = tuple(model.parameters())
    guide = [torch.zeros_like(parameter) for parameter in parameters]
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        gradients = torch.autograd.grad(F.cross_entropy(model(images), labels), parameters)
        weight = labels.size(0) / len(loader.dataset)
        for accumulated, gradient in zip(guide, gradients):
            accumulated.add_(gradient, alpha=weight)
    return torch.cat([gradient.flatten() for gradient in guide])


class FederatedClient:
    def __init__(self, dataset: Dataset, batch_size: int, seed: int):
        self.dataset = dataset
        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        self.last_uploaded_guide = None

    def train(
        self,
        global_model: nn.Module,
        global_guide: Tensor | None,
        *,
        device: torch.device,
        local_epochs: int,
        learning_rate: float,
        momentum: float,
        tau: float,
        upload_tau: float,
        always_upload: bool,
    ) -> ClientUpdate:
        model = deepcopy(global_model)
        fresh_guide = compute_local_guide(model, self.loader, device)
        previous = self.last_uploaded_guide
        uploaded_guide = None
        if always_upload or previous is None or (
            F.cosine_similarity(fresh_guide, previous.to(device), dim=0) < upload_tau
        ):
            uploaded_guide = fresh_guide.cpu()
            self.last_uploaded_guide = uploaded_guide

        model.train()
        parameters = tuple(model.parameters())
        optimizer = torch.optim.SGD(parameters, lr=learning_rate, momentum=momentum)
        for _ in range(local_epochs):
            for images, labels in self.loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                F.cross_entropy(model(images), labels).backward()
                if global_guide is not None:
                    gradient = torch.cat([parameter.grad.flatten() for parameter in parameters])
                    corrected, applied = exact_cosine_boundary_correction(
                        gradient, global_guide, tau
                    )
                    if applied:
                        offset = 0
                        for parameter in parameters:
                            size = parameter.numel()
                            parameter.grad.copy_(corrected[offset:offset + size].view_as(parameter))
                            offset += size
                optimizer.step()

        return ClientUpdate(dict(model.state_dict()), len(self.dataset), uploaded_guide)
