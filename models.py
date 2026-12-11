from torch import nn


def build_model(dataset: str) -> nn.Sequential:
    if dataset == "svhn":
        input_channels, image_size = 3, 32
        channels = (32, 64, 128, 256)
        stage_dropout, classifier_dropout = 0.25, 0.3
    elif dataset in {"mnist", "fashionmnist", "cifar10"}:
        input_channels, image_size = (3, 32) if dataset == "cifar10" else (1, 28)
        channels = (32, 64, 128)
        stage_dropout, classifier_dropout = 0.25, 0.3
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    layers = []
    for output_channels in channels:
        layers.extend((
            nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(stage_dropout),
        ))
        input_channels = output_channels
        image_size //= 2

    layers.extend((
        nn.Flatten(),
        nn.Linear(channels[-1] * image_size ** 2, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(classifier_dropout),
        nn.Linear(512, 128),
        nn.ReLU(inplace=True),
        nn.Linear(128, 10),
    ))
    return nn.Sequential(*layers)
