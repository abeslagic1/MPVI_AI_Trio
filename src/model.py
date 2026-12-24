"""ResNet-18 prilagođen malim slikama."""
import torch.nn as nn
import torchvision


def napravi_model(rezolucija, broj_klasa, pretreniran=True):
    """ResNet-18 s ImageNet težinama i novim izlaznim slojem.

    Za 28 i 64 px prvi filter je 3x3 bez max-poolinga, da se slika ne smanji prerano.
    """
    tezine = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretreniran else None
    model = torchvision.models.resnet18(weights=tezine)
    if rezolucija <= 64:
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, broj_klasa)
    return model
