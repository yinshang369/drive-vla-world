"""Image feature backbone kept small enough for the development GPU profile."""

from __future__ import annotations

from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18Backbone(nn.Module):
    """ResNet-18 feature extractor with an explicit early-stage freeze API."""

    def __init__(self, out_channels: int = 32, pretrained: bool = False) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        network = resnet18(weights=weights)
        self.stem = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool)
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.layer3 = network.layer3
        self.layer4 = network.layer4
        self.projection = nn.Conv2d(512, out_channels, kernel_size=1)

    def freeze_early_stages(self, stages: int = 2) -> None:
        """Disable gradients for the first ``stages`` visual stages."""
        if stages < 0 or stages > 5:
            raise ValueError("stages must be between zero and five")
        for module in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4)[:stages]:
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def forward(self, images: Tensor) -> Tensor:
        features = self.stem(images)
        features = self.layer1(features)
        features = self.layer2(features)
        features = self.layer3(features)
        return self.projection(self.layer4(features))
