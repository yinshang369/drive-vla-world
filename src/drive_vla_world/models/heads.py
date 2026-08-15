"""Conditioned occupancy and waypoint prediction heads."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class FiLM(nn.Module):
    def __init__(self, channels: int, condition_channels: int) -> None:
        super().__init__()
        self.conditioner = nn.Linear(condition_channels, 2 * channels)

    def forward(self, features: Tensor, condition: Tensor) -> Tensor:
        scale, shift = self.conditioner(condition).chunk(2, dim=1)
        return features * (1 + scale[:, :, None, None]) + shift[:, :, None, None]


class OccupancyHead(nn.Module):
    def __init__(self, channels: int, horizons: int, classes: int, spatial_shape: tuple[int, int] = (100, 100)) -> None:
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(channels, horizons * classes, 1),
        )
        self.horizons, self.classes, self.spatial_shape = horizons, classes, spatial_shape

    def forward(self, features: Tensor) -> Tensor:
        height, width = self.spatial_shape
        logits = self.decoder(torch.nn.functional.interpolate(features, size=self.spatial_shape, mode="bilinear", align_corners=False))
        return logits.view(features.shape[0], self.horizons, self.classes, height, width)


class WaypointHead(nn.Module):
    def __init__(self, channels: int, waypoint_count: int) -> None:
        super().__init__()
        self.decoder = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, channels), nn.ReLU(inplace=True), nn.Linear(channels, 2 * waypoint_count))
        self.waypoint_count = waypoint_count

    def forward(self, features: Tensor) -> Tensor:
        return self.decoder(features).view(features.shape[0], self.waypoint_count, 2)
