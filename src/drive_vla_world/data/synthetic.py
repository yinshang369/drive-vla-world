"""Deterministic analytical scenes that exercise the production batch contract."""

from __future__ import annotations

import hashlib
import torch

from drive_vla_world.config import GeometryConfig, ModelConfig
from drive_vla_world.domain import CameraBatch, ModelBatch


def synthetic_model_config() -> ModelConfig:
    """Return the explicit compact production configuration used by smoke tests."""
    return ModelConfig(
        historical_frames=3,
        image_height=16,
        image_width=16,
        occupancy_horizons=4,
        occupancy_classes=4,
        waypoint_count=6,
        geometry=GeometryConfig(x_bound=(-6.0, 6.0, 1.0), y_bound=(-6.0, 6.0, 1.0), depth_bins=2),
    )


class SyntheticDataset:
    """A finite, seed-addressable collection of calibrated turn-left scenes."""

    def __init__(self, seed: int, count: int) -> None:
        if count <= 0:
            raise ValueError("count must be positive")
        self.seed, self.count = int(seed), int(count)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> ModelBatch:
        if index < 0 or index >= self.count:
            raise IndexError(index)
        generator = torch.Generator().manual_seed(self.seed + index * 10_007)
        images = torch.zeros(1, 3, 6, 3, 16, 16)
        # Six camera-specific analytical renders: two moving bright objects.
        for time in range(3):
            for camera in range(6):
                images[0, time, camera, 0, 3 + time, (camera * 2 + time) % 16] = 1.0
                images[0, time, camera, 1, 11 - time, (camera * 3 - time) % 16] = 0.5
        images += torch.rand(images.shape, generator=generator) * 0.01
        intrinsics = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 3, 6, 1, 1)
        intrinsics[..., 0, 0] = intrinsics[..., 1, 1] = 12.0
        intrinsics[..., 0, 2] = intrinsics[..., 1, 2] = 7.5
        camera_to_ego = torch.eye(4).view(1, 1, 1, 4, 4).repeat(1, 3, 6, 1, 1)
        camera_to_ego[..., 0, 3] = torch.linspace(-1.5, 1.5, 6).view(1, 1, 6)
        ego_to_world = torch.eye(4).view(1, 1, 4, 4).repeat(1, 3, 1, 1)
        ego_to_world[0, :, 0, 3] = torch.tensor([0.0, 0.5, 1.0])
        occupancy = torch.zeros(1, 4, 12, 12, dtype=torch.long)
        for horizon in range(4):
            occupancy[0, horizon, 6, 4 + horizon] = 1
            occupancy[0, horizon, 8 - horizon // 2, 7] = 2
        occupancy_mask = torch.ones_like(occupancy, dtype=torch.bool)
        occupancy_mask[..., 0, :] = False
        depth = torch.full((1, 3, 6, 1, 1), 255, dtype=torch.long)
        depth_mask = torch.zeros_like(depth, dtype=torch.bool)
        depth[:, :, ::2, 0, 0] = 1
        depth_mask[:, :, ::2, 0, 0] = True
        waypoints = torch.tensor([[[1.0, 0.0], [2.0, -0.1], [3.0, -0.3], [4.0, -0.6], [5.0, -1.0], [6.0, -1.5]]])
        digest = hashlib.sha256(images.numpy().tobytes() + occupancy.numpy().tobytes() + str(self.seed).encode()).hexdigest()
        return ModelBatch(CameraBatch(images, intrinsics, camera_to_ego, torch.tensor([[0.0, 0.5, 1.0]])), "turn left", ego_to_world,
            ego_speed=torch.tensor([[4.0]]), occupancy_targets=occupancy, occupancy_mask=occupancy_mask,
            depth_targets=depth, depth_mask=depth_mask, waypoint_targets=waypoints,
            waypoint_mask=torch.ones(1, 6, dtype=torch.bool), collision_targets=torch.tensor([0.0]),
            instruction_adherence_targets=torch.tensor([1.0]), content_hash=digest)
