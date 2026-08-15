"""Deterministic analytical scenes that exercise the production batch contract."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
import torch

from drive_vla_world.config import GeometryConfig, ModelConfig
from drive_vla_world.domain import CameraBatch, ModelBatch


@lru_cache(maxsize=1)
def synthetic_scene_spec() -> dict[str, object]:
    """Load and validate the checked-in sole specification for the analytical scene."""
    path = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "synthetic_scene.json"
    scene = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema_version": 1, "source": "synthetic", "instruction": "turn left"}
    if not all(scene.get(key) == value for key, value in required.items()):
        raise ValueError("synthetic scene fixture has an unsupported identity")
    positive = ("frames", "cameras", "image_size", "bev_cells", "depth_bins", "occupancy_horizons", "occupancy_classes", "waypoints")
    if any(not isinstance(scene.get(key), int) or scene[key] <= 0 for key in positive):
        raise ValueError("synthetic scene fixture requires positive integer dimensions")
    if scene["cameras"] != 6 or not isinstance(scene.get("moving_objects"), list) or len(scene["moving_objects"]) != 2:
        raise ValueError("synthetic scene fixture must specify six cameras and two moving objects")
    return scene


def synthetic_model_config() -> ModelConfig:
    """Return the explicit compact production configuration used by smoke tests."""
    scene = synthetic_scene_spec()
    cells = int(scene["bev_cells"])
    return ModelConfig(
        historical_frames=int(scene["frames"]),
        camera_count=int(scene["cameras"]),
        image_height=int(scene["image_size"]),
        image_width=int(scene["image_size"]),
        occupancy_horizons=int(scene["occupancy_horizons"]),
        occupancy_classes=int(scene["occupancy_classes"]),
        waypoint_count=int(scene["waypoints"]),
        geometry=GeometryConfig(x_bound=(-cells / 2, cells / 2, 1.0), y_bound=(-cells / 2, cells / 2, 1.0), depth_bins=int(scene["depth_bins"])),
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
        scene = synthetic_scene_spec()
        frames, cameras, size = int(scene["frames"]), int(scene["cameras"]), int(scene["image_size"])
        cells, horizons, waypoints = int(scene["bev_cells"]), int(scene["occupancy_horizons"]), int(scene["waypoints"])
        generator = torch.Generator().manual_seed(self.seed + index * 10_007)
        images = torch.zeros(1, frames, cameras, 3, size, size)
        # Six camera-specific analytical renders: two moving bright objects.
        for time in range(frames):
            for camera in range(cameras):
                images[0, time, camera, 0, 3 + time, (camera * 2 + time) % size] = 1.0
                images[0, time, camera, 1, size - 5 - time, (camera * 3 - time) % size] = 0.5
        images += torch.rand(images.shape, generator=generator) * 0.01
        intrinsics = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, frames, cameras, 1, 1)
        intrinsics[..., 0, 0] = intrinsics[..., 1, 1] = 12.0
        intrinsics[..., 0, 2] = intrinsics[..., 1, 2] = 7.5
        camera_to_ego = torch.eye(4).view(1, 1, 1, 4, 4).repeat(1, frames, cameras, 1, 1)
        camera_to_ego[..., 0, 3] = torch.linspace(-1.5, 1.5, cameras).view(1, 1, cameras)
        ego_to_world = torch.eye(4).view(1, 1, 4, 4).repeat(1, frames, 1, 1)
        ego_to_world[0, :, 0, 3] = torch.arange(frames) * 0.5
        occupancy = torch.zeros(1, horizons, cells, cells, dtype=torch.long)
        for horizon in range(horizons):
            occupancy[0, horizon, 6, 4 + horizon] = 1
            occupancy[0, horizon, 8 - horizon // 2, 7] = 2
        occupancy_mask = torch.ones_like(occupancy, dtype=torch.bool)
        occupancy_mask[..., 0, :] = False
        depth = torch.full((1, frames, cameras, 1, 1), 255, dtype=torch.long)
        depth_mask = torch.zeros_like(depth, dtype=torch.bool)
        depth[:, :, ::2, 0, 0] = 1
        depth_mask[:, :, ::2, 0, 0] = True
        waypoint_targets = torch.stack((torch.arange(1, waypoints + 1, dtype=torch.float32), -0.05 * torch.arange(waypoints, dtype=torch.float32) ** 2), dim=-1).unsqueeze(0)
        digest = hashlib.sha256(images.numpy().tobytes() + occupancy.numpy().tobytes() + str(self.seed).encode()).hexdigest()
        return ModelBatch(CameraBatch(images, intrinsics, camera_to_ego, torch.arange(frames, dtype=torch.float32).unsqueeze(0) * 0.5), str(scene["instruction"]), ego_to_world,
            ego_speed=torch.tensor([[4.0]]), occupancy_targets=occupancy, occupancy_mask=occupancy_mask,
            depth_targets=depth, depth_mask=depth_mask, waypoint_targets=waypoint_targets,
            waypoint_mask=torch.ones(1, waypoints, dtype=torch.bool), collision_targets=torch.tensor([0.0]),
            instruction_adherence_targets=torch.tensor([1.0]), content_hash=digest)
