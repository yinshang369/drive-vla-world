"""Deterministic calibrated scenes generated from one coherent 3D world."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from functools import lru_cache
from importlib.resources import files
from typing import Any

import torch

from drive_vla_world.config import GeometryConfig, ModelConfig
from drive_vla_world.domain import CameraBatch, ModelBatch
from drive_vla_world.geometry.projection import project_points
from drive_vla_world.semantics import SEMANTIC_IDS


@lru_cache(maxsize=1)
def synthetic_scene_spec() -> dict[str, object]:
    """Load and validate the checked-in sole specification for the analytical scene."""
    scene = json.loads(
        files("drive_vla_world.data").joinpath("synthetic_scene.json").read_text(encoding="utf-8")
    )
    required = {"schema_version": 1, "source": "synthetic", "instruction": "turn left"}
    if not all(scene.get(key) == value for key, value in required.items()):
        raise ValueError("synthetic scene fixture has an unsupported identity")
    positive = (
        "frames",
        "cameras",
        "image_size",
        "bev_cells",
        "depth_bins",
        "occupancy_horizons",
        "occupancy_classes",
        "waypoints",
    )
    if any(not isinstance(scene.get(key), int) or scene[key] <= 0 for key in positive):
        raise ValueError("synthetic scene fixture requires positive integer dimensions")
    objects = scene.get("moving_objects")
    if scene["cameras"] != 6 or not isinstance(objects, list) or len(objects) != 2:
        raise ValueError("synthetic scene fixture must specify six cameras and two moving objects")
    actual_ids = {str(item["name"]): int(item["semantic_id"]) for item in objects}
    if actual_ids != {"vehicle": SEMANTIC_IDS["vehicle"], "pedestrian": SEMANTIC_IDS["pedestrian"]}:
        raise ValueError("synthetic object semantic IDs must use the canonical mapping")
    if len(scene.get("timestamps", [])) != scene["frames"]:
        raise ValueError("synthetic timestamps must match historical frames")
    calibration = scene.get("camera_calibration", {})
    if len(calibration.get("translations", [])) != scene["cameras"]:
        raise ValueError("synthetic calibration must cover all cameras")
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
        geometry=GeometryConfig(
            x_bound=(-cells / 2, cells / 2, 1.0),
            y_bound=(-cells / 2, cells / 2, 1.0),
            depth_bins=int(scene["depth_bins"]),
            depth_bound=(0.0, 4.0),
        ),
    )


def _object_points(scene: dict[str, object], timestamp: float) -> torch.Tensor:
    return torch.tensor(
        [
            [initial + timestamp * velocity for initial, velocity in zip(item["initial_world_xyz"], item["velocity_xyz"])]
            for item in scene["moving_objects"]
        ],
        dtype=torch.float32,
    )


def _camera_calibration(scene: dict[str, object]) -> tuple[torch.Tensor, torch.Tensor]:
    frames, cameras = int(scene["frames"]), int(scene["cameras"])
    calibration = scene["camera_calibration"]
    intrinsics = torch.tensor(calibration["intrinsics"], dtype=torch.float32)
    intrinsics = intrinsics.view(1, 1, 1, 3, 3).repeat(1, frames, cameras, 1, 1)
    camera_to_ego = torch.eye(4).view(1, 1, 1, 4, 4).repeat(1, frames, cameras, 1, 1)
    camera_to_ego[..., :3, 3] = torch.tensor(calibration["translations"], dtype=torch.float32).view(
        1, 1, cameras, 3
    )
    return intrinsics, camera_to_ego


def _update_hash(digest: Any, name: str, value: object) -> None:
    digest.update(name.encode("utf-8"))
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    else:
        digest.update(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def compute_sample_content_hash(sample: ModelBatch) -> str:
    """Hash the complete canonical sample and its packaged semantic specification."""
    digest = hashlib.sha256()
    _update_hash(digest, "scene_spec", synthetic_scene_spec())
    values = {
        "images": sample.cameras.images,
        "intrinsics": sample.cameras.intrinsics,
        "camera_to_ego": sample.cameras.camera_to_ego,
        "timestamps": sample.cameras.timestamps,
        "instruction": sample.instruction,
        "instruction_provenance": sample.instruction_provenance,
        "ego_to_world": sample.ego_to_world,
        "ego_speed": sample.ego_speed,
        "occupancy_targets": sample.occupancy_targets,
        "occupancy_mask": sample.occupancy_mask,
        "depth_targets": sample.depth_targets,
        "depth_mask": sample.depth_mask,
        "waypoint_targets": sample.waypoint_targets,
        "waypoint_mask": sample.waypoint_mask,
        "collision_targets": sample.collision_targets,
        "instruction_adherence_targets": sample.instruction_adherence_targets,
    }
    for name, value in values.items():
        _update_hash(digest, name, value)
    return digest.hexdigest()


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
        timestamps = torch.tensor(scene["timestamps"], dtype=torch.float32).unsqueeze(0)
        intrinsics, camera_to_ego = _camera_calibration(scene)
        ego_to_world = torch.eye(4).view(1, 1, 4, 4).repeat(1, frames, 1, 1)

        generator = torch.Generator().manual_seed(self.seed + index * 10_007)
        images = torch.rand((1, frames, cameras, 3, size, size), generator=generator) * 0.01
        depth = torch.full((1, frames, cameras, 1, 1), 255, dtype=torch.long)
        depth_mask = torch.zeros_like(depth, dtype=torch.bool)
        evidence_values = ((0, 1.0), (1, 0.75))
        for time_index, timestamp in enumerate(scene["timestamps"]):
            world_points = _object_points(scene, float(timestamp))
            for camera_index in range(cameras):
                camera_from_world = torch.linalg.inv(camera_to_ego[0, time_index, camera_index])
                uv, valid = project_points(
                    world_points,
                    intrinsics[0, time_index, camera_index],
                    camera_from_world,
                )
                camera_points = world_points @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
                for object_index, (channel, intensity) in enumerate(evidence_values):
                    column, row = (int(round(value)) for value in uv[object_index].tolist())
                    if bool(valid[object_index]) and 0 <= row < size and 0 <= column < size:
                        images[0, time_index, camera_index, channel, row, column] = intensity
                if camera_index % 2 == 0:
                    visible = torch.where(valid)[0]
                    if len(visible):
                        closest = visible[camera_points[visible, 2].argmin()]
                        edges=torch.tensor(synthetic_model_config().geometry.depth_edges,dtype=camera_points.dtype)
                        depth_bin=int((torch.bucketize(camera_points[closest,2],edges,right=True)-1).clamp(0,int(scene["depth_bins"])-1))
                        depth[0, time_index, camera_index, 0, 0] = depth_bin
                        depth_mask[0, time_index, camera_index, 0, 0] = True

        occupancy = torch.full(
            (1, horizons, cells, cells), SEMANTIC_IDS["drivable"], dtype=torch.long
        )
        current_time = float(scene["timestamps"][-1])
        for horizon in range(horizons):
            points = _object_points(scene, current_time + horizon)
            for object_index, item in enumerate(scene["moving_objects"]):
                column = int(torch.floor(points[object_index, 0] + cells / 2).item())
                row = int(torch.floor(points[object_index, 1] + cells / 2).item())
                if 0 <= row < cells and 0 <= column < cells:
                    occupancy[0, horizon, row, column] = int(item["semantic_id"])
        occupancy_mask = torch.ones_like(occupancy, dtype=torch.bool)
        occupancy_mask[..., 0, :] = False
        waypoint_steps = torch.arange(1, waypoints + 1, dtype=torch.float32)
        waypoint_targets = torch.stack(
            (waypoint_steps, 0.05 * torch.arange(waypoints, dtype=torch.float32) ** 2), dim=-1
        ).unsqueeze(0)
        sample = ModelBatch(
            CameraBatch(images, intrinsics, camera_to_ego, timestamps),
            (str(scene["instruction"]),),
            ego_to_world,
            ego_speed=torch.tensor([[4.0]]),
            occupancy_targets=occupancy,
            occupancy_mask=occupancy_mask,
            depth_targets=depth,
            depth_mask=depth_mask,
            waypoint_targets=waypoint_targets,
            waypoint_mask=torch.ones(1, waypoints, dtype=torch.bool),
            collision_targets=torch.tensor([0.0]),
            instruction_adherence_targets=torch.tensor([1.0]),
            instruction_provenance=("fixture_authored",),
        )
        return replace(sample, content_hash=compute_sample_content_hash(sample))
