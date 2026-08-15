"""CPU-only collation from temporal samples into the validated core contract."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import torch

from drive_vla_world.domain import CameraBatch, ModelBatch


def _stack(items: Sequence[torch.Tensor | None], name: str) -> torch.Tensor | None:
    if all(value is None for value in items):
        return None
    if any(value is None for value in items):
        raise ValueError(f"{name} must be present for every item or none")
    values = [value.cpu() for value in items if value is not None]
    if any(value.shape != values[0].shape for value in values):
        raise ValueError(f"{name} geometry differs across items")
    return torch.stack(values)


def collate_model_batches(items: Sequence[object]) -> ModelBatch:
    """Stack one-item ``ModelBatch`` values without silently changing geometry."""
    if not items:
        raise ValueError("cannot collate an empty sequence")
    unbatched = hasattr(items[0], "images")
    if unbatched:
        images = torch.stack([item.images.cpu() for item in items]); intrinsics = torch.stack([item.intrinsics.cpu() for item in items]); extrinsics = torch.stack([item.camera_to_ego.cpu() for item in items]); timestamps = torch.stack([item.timestamps.cpu() for item in items])
    else:
        images = torch.cat([item.cameras.images.cpu() for item in items]); intrinsics = torch.cat([item.cameras.intrinsics.cpu() for item in items]); extrinsics = torch.cat([item.cameras.camera_to_ego.cpu() for item in items]); timestamps = torch.cat([item.cameras.timestamps.cpu() for item in items])
    if len({tuple(images.shape[1:])}) != 1:
        raise ValueError("camera geometry differs across items")
    def cat(name: str) -> torch.Tensor | None:
        values = [getattr(item, name) for item in items]
        if all(value is None for value in values): return None
        if any(value is None for value in values): raise ValueError(f"{name} must be present for every item or none")
        tensors = [value.cpu() for value in values]
        if any(value.shape[1:] != tensors[0].shape[1:] for value in tensors): raise ValueError(f"{name} geometry differs across items")
        return torch.stack(tensors) if unbatched else torch.cat(tensors)
    return ModelBatch(CameraBatch(images, intrinsics, extrinsics, timestamps),
        [item.instruction for item in items], torch.stack([item.ego_to_world.cpu() for item in items]) if unbatched else torch.cat([item.ego_to_world.cpu() for item in items]),
        ego_speed=cat("ego_speed"), occupancy_targets=cat("occupancy_targets"), occupancy_mask=cat("occupancy_mask"),
        depth_targets=cat("depth_targets"), depth_mask=cat("depth_mask"), waypoint_targets=cat("waypoint_targets"),
        waypoint_mask=cat("waypoint_mask"), collision_targets=cat("collision_targets"),
        instruction_adherence_targets=cat("instruction_adherence_targets"),
        scene_tokens=tuple(getattr(item, "scene_token", "") or "batch" for item in items),
        sample_tokens=tuple(getattr(item, "sample_token", "") or "batch" for item in items),
        content_hashes=tuple(getattr(item, "content_hash", "unknown") or "unknown" for item in items))
