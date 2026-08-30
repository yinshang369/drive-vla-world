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
    def identities(plural_name: str, singular_name: str | None = None) -> tuple[str, ...] | None:
        if unbatched:
            values = [getattr(item, singular_name or plural_name.removesuffix("s"), "") for item in items]
            if all(not value for value in values): return None
            if any(not isinstance(value, str) or not value for value in values): raise ValueError(f"{plural_name} must be present for every item or none")
            return tuple(values)
        groups = [getattr(item, plural_name, None) for item in items]
        if plural_name == "content_hashes":
            groups = [group if group is not None else ((item.content_hash,) if item.content_hash is not None and item.cameras.images.shape[0] == 1 else None) for item,group in zip(items,groups)]
        if all(group is None for group in groups): return None
        if any(group is None for group in groups): raise ValueError(f"{plural_name} must be present for every item or none")
        for item, group in zip(items, groups):
            if not isinstance(group, (tuple, list)) or len(group) != item.cameras.images.shape[0]:
                raise ValueError(f"{plural_name} length must match its item's batch size")
        return tuple(token for group in groups for token in group)
    if unbatched:
        instructions = [item.instruction for item in items]
    else:
        instructions = []
        for item in items:
            size=item.cameras.images.shape[0]
            if not isinstance(item.instruction, tuple) or len(item.instruction) != size:
                raise ValueError("batched ModelBatch instruction must contain one value per item")
            instructions.extend(item.instruction)
    instruction_value = tuple(instructions)
    return ModelBatch(CameraBatch(images, intrinsics, extrinsics, timestamps),
        instruction_value, torch.stack([item.ego_to_world.cpu() for item in items]) if unbatched else torch.cat([item.ego_to_world.cpu() for item in items]),
        ego_speed=cat("ego_speed"), ego_yaw_rate=cat("ego_yaw_rate"), occupancy_targets=cat("occupancy_targets"), occupancy_mask=cat("occupancy_mask"),
        depth_targets=cat("depth_targets"), depth_mask=cat("depth_mask"), waypoint_targets=cat("waypoint_targets"),
        waypoint_mask=cat("waypoint_mask"), collision_targets=cat("collision_targets"), collision_mask=cat("collision_mask"),
        instruction_adherence_targets=cat("instruction_adherence_targets"), instruction_adherence_mask=cat("instruction_adherence_mask"),
        scene_tokens=identities("scene_tokens", "scene_token"),
        sample_tokens=identities("sample_tokens", "sample_token"),
        content_hashes=identities("content_hashes", "content_hash"),
        instruction_provenance=identities("instruction_provenance", "instruction_provenance"),
        camera_paths=camera_paths(unbatched, items))


def camera_paths(unbatched: bool, items: Sequence[object]) -> tuple | None:
    """Carry per-item camera path mappings for replay artifacts, or None."""
    if unbatched:
        values = [getattr(item, "current_camera_paths", None) for item in items]
    else:
        groups = [getattr(item, "camera_paths", None) for item in items]
        if any(group is None for group in groups):
            return None
        values = [entry for group in groups for entry in group]
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError("camera_paths must be present for every item or none")
    return tuple(dict(value) for value in values)
