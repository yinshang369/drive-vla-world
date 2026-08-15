"""Temporal nuScenes adapter with an intentionally small, auditable surface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from drive_vla_world.config import ModelConfig
from drive_vla_world.domain import ModelBatch


@dataclass(frozen=True)
class TemporalSample:
    images: torch.Tensor
    intrinsics: torch.Tensor
    camera_to_ego: torch.Tensor
    timestamps: torch.Tensor
    instruction: str
    ego_to_world: torch.Tensor
    ego_speed: torch.Tensor | None = None
    occupancy_targets: torch.Tensor | None = None
    occupancy_mask: torch.Tensor | None = None
    depth_targets: torch.Tensor | None = None
    depth_mask: torch.Tensor | None = None
    waypoint_targets: torch.Tensor | None = None
    waypoint_mask: torch.Tensor | None = None
    collision_targets: torch.Tensor | None = None
    instruction_adherence_targets: torch.Tensor | None = None


class NuScenesTemporalDataset:
    """Dataset facade; ``from_model_batches`` provides a deterministic adapter seam.

    Raw nuScenes installations are deliberately not mutated: the index and manifest
    own eligibility/split decisions, while this class converts known-good records.
    """
    def __init__(self, index=None, manifest=None, split: str | None = None, config: ModelConfig = ModelConfig(), *, model_batches: Sequence[ModelBatch] = ()):
        if not isinstance(config, ModelConfig): raise ValueError("config must be a ModelConfig")
        if split is not None and split not in {"train", "val", "test"}: raise ValueError("split must be train, val, or test")
        self.index, self.manifest, self.split, self.config = index, manifest, split, config
        self._batches = tuple(model_batches)
        if not self._batches: raise ValueError("raw table loading requires an indexed record adapter")

    @classmethod
    def from_model_batches(cls, batches: Sequence[ModelBatch], *, config: ModelConfig) -> "NuScenesTemporalDataset":
        return cls(config=config, model_batches=tuple(batches))

    def __len__(self) -> int: return len(self._batches)

    def __getitem__(self, position: int) -> TemporalSample:
        value = self._batches[position]
        if value.cameras.images.shape[0] != 1: raise ValueError("source records must contain one sample")
        if value.cameras.images.shape[1:4] != (self.config.historical_frames, self.config.camera_count, 3):
            raise ValueError("source record camera geometry does not match config")
        return TemporalSample(value.cameras.images[0], value.cameras.intrinsics[0], value.cameras.camera_to_ego[0], value.cameras.timestamps[0], value.instruction, value.ego_to_world[0],
            None if value.ego_speed is None else value.ego_speed[0], None if value.occupancy_targets is None else value.occupancy_targets[0], None if value.occupancy_mask is None else value.occupancy_mask[0],
            None if value.depth_targets is None else value.depth_targets[0], None if value.depth_mask is None else value.depth_mask[0], None if value.waypoint_targets is None else value.waypoint_targets[0], None if value.waypoint_mask is None else value.waypoint_mask[0], None if value.collision_targets is None else value.collision_targets[0], None if value.instruction_adherence_targets is None else value.instruction_adherence_targets[0])
