"""Validated tensor contracts shared by data loading and model code."""

from dataclasses import dataclass, replace
from typing import Optional

import torch
from torch import Tensor


@dataclass(frozen=True, init=False)
class CameraBatch:
    """Historical calibrated camera observations in the ego coordinate system."""

    images: Tensor
    intrinsics: Optional[Tensor]
    extrinsics: Optional[Tensor]
    timestamps: Optional[Tensor]

    def __init__(
        self,
        images: Tensor,
        intrinsics: Optional[Tensor],
        extrinsics: Optional[Tensor] = None,
        timestamps: Optional[Tensor] = None,
        *,
        camera_to_ego: Optional[Tensor] = None,
    ) -> None:
        """Create a calibrated batch.

        ``extrinsics`` is retained as the interoperable constructor name while
        ``camera_to_ego`` names its unambiguous frame convention.
        """
        if extrinsics is not None and camera_to_ego is not None:
            raise ValueError("provide either extrinsics or camera_to_ego, not both")
        object.__setattr__(self, "images", images)
        object.__setattr__(self, "intrinsics", intrinsics)
        object.__setattr__(
            self,
            "extrinsics",
            camera_to_ego if camera_to_ego is not None else extrinsics,
        )
        object.__setattr__(self, "timestamps", timestamps)
        self.validate()

    @property
    def camera_to_ego(self) -> Optional[Tensor]:
        """Camera-to-ego SE(3) transforms, also known as extrinsics."""
        return self.extrinsics

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.images, Tensor) or self.images.ndim != 6:
            raise ValueError("images must have shape [B,T,6,3,H,W]")
        batch, steps, cameras, channels, height, width = self.images.shape
        if batch <= 0 or steps <= 0 or height <= 0 or width <= 0:
            raise ValueError("images must have non-empty batch, time, and spatial axes")
        if cameras != 6:
            raise ValueError("images must contain six cameras")
        if channels != 3:
            raise ValueError("images must have three channels")
        self._validate_intrinsics(batch, steps)
        self._validate_camera_to_ego(batch, steps)
        self._validate_timestamps(batch, steps)

    def _validate_intrinsics(self, batch: int, steps: int) -> None:
        if not isinstance(self.intrinsics, Tensor):
            raise ValueError("intrinsics are required")
        if self.intrinsics.shape != (batch, steps, 6, 3, 3):
            raise ValueError("intrinsics must have shape [B,T,6,3,3] matching images")
        if not torch.isfinite(self.intrinsics).all():
            raise ValueError("intrinsics must be finite")

    def _validate_camera_to_ego(self, batch: int, steps: int) -> None:
        if not isinstance(self.camera_to_ego, Tensor):
            raise ValueError("camera_to_ego transforms are required")
        if self.camera_to_ego.shape != (batch, steps, 6, 4, 4):
            raise ValueError("camera_to_ego must have shape [B,T,6,4,4] matching images")
        if not torch.isfinite(self.camera_to_ego).all():
            raise ValueError("camera_to_ego transforms must be finite")
        determinants = torch.linalg.det(self.camera_to_ego[..., :3, :3])
        if not torch.isfinite(determinants).all() or torch.any(determinants.abs() < 1e-8):
            raise ValueError("camera_to_ego transforms must be invertible")

    def _validate_timestamps(self, batch: int, steps: int) -> None:
        if not isinstance(self.timestamps, Tensor):
            raise ValueError("timestamps are required")
        if self.timestamps.shape != (batch, steps):
            raise ValueError("timestamps must have shape [B,T] matching images")
        if not torch.isfinite(self.timestamps).all():
            raise ValueError("timestamps must be finite")
        if torch.any(self.timestamps[:, 1:] < self.timestamps[:, :-1]):
            raise ValueError("timestamps must be monotonic")


@dataclass(frozen=True)
class ModelBatch:
    """Inputs and optional supervision for one model forward pass."""

    cameras: CameraBatch
    instruction: str
    ego_speed: Optional[Tensor] = None
    occupancy_targets: Optional[Tensor] = None
    waypoint_targets: Optional[Tensor] = None

    def with_instruction(self, instruction: str) -> "ModelBatch":
        if not instruction:
            raise ValueError("instruction must be non-empty")
        return replace(self, instruction=instruction)


@dataclass(frozen=True)
class ModelOutput:
    """Learned world-model and ego-frame waypoint predictions."""

    occupancy_logits: Tensor
    depth_logits: Tensor
    waypoints: Tensor
