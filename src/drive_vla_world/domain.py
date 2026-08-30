"""Validated tensor contracts shared by data loading and model code."""

from dataclasses import dataclass, replace
from typing import Mapping, Optional, Tuple

import torch
from torch import Tensor

# Documented instruction origins.  ``trajectory_heuristic`` means the text was
# auto-derived from future motion, so it is a controlled language input and
# never independent supervision; ``fixture_authored`` marks checked-in demo text.
INSTRUCTION_PROVENANCE = frozenset({"trajectory_heuristic", "fixture_authored"})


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
        determinants = torch.linalg.det(self.camera_to_ego)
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
    instruction: Tuple[str, ...]
    ego_to_world: Tensor
    ego_speed: Optional[Tensor] = None
    ego_yaw_rate: Optional[Tensor] = None
    occupancy_targets: Optional[Tensor] = None
    occupancy_mask: Optional[Tensor] = None
    depth_targets: Optional[Tensor] = None
    depth_mask: Optional[Tensor] = None
    waypoint_targets: Optional[Tensor] = None
    waypoint_mask: Optional[Tensor] = None
    collision_targets: Optional[Tensor] = None
    collision_mask: Optional[Tensor] = None
    instruction_adherence_targets: Optional[Tensor] = None
    instruction_adherence_mask: Optional[Tensor] = None
    content_hash: Optional[str] = None
    scene_tokens: Optional[Tuple[str, ...]] = None
    sample_tokens: Optional[Tuple[str, ...]] = None
    content_hashes: Optional[Tuple[str, ...]] = None
    instruction_provenance: Optional[Tuple[str, ...]] = None
    # Per-item, per-camera data-root-relative paths for replay artifacts; the
    # tensors above remain the only model inputs.
    camera_paths: Optional[Tuple[Optional[Mapping[str, str]], ...]] = None

    def __post_init__(self) -> None:
        batch, steps = self.cameras.images.shape[:2]
        if (
            not isinstance(self.instruction, tuple)
            or len(self.instruction) != batch
            or any(not isinstance(value, str) or not value for value in self.instruction)
        ):
            raise ValueError("instruction must contain one instruction per sample")
        if not isinstance(self.ego_to_world, Tensor) or self.ego_to_world.shape != (batch, steps, 4, 4):
            raise ValueError("ego_to_world must have shape [B,T,4,4] matching cameras")
        if self.ego_to_world.device != self.cameras.images.device:
            raise ValueError("ego_to_world and camera images must share a device")
        if not torch.isfinite(self.ego_to_world).all():
            raise ValueError("ego_to_world must be finite")
        rotation = self.ego_to_world[..., :3, :3]
        identity = torch.eye(3, device=rotation.device, dtype=rotation.dtype)
        if not torch.allclose(rotation.transpose(-1, -2) @ rotation, identity, atol=1e-5, rtol=1e-5):
            raise ValueError("ego_to_world rotations must be proper rotations")
        if not torch.allclose(torch.linalg.det(rotation), torch.ones_like(torch.linalg.det(rotation)), atol=1e-5, rtol=1e-5):
            raise ValueError("ego_to_world rotations must be proper rotations")
        expected_bottom = torch.zeros_like(self.ego_to_world[..., 3, :])
        expected_bottom[..., 3] = 1
        if not torch.allclose(self.ego_to_world[..., 3, :], expected_bottom, atol=1e-6, rtol=0):
            raise ValueError("ego_to_world bottom row must be [0, 0, 0, 1]")
        self._validate_supervision(batch, steps)
        if self.content_hash is not None and (not isinstance(self.content_hash, str) or not self.content_hash):
            raise ValueError("content_hash must be a non-empty string when provided")
        for name in ("scene_tokens", "sample_tokens", "content_hashes"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, tuple) or len(value) != batch or any(not isinstance(token, str) or not token for token in value)):
                raise ValueError(f"{name} must be non-empty strings with one value per batch item")
        if self.instruction_provenance is not None:
            provenance = self.instruction_provenance
            if (
                not isinstance(provenance, tuple)
                or len(provenance) != batch
                or any(value not in INSTRUCTION_PROVENANCE for value in provenance)
            ):
                raise ValueError(
                    "instruction_provenance must contain one documented value per batch item: "
                    + ", ".join(sorted(INSTRUCTION_PROVENANCE))
                )
        if self.camera_paths is not None:
            paths = self.camera_paths
            if not isinstance(paths, tuple) or len(paths) != batch or any(
                item is not None and (not isinstance(item, Mapping) or any(not isinstance(key, str) or not isinstance(value, str) for key, value in item.items()))
                for item in paths
            ):
                raise ValueError("camera_paths must provide one optional string mapping per batch item")

    def _validate_supervision(self, batch: int, steps: int) -> None:
        for name in ("occupancy_targets", "depth_targets", "waypoint_targets", "collision_targets", "instruction_adherence_targets"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Tensor):
                raise ValueError(f"{name} must be a tensor")
        if self.occupancy_targets is not None and (self.occupancy_targets.ndim != 4 or self.occupancy_targets.shape[0] != batch):
            raise ValueError("occupancy_targets must have shape [B,Horizon,Height,Width]")
        if self.depth_targets is not None and (self.depth_targets.ndim != 5 or self.depth_targets.shape[:3] != (batch, steps, 6)):
            raise ValueError("depth_targets must have shape [B,T,6,Height,Width]")
        if self.waypoint_targets is not None and (self.waypoint_targets.ndim != 3 or self.waypoint_targets.shape[0] != batch or self.waypoint_targets.shape[-1] != 2 or self.waypoint_targets.shape[1] == 0):
            raise ValueError("waypoint_targets must have non-empty shape [B,Waypoint,2]")
        for target_name, mask_name in (("occupancy_targets", "occupancy_mask"), ("depth_targets", "depth_mask"), ("waypoint_targets", "waypoint_mask")):
            target, mask = getattr(self, target_name), getattr(self, mask_name)
            expected_shape = target.shape[:-1] if target_name == "waypoint_targets" and target is not None else (target.shape if target is not None else None)
            if mask is not None and (target is None or not isinstance(mask, Tensor) or mask.dtype != torch.bool or mask.shape != expected_shape):
                raise ValueError(f"{mask_name} must be a boolean mask matching {target_name}")
        for name in ("collision_targets", "instruction_adherence_targets"):
            value = getattr(self, name)
            if value is not None and value.shape != (batch,):
                raise ValueError(f"{name} must have shape [B]")
        for name in ("collision_mask", "instruction_adherence_mask"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, Tensor) or value.dtype != torch.bool or value.shape != (batch,)):
                raise ValueError(f"{name} must be a boolean mask with shape [B]")
        if self.ego_yaw_rate is not None and (not isinstance(self.ego_yaw_rate, Tensor) or self.ego_yaw_rate.shape not in {(batch,), (batch, 1)}):
            raise ValueError("ego_yaw_rate must have shape [B] or [B,1]")

    def with_instruction(self, instruction: Tuple[str, ...]) -> "ModelBatch":
        return replace(self, instruction=instruction)


@dataclass(frozen=True)
class ModelOutput:
    """Learned world-model and ego-frame waypoint predictions."""

    occupancy_logits: Tensor
    depth_logits: Tensor
    waypoints: Tensor
    collision_predictions: Optional[Tensor] = None

    def __post_init__(self) -> None:
        if not isinstance(self.occupancy_logits, Tensor) or self.occupancy_logits.ndim != 5:
            raise ValueError("occupancy_logits must have shape [B,Horizon,Class,Height,Width]")
        if not isinstance(self.depth_logits, Tensor) or self.depth_logits.ndim != 6:
            raise ValueError("depth_logits must have shape [B,T,Camera,Depth,Height,Width]")
        if not isinstance(self.waypoints, Tensor) or self.waypoints.ndim != 3 or self.waypoints.shape[-1] != 2:
            raise ValueError("waypoints must have shape [B,Waypoint,2]")
        batch = self.occupancy_logits.shape[0]
        if self.depth_logits.shape[0] != batch or self.waypoints.shape[0] != batch:
            raise ValueError("all model outputs must share a batch axis")
        tensors = (self.occupancy_logits, self.depth_logits, self.waypoints)
        if any(tensor.device != self.occupancy_logits.device for tensor in tensors) or not all(torch.isfinite(tensor).all() for tensor in tensors):
            raise ValueError("model output tensors must be finite and share a device")
        if self.collision_predictions is not None and (not isinstance(self.collision_predictions, Tensor) or self.collision_predictions.shape != (batch,) or self.collision_predictions.device != self.occupancy_logits.device):
            raise ValueError("collision_predictions must have shape [B] on the output device")
