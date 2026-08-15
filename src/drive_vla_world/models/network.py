"""Compact end-to-end temporal world model and VLA prediction network."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from drive_vla_world.config import GeometryConfig, ModelConfig
from drive_vla_world.domain import ModelBatch, ModelOutput
from drive_vla_world.geometry.transforms import invert_se3

from .backbone import ResNet18Backbone
from .heads import FiLM, OccupancyHead, WaypointHead
from .language import InstructionEncoder
from .lift_splat import LiftSplatEncoder
from .temporal import ConvGRU
from .warp import warp_bev


def warp_bevs_to_current(
    bevs: Tensor, ego_to_world: Tensor, geometry: GeometryConfig = GeometryConfig()
) -> Tensor:
    """Express every historical BEV in the final frame's ego coordinate system."""
    if bevs.ndim != 5:
        raise ValueError("bevs must have shape [B,T,C,H,W]")
    batch, steps = bevs.shape[:2]
    if ego_to_world.shape != (batch, steps, 4, 4):
        raise ValueError("ego_to_world must have shape [B,T,4,4] matching bevs")
    if ego_to_world.device != bevs.device:
        raise ValueError("bevs and ego_to_world must share a device")
    current_from_world = invert_se3(ego_to_world[:, -1]).unsqueeze(1)
    previous_to_current = current_from_world @ ego_to_world
    return torch.stack(
        [warp_bev(bevs[:, step], previous_to_current[:, step], geometry) for step in range(steps)], dim=1
    )


class DriveVLAWorld(nn.Module):
    """Predict occupancy, categorical depth, and ego-frame waypoints from cameras."""

    def __init__(self, config: ModelConfig = ModelConfig(), pretrained_backbone: bool = False, feature_channels: int = 32) -> None:
        super().__init__()
        self.config = config
        self.backbone = ResNet18Backbone(feature_channels, pretrained_backbone)
        self.depth_head = nn.Conv2d(feature_channels, config.geometry.depth_bins, 1)
        self.lift_splat = LiftSplatEncoder(config.geometry)
        self.temporal = ConvGRU(feature_channels, feature_channels)
        self.temporal_enabled = True
        self.language = InstructionEncoder(feature_channels)
        self.language_enabled = True
        self.ego_state = nn.Sequential(nn.Linear(1, feature_channels), nn.ReLU(inplace=True), nn.Linear(feature_channels, feature_channels))
        self.film = FiLM(feature_channels, 2 * feature_channels)
        self.occupancy_head = OccupancyHead(feature_channels, config.occupancy_horizons, config.occupancy_classes, config.geometry.bev_shape)
        self.waypoint_head = WaypointHead(feature_channels, config.waypoint_count)

    def forward(self, batch: ModelBatch) -> ModelOutput:
        cameras = batch.cameras
        images = cameras.images
        batch_size, steps, cameras_count, _, image_height, image_width = images.shape
        flat_images = images.reshape(batch_size * steps * cameras_count, 3, image_height, image_width)
        flat_features = self.backbone(flat_images)
        _, channels, height, width = flat_features.shape
        features = flat_features.view(batch_size, steps, cameras_count, channels, height, width)
        depth_logits = self.depth_head(flat_features).view(batch_size, steps, cameras_count, self.config.geometry.depth_bins, height, width)
        bev_frames = []
        for step in range(steps):
            bev = self.lift_splat(
                features[:, step],
                depth_logits[:, step],
                cameras.intrinsics[:, step],
                cameras.camera_to_ego[:, step],
                input_size=(image_height, image_width),
            )
            bev_frames.append(bev)
        warped = warp_bevs_to_current(torch.stack(bev_frames, dim=1), batch.ego_to_world, self.config.geometry)
        fused = self.temporal(warped) if self.temporal_enabled else warped[:, -1]
        language = self.language(batch.instruction).expand(batch_size, -1) if self.language_enabled else torch.zeros(batch_size, flat_features.shape[1], device=images.device, dtype=images.dtype)
        speed = torch.zeros(batch_size, 1, device=images.device, dtype=images.dtype) if batch.ego_speed is None else batch.ego_speed.to(device=images.device, dtype=images.dtype).reshape(batch_size, 1)
        conditioned = self.film(fused, torch.cat((language, self.ego_state(speed)), dim=1))
        output = ModelOutput(self.occupancy_head(conditioned), depth_logits, self.waypoint_head(conditioned))
        if not all(torch.isfinite(value).all() for value in (output.occupancy_logits, output.depth_logits, output.waypoints)):
            raise ValueError("model output tensors must be finite")
        return output
