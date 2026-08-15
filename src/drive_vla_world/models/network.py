"""Compact end-to-end temporal world model and VLA prediction network."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from drive_vla_world.config import ModelConfig
from drive_vla_world.domain import ModelBatch, ModelOutput

from .backbone import ResNet18Backbone
from .heads import FiLM, OccupancyHead, WaypointHead
from .language import InstructionEncoder
from .lift_splat import LiftSplatEncoder
from .temporal import ConvGRU
from .warp import warp_bev


class DriveVLAWorld(nn.Module):
    """Predict occupancy, categorical depth, and ego-frame waypoints from cameras."""

    def __init__(self, config: ModelConfig = ModelConfig(), pretrained_backbone: bool = False, feature_channels: int = 32) -> None:
        super().__init__()
        self.config = config
        self.backbone = ResNet18Backbone(feature_channels, pretrained_backbone)
        self.depth_head = nn.Conv2d(feature_channels, config.geometry.depth_bins, 1)
        self.lift_splat = LiftSplatEncoder(config.geometry)
        self.temporal = ConvGRU(feature_channels, feature_channels)
        self.language = InstructionEncoder(feature_channels)
        self.ego_state = nn.Sequential(nn.Linear(1, feature_channels), nn.ReLU(inplace=True), nn.Linear(feature_channels, feature_channels))
        self.film = FiLM(feature_channels, 2 * feature_channels)
        self.occupancy_head = OccupancyHead(feature_channels, config.occupancy_horizons, config.occupancy_classes)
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
        identity = torch.eye(4, device=images.device, dtype=images.dtype).expand(batch_size, -1, -1)
        for step in range(steps):
            bev = self.lift_splat(features[:, step], depth_logits[:, step], cameras.intrinsics[:, step], cameras.camera_to_ego[:, step])
            bev_frames.append(warp_bev(bev, identity, self.config.geometry))
        fused = self.temporal(torch.stack(bev_frames, dim=1))
        language = self.language(batch.instruction).expand(batch_size, -1)
        speed = torch.zeros(batch_size, 1, device=images.device, dtype=images.dtype) if batch.ego_speed is None else batch.ego_speed.to(device=images.device, dtype=images.dtype).reshape(batch_size, 1)
        conditioned = self.film(fused, torch.cat((language, self.ego_state(speed)), dim=1))
        output = ModelOutput(self.occupancy_head(conditioned), depth_logits, self.waypoint_head(conditioned))
        if not all(torch.isfinite(value).all() for value in (output.occupancy_logits, output.depth_logits, output.waypoints)):
            raise ValueError("model output tensors must be finite")
        return output
