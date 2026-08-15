"""Differentiable categorical-depth lifting and deterministic BEV splatting."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import Tensor, nn

from drive_vla_world.config import GeometryConfig


class LiftSplatEncoder(nn.Module):
    """Lift per-camera features along depth rays and accumulate them in ego BEV.

    Inputs use ``[B, N, ...]`` where ``N`` is the number of cameras.  Depth
    logits are categorical over the configured depth bins, whose centres are
    one through ``depth_bins`` metres.  The discrete raster assignment is not
    differentiable with respect to geometry, while feature and depth-logit
    gradients propagate through ``scatter_add_`` as expected.
    """

    def __init__(self, geometry: GeometryConfig = GeometryConfig()) -> None:
        super().__init__()
        self.geometry = geometry
        self._frustum_cache: Dict[Tuple[int, int, torch.device, torch.dtype], Tensor] = {}

    def depth_probabilities(self, depth_logits: Tensor) -> Tensor:
        """Return categorical depth probabilities normalized per pixel."""
        return torch.softmax(depth_logits, dim=2)

    def depth_centres(self, *, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Return the shared physical categorical-depth representatives."""
        return torch.tensor(self.geometry.depth_centres, device=device, dtype=dtype)

    @staticmethod
    def scale_intrinsics(
        intrinsics: Tensor,
        *,
        input_size: tuple[int, int],
        feature_size: tuple[int, int],
    ) -> Tensor:
        """Map full-resolution camera intrinsics into feature coordinates."""
        input_height, input_width = input_size
        feature_height, feature_width = feature_size
        if min(input_height, input_width, feature_height, feature_width) <= 0:
            raise ValueError("input and feature sizes must be positive")
        scaled = intrinsics.clone()
        scaled[..., 0, :] *= feature_width / input_width
        scaled[..., 1, :] *= feature_height / input_height
        return scaled

    def _frustum(self, height: int, width: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        key = (height, width, device, dtype)
        cached = self._frustum_cache.get(key)
        if cached is None:
            rows, columns = torch.meshgrid(
                torch.arange(height, device=device, dtype=dtype),
                torch.arange(width, device=device, dtype=dtype),
                indexing="ij",
            )
            cached = torch.stack((columns, rows, torch.ones_like(columns)), dim=-1)
            self._frustum_cache[key] = cached
        return cached

    def forward(
        self,
        features: Tensor,
        depth_logits: Tensor,
        intrinsics: Tensor,
        camera_to_ego: Tensor,
        input_size: tuple[int, int] | None = None,
    ) -> Tensor:
        """Lift ``features[B,N,C,H,W]`` and return ``[B,C,H_bev,W_bev]``."""
        if features.ndim != 5:
            raise ValueError("features must have shape [B,N,C,H,W]")
        if depth_logits.ndim != 5:
            raise ValueError("depth_logits must have shape [B,N,D,H,W]")
        batch, cameras, channels, height, width = features.shape
        if depth_logits.shape != (batch, cameras, self.geometry.depth_bins, height, width):
            raise ValueError("depth_logits must match features and configured depth bins")
        if intrinsics.shape != (batch, cameras, 3, 3):
            raise ValueError("intrinsics must have shape [B,N,3,3]")
        if camera_to_ego.shape != (batch, cameras, 4, 4):
            raise ValueError("camera_to_ego must have shape [B,N,4,4]")
        if not (features.device == depth_logits.device == intrinsics.device == camera_to_ego.device):
            raise ValueError("all inputs must share a device")

        rays = self._frustum(height, width, features.device, features.dtype)
        full_resolution = input_size or (height, width)
        feature_intrinsics = self.scale_intrinsics(
            intrinsics, input_size=full_resolution, feature_size=(height, width)
        )
        inverse_intrinsics = torch.linalg.inv(feature_intrinsics).to(dtype=features.dtype)
        camera_rays = torch.einsum("bnij,hwj->bnhwi", inverse_intrinsics, rays)
        depths = self.depth_centres(device=features.device, dtype=features.dtype)
        camera_points = camera_rays.unsqueeze(2) * depths.view(1, 1, -1, 1, 1, 1)
        rotation = camera_to_ego[..., :3, :3].to(dtype=features.dtype)
        translation = camera_to_ego[..., :3, 3].to(dtype=features.dtype)
        ego_points = torch.einsum("bnij,bndhwj->bndhwi", rotation, camera_points)
        ego_points = ego_points + translation[:, :, None, None, None, :]

        probabilities = self.depth_probabilities(depth_logits)
        lifted_features = (
            features.permute(0, 1, 3, 4, 2).unsqueeze(2)
            * probabilities.permute(0, 1, 2, 3, 4).unsqueeze(-1)
        )
        return self.splat(ego_points.reshape(batch, -1, 3), lifted_features.reshape(batch, -1, channels))

    def splat(self, points: Tensor, features: Tensor) -> Tensor:
        """Accumulate ``points[B,P,3]`` and ``features[B,P,C]`` into BEV."""
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError("points must have shape [B,P,3]")
        if features.ndim != 3 or features.shape[:2] != points.shape[:2]:
            raise ValueError("features must have shape [B,P,C] matching points")
        if points.device != features.device:
            raise ValueError("points and features must share a device")
        batch, count, channels = features.shape
        bev_height, bev_width = self.geometry.bev_shape
        x_min, x_max, x_resolution = self.geometry.x_bound
        y_min, y_max, y_resolution = self.geometry.y_bound
        valid = (
            torch.isfinite(points).all(dim=-1)
            & (points[..., 0] >= x_min)
            & (points[..., 0] < x_max)
            & (points[..., 1] >= y_min)
            & (points[..., 1] < y_max)
        )
        # Mask coordinates *before* rasterization, so an invalid coordinate
        # never becomes an integer index.  Its zeroed feature contributes no
        # mass even though scatter needs a placeholder index.
        safe_x = torch.where(valid, points[..., 0], torch.zeros_like(points[..., 0]))
        safe_y = torch.where(valid, points[..., 1], torch.zeros_like(points[..., 1]))
        safe_columns = torch.floor((safe_x - x_min) / x_resolution).long()
        safe_rows = torch.floor((safe_y - y_min) / y_resolution).long()
        flat_indices = safe_rows * bev_width + safe_columns
        source = features * valid.unsqueeze(-1).to(dtype=features.dtype)
        output = features.new_zeros((batch, channels, bev_height * bev_width))
        output.scatter_add_(2, flat_indices.unsqueeze(1).expand(-1, channels, -1), source.transpose(1, 2))
        return output.reshape(batch, channels, bev_height, bev_width)
