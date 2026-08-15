"""Sparse lidar supervision projected into calibrated camera images."""

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor

from drive_vla_world.geometry.projection import _validate_intrinsics, project_points
from drive_vla_world.geometry.transforms import _validate_se3


@dataclass(frozen=True)
class DepthTarget:
    """Categorical and metric sparse depth labels for one image."""

    bins: Tensor
    metric_depth: Tensor
    valid: Tensor

    @property
    def categorical(self) -> Tensor:
        return self.bins


def project_lidar_depth(
    points: Tensor,
    intrinsics: Tensor,
    lidar_to_camera: Tensor,
    image_size: Sequence[int],
    depth_bins: int,
    depth_range: tuple[float, float] = (0.0, 80.0),
) -> DepthTarget:
    """Project lidar points using a nearest-point z-buffer.

    ``image_size`` is ``(height, width)``.  Bin zero covers the first equal
    width interval in ``depth_range``; the upper endpoint is clipped into the
    final bin.  Invalid pixels retain metric depth zero and bin zero.
    """
    if not isinstance(points, Tensor) or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [N, 3]")
    if not torch.isfinite(points).all():
        raise ValueError("points must be finite")
    _validate_intrinsics(intrinsics)
    _validate_se3(lidar_to_camera, "lidar_to_camera")
    if intrinsics.shape != (3, 3) or lidar_to_camera.shape != (4, 4):
        raise ValueError("intrinsics and lidar_to_camera must be unbatched matrices")
    if points.device != intrinsics.device or points.device != lidar_to_camera.device:
        raise ValueError("points, intrinsics, and lidar_to_camera must share a device")
    if len(image_size) != 2 or any(not isinstance(value, int) or value <= 0 for value in image_size):
        raise ValueError("image_size must contain positive height and width")
    if not isinstance(depth_bins, int) or depth_bins <= 0:
        raise ValueError("depth_bins must be positive")
    if len(depth_range) != 2 or not all(torch.isfinite(torch.tensor(depth_range))) or depth_range[1] <= depth_range[0]:
        raise ValueError("depth_range must be finite and increasing")
    height, width = image_size
    bins = torch.zeros((height, width), dtype=torch.long, device=points.device)
    metric = torch.zeros((height, width), dtype=points.dtype, device=points.device)
    valid_mask = torch.zeros((height, width), dtype=torch.bool, device=points.device)
    if points.shape[0] == 0:
        return DepthTarget(bins, metric, valid_mask)
    uv, in_front = project_points(points, intrinsics, lidar_to_camera)
    camera_points = points @ lidar_to_camera[:3, :3].transpose(0, 1) + lidar_to_camera[:3, 3]
    depths = camera_points[:, 2]
    columns, rows = torch.floor(uv[:, 0]).long(), torch.floor(uv[:, 1]).long()
    keep = in_front & (depths >= depth_range[0]) & (depths <= depth_range[1])
    keep &= (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
    flat_pixels = rows[keep] * width + columns[keep]
    selected_depths = depths[keep]
    z_buffer = torch.full((height * width,), float("inf"), dtype=points.dtype, device=points.device)
    z_buffer.scatter_reduce_(0, flat_pixels, selected_depths, reduce="amin", include_self=True)
    valid_mask = torch.isfinite(z_buffer).reshape(height, width)
    metric = torch.where(valid_mask, z_buffer.reshape(height, width), torch.zeros_like(metric))
    interval = (depth_range[1] - depth_range[0]) / depth_bins
    assigned = torch.floor((metric[valid_mask] - depth_range[0]) / interval).long().clamp_(0, depth_bins - 1)
    bins[valid_mask] = assigned
    return DepthTarget(bins, metric, valid_mask)
