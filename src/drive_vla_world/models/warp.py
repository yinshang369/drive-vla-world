"""Temporal BEV warping using explicit ego-frame transforms."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from drive_vla_world.config import GeometryConfig
from drive_vla_world.geometry.transforms import invert_se3


def warp_bev(bev: Tensor, previous_to_current: Tensor, geometry: GeometryConfig) -> Tensor:
    """Warp a previous-frame BEV into the current ego frame.

    ``previous_to_current`` maps physical points from the source (previous)
    ego frame to the output (current) ego frame.  For each current output cell,
    its inverse maps back to the source coordinate sampled by ``grid_sample``.
    This convention means a positive x translation moves an occupied cell to
    increasing BEV column.  ``align_corners=False`` is fixed explicitly.
    """
    if bev.ndim != 4:
        raise ValueError("bev must have shape [B,C,H,W]")
    batch, _, height, width = bev.shape
    expected_height, expected_width = geometry.bev_shape
    if (height, width) != (expected_height, expected_width):
        raise ValueError("bev spatial shape must match geometry")
    if previous_to_current.shape == (4, 4):
        previous_to_current = previous_to_current.unsqueeze(0)
    if previous_to_current.shape not in ((1, 4, 4), (batch, 4, 4)):
        raise ValueError("previous_to_current must have shape [B,4,4] or [4,4]")
    if previous_to_current.device != bev.device:
        raise ValueError("bev and previous_to_current must share a device")
    transform = previous_to_current.expand(batch, -1, -1).to(dtype=bev.dtype)
    identity = torch.eye(4, device=bev.device, dtype=bev.dtype).expand_as(transform)
    inverse = invert_se3(transform)

    rows, columns = torch.meshgrid(
        torch.arange(height, device=bev.device, dtype=bev.dtype),
        torch.arange(width, device=bev.device, dtype=bev.dtype),
        indexing="ij",
    )
    x_min, _, x_resolution = geometry.x_bound
    y_min, _, y_resolution = geometry.y_bound
    # This follows the splat convention: raster index zero begins at the
    # configured lower bound, and the origin is wherever those bounds place it.
    x = x_min + columns * x_resolution
    y = y_min + rows * y_resolution
    current = torch.stack((x, y, torch.zeros_like(x), torch.ones_like(x)), dim=-1)
    previous = torch.einsum("bij,hwj->bhwi", inverse, current)[..., :2]
    source_columns = (previous[..., 0] - x_min) / x_resolution
    source_rows = (previous[..., 1] - y_min) / y_resolution
    grid_x = (2 * source_columns + 1) / width - 1
    grid_y = (2 * source_rows + 1) / height - 1
    grid = torch.stack((grid_x, grid_y), dim=-1)
    # ``grid_sample`` is exact for the canonical identity grid.  Matrix
    # arithmetic can introduce tiny coordinates at identity, so use the exact
    # raster grid for the forward value while retaining the raw grid's gradient
    # with respect to an identity transform.
    canonical_grid = torch.stack(
        ((2 * columns + 1) / width - 1, (2 * rows + 1) / height - 1), dim=-1
    ).expand(batch, -1, -1, -1)
    is_identity = (transform == identity).flatten(1).all(dim=1).view(batch, 1, 1, 1)
    grid = torch.where(is_identity, canonical_grid + (grid - grid.detach()), grid)
    return F.grid_sample(bev, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
