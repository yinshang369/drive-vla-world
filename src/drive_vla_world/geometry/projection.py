"""Camera projection with explicit depth validity."""

import torch
from torch import Tensor

from .transforms import _validate_se3


def _validate_intrinsics(intrinsics: Tensor) -> None:
    if not isinstance(intrinsics, Tensor) or intrinsics.ndim < 2 or intrinsics.shape[-2:] != (3, 3):
        raise ValueError("K must have shape [..., 3, 3]")
    if not torch.isfinite(intrinsics).all():
        raise ValueError("K must be finite")
    if torch.any(intrinsics[..., 2, 2] <= 0):
        raise ValueError("K depth scale must be positive")


def project_points(points: Tensor, K: Tensor, T: Tensor) -> tuple[Tensor, Tensor]:
    """Project points using camera-from-source ``T`` and return ``(uv, valid)``.

    ``points`` has shape ``[..., N, 3]``. The leading axes of all inputs follow
    PyTorch broadcasting rules. Points at zero or negative camera depth are
    retained in ``uv`` but marked invalid rather than divided by zero.
    """
    if not isinstance(points, Tensor) or points.ndim < 2 or points.shape[-1] != 3:
        raise ValueError("points must have shape [..., N, 3]")
    if not torch.isfinite(points).all():
        raise ValueError("points must be finite")
    _validate_intrinsics(K)
    _validate_se3(T, "T")
    if points.device != K.device or points.device != T.device:
        raise ValueError("points, K, and T must share a device")

    rotation = T[..., :3, :3]
    translation = T[..., :3, 3]
    camera_points = points @ rotation.transpose(-1, -2) + translation.unsqueeze(-2)
    pixels_h = camera_points @ K.transpose(-1, -2)
    depth = camera_points[..., 2]
    valid = depth > 0
    safe_depth = torch.where(valid, pixels_h[..., 2], torch.ones_like(pixels_h[..., 2]))
    uv = pixels_h[..., :2] / safe_depth.unsqueeze(-1)
    return uv, valid
