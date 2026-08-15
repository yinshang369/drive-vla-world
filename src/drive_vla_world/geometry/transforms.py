"""Batched SE(3) transform operations."""

import torch
from torch import Tensor


def _validate_se3(transform: Tensor, name: str) -> None:
    if not isinstance(transform, Tensor) or transform.ndim < 2 or transform.shape[-2:] != (4, 4):
        raise ValueError(f"{name} must have shape [..., 4, 4]")
    if not torch.isfinite(transform).all():
        raise ValueError(f"{name} must be finite")
    expected_bottom = torch.zeros_like(transform[..., 3, :])
    expected_bottom[..., 3] = 1
    if not torch.allclose(transform[..., 3, :], expected_bottom, atol=1e-6, rtol=0):
        raise ValueError(f"{name} bottom row must be [0, 0, 0, 1]")
    determinant = torch.linalg.det(transform[..., :3, :3])
    if not torch.isfinite(determinant).all() or torch.any(determinant.abs() < 1e-8):
        raise ValueError(f"{name} rotation must be nonsingular")


def invert_se3(transform: Tensor) -> Tensor:
    """Invert one or more homogeneous transforms without leaving tensor code."""
    _validate_se3(transform, "transform")
    rotation = transform[..., :3, :3]
    translation = transform[..., :3, 3:4]
    inverse_rotation = torch.linalg.inv(rotation)
    inverse_translation = -inverse_rotation @ translation
    upper = torch.cat((inverse_rotation, inverse_translation), dim=-1)
    bottom = torch.zeros_like(transform[..., 3:4, :])
    bottom[..., 0, 3] = 1
    return torch.cat((upper, bottom), dim=-2)


def compose_se3(a: Tensor, b: Tensor) -> Tensor:
    """Compose transforms as ``a @ b``, supporting broadcastable batch axes."""
    _validate_se3(a, "a")
    _validate_se3(b, "b")
    try:
        return a @ b
    except RuntimeError as error:
        raise ValueError("a and b batch dimensions must be broadcastable") from error
