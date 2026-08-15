"""Calibration updates coupled to image-space augmentation."""

from typing import Union

import torch
from torch import Tensor


Flip = Union[bool, int]


def update_intrinsics(
    K: Tensor,
    resize: tuple[float, float],
    crop: tuple[float, float],
    flip: Flip,
) -> Tensor:
    """Apply resize, crop, then optional horizontal flip to camera intrinsics.

    A horizontal flip is represented by its positive output image width. Passing
    ``True`` is rejected because it carries no width with which to update ``cx``.
    """
    if not isinstance(K, Tensor) or K.ndim < 2 or K.shape[-2:] != (3, 3):
        raise ValueError("K must have shape [..., 3, 3]")
    if not torch.isfinite(K).all():
        raise ValueError("K must be finite")
    if len(resize) != 2 or len(crop) != 2:
        raise ValueError("resize and crop must each have two values")
    scale_x, scale_y = resize
    crop_x, crop_y = crop
    if not all(torch.isfinite(torch.as_tensor(value)).item() for value in (scale_x, scale_y, crop_x, crop_y)):
        raise ValueError("augmentation parameters must be finite")
    if scale_x <= 0 or scale_y <= 0:
        raise ValueError("resize scales must be positive")
    if isinstance(flip, bool):
        if flip:
            raise ValueError("flip requires a positive output width")
        flip_width = None
    elif isinstance(flip, int) and flip > 0:
        flip_width = flip
    else:
        raise ValueError("flip must be False or a positive output width")

    result = K.clone()
    result[..., 0, 0] = K[..., 0, 0] * scale_x
    result[..., 1, 1] = K[..., 1, 1] * scale_y
    result[..., 0, 2] = K[..., 0, 2] * scale_x - crop_x
    result[..., 1, 2] = K[..., 1, 2] * scale_y - crop_y
    if flip_width is not None:
        result[..., 0, :] = -result[..., 0, :] + (flip_width - 1) * result[..., 2, :]
    return result
