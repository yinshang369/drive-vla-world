"""Future motion targets expressed in the current ego frame."""

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from drive_vla_world.geometry.transforms import _validate_se3, invert_se3


def _unpack_pose(pose: Any) -> tuple[Tensor, float]:
    if isinstance(pose, dict):
        transform, timestamp = pose.get("ego_to_world"), pose.get("timestamp")
    elif isinstance(pose, tuple) and len(pose) == 2:
        transform, timestamp = pose
    else:
        raise ValueError("each pose must provide ego_to_world and timestamp")
    if not isinstance(transform, Tensor) or transform.shape != (4, 4):
        raise ValueError("ego_to_world poses must have shape [4, 4]")
    if not isinstance(timestamp, (int, float)) or not torch.isfinite(torch.tensor(timestamp)):
        raise ValueError("pose timestamps must be finite")
    return transform, float(timestamp)


def future_waypoints(poses: Sequence[Any], current: int) -> Tensor:
    """Interpolate six equally spaced future translations in the current frame."""
    if not isinstance(current, int) or current < 0 or current >= len(poses):
        raise ValueError("current must index poses")
    unpacked = [_unpack_pose(pose) for pose in poses]
    if len(unpacked) - current < 2:
        raise ValueError("insufficient future poses")
    transforms, timestamps = zip(*unpacked)
    for transform in transforms:
        _validate_se3(transform, "ego_to_world")
    if any(transform.device != transforms[0].device for transform in transforms):
        raise ValueError("ego_to_world poses must share a device")
    if any(transform.dtype != transforms[0].dtype for transform in transforms):
        raise ValueError("ego_to_world poses must share a dtype")
    if any(later <= earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError("pose timestamps must be strictly monotonic")
    reference = transforms[current]
    current_to_world_inverse = invert_se3(reference)
    start, end = timestamps[current], timestamps[-1]
    queries = torch.linspace(start, end, 7, dtype=reference.dtype, device=reference.device)[1:]
    world_positions = torch.stack([transform[:3, 3] for transform in transforms])
    positions = []
    for query in queries:
        upper = next(index for index, timestamp in enumerate(timestamps) if timestamp >= float(query))
        lower = max(0, upper - 1)
        fraction = (query - timestamps[lower]) / (timestamps[upper] - timestamps[lower])
        positions.append(world_positions[lower] + fraction * (world_positions[upper] - world_positions[lower]))
    homogeneous = torch.cat((torch.stack(positions), torch.ones((6, 1), dtype=reference.dtype, device=reference.device)), dim=1)
    return (current_to_world_inverse @ homogeneous.T).T[:, :2]
