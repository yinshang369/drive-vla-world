"""Small, controlled instruction vocabulary derived from future motion."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class Instruction:
    text: str


def derive_instruction(waypoints: Tensor, speeds: Tensor) -> Instruction:
    """Derive one of the fixed driving tokens from ego-frame supervision."""
    if not isinstance(waypoints, Tensor) or waypoints.ndim != 2 or waypoints.shape != (6, 2):
        raise ValueError("waypoints must have shape [6, 2]")
    if not isinstance(speeds, Tensor) or speeds.ndim != 1 or speeds.numel() == 0:
        raise ValueError("speeds must be a non-empty one-dimensional tensor")
    if not torch.isfinite(waypoints).all() or not torch.isfinite(speeds).all():
        raise ValueError("waypoints and speeds must be finite")
    terminal = waypoints[-1]
    yaw = math.atan2(float(terminal[1]), float(terminal[0]))
    speed_drop = float(speeds[0] - speeds[-1])
    threshold = 0.2
    at_turn_threshold = math.isclose(abs(yaw), threshold, rel_tol=0.0, abs_tol=1e-12)
    if abs(yaw) < threshold and not at_turn_threshold and speed_drop >= 2.0:
        return Instruction("slow down")
    if yaw >= threshold or (yaw > 0 and at_turn_threshold):
        return Instruction("turn left")
    if yaw <= -threshold or (yaw < 0 and at_turn_threshold):
        return Instruction("turn right")
    return Instruction("go straight")
