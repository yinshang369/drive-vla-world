"""A small deterministic pure-pursuit visualization adapter, not a policy metric."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class ControlCommand:
    steering: float
    throttle: float
    brake: float


def waypoints_to_control(waypoints: Tensor, speed: float | Tensor) -> ControlCommand:
    """Convert ego-frame ``[lateral, forward]`` waypoints into bounded controls."""
    if not isinstance(waypoints, Tensor) or waypoints.ndim != 2 or waypoints.shape[1] != 2 or waypoints.shape[0] == 0:
        raise ValueError("waypoints must have shape [N,2]")
    if not torch.isfinite(waypoints).all():
        raise ValueError("waypoints must be finite")
    current_speed = float(speed.detach().cpu().item() if isinstance(speed, Tensor) else speed)
    if not math.isfinite(current_speed):
        raise ValueError("speed must be finite")
    target = waypoints[0]
    lateral, forward = float(target[0]), float(target[1])
    curvature = 2.0 * lateral / max(lateral * lateral + forward * forward, 1e-6)
    steering = max(-1.0, min(1.0, curvature * 2.7))
    target_speed = max(0.0, min(15.0, float(torch.linalg.vector_norm(waypoints[-1]).item())))
    error = target_speed - current_speed
    return ControlCommand(steering, max(0.0, min(1.0, error / 5.0)), max(0.0, min(1.0, -error / 5.0)))
