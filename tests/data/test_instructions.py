import math

import pytest
import torch

from drive_vla_world.data.instructions import derive_instruction


def _waypoints(yaw: float) -> torch.Tensor:
    distance = torch.arange(1, 7, dtype=torch.float64)
    return torch.stack((distance * math.cos(yaw), distance * math.sin(yaw)), dim=-1)


@pytest.mark.parametrize("yaw, expected", [(0.0, "go straight"), (0.2, "turn left"), (-0.2, "turn right")])
def test_instruction_uses_signed_heading_thresholds(yaw: float, expected: str) -> None:
    """Changing either signed heading branch must change the controlled token."""
    assert derive_instruction(_waypoints(yaw), torch.full((6,), 5.0)).text == expected


def test_instruction_prioritizes_slow_down_when_heading_is_straight() -> None:
    assert derive_instruction(_waypoints(0.1), torch.tensor([5., 5., 5., 5., 5., 3.])).text == "slow down"


@pytest.mark.parametrize("yaw", [0.1999, -0.1999])
def test_instruction_just_inside_heading_threshold_stays_straight(yaw: float) -> None:
    assert derive_instruction(_waypoints(yaw), torch.full((6,), 5.0)).text == "go straight"
