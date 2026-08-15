import pytest
import torch

from drive_vla_world.control.pure_pursuit import waypoints_to_control


def test_left_waypoints_produce_negative_bounded_steering():
    command = waypoints_to_control(torch.tensor([[-1.0, 4.0], [-2.0, 8.0]]), speed=0.0)
    assert command.steering < 0
    assert -1.0 <= command.steering <= 1.0
    assert 0.0 <= command.throttle <= 1.0 and 0.0 <= command.brake <= 1.0


def test_controller_rejects_nonfinite_or_wrong_shape_waypoints():
    with pytest.raises(ValueError, match="shape"):
        waypoints_to_control(torch.zeros(2, 3), 1.0)
    with pytest.raises(ValueError, match="finite"):
        waypoints_to_control(torch.tensor([[float("nan"), 1.0]]), 1.0)
