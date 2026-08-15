import pytest
import torch

from drive_vla_world.data.targets import future_waypoints


def _pose(x: float, timestamp: float) -> dict:
    transform = torch.eye(4)
    transform[0, 3] = x
    return {"timestamp": timestamp, "ego_to_world": transform}


def test_future_waypoints_interpolates_six_uniform_targets_in_current_ego_frame() -> None:
    """Using raw future translations would fail when the current frame is offset."""
    waypoints = future_waypoints([_pose(10.0, 0.0), _pose(16.0, 6.0)], current=0)
    assert torch.allclose(waypoints[:, 0], torch.tensor([1., 2., 3., 4., 5., 6.]))
    assert torch.equal(waypoints[:, 1], torch.zeros(6))


def test_future_waypoints_rejects_nonmonotonic_timestamps() -> None:
    with pytest.raises(ValueError, match="monotonic"):
        future_waypoints([_pose(0.0, 0.0), _pose(1.0, 1.0), _pose(2.0, 0.5)], current=0)
