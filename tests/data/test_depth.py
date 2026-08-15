import pytest
import torch

from drive_vla_world.data.depth import project_lidar_depth


def test_nearest_lidar_point_wins_same_pixel() -> None:
    """Replacing z-buffer min with last-write must not select the farther point."""
    target = project_lidar_depth(
        torch.tensor([[4.0, 4.0, 4.0], [8.0, 8.0, 8.0]]),
        torch.eye(3), torch.eye(4), (3, 3), 16,
    )
    assert target.valid[1, 1].item()
    assert target.metric_depth[target.valid].tolist() == [4.0]
    assert target.bins[target.valid].tolist() == [0]


def test_projection_masks_behind_and_out_of_image_points() -> None:
    """Dropping image-bound checks would introduce labels for invalid projections."""
    target = project_lidar_depth(
        torch.tensor([[0.0, 0.0, -1.0], [20.0, 0.0, 1.0]]),
        torch.eye(3), torch.eye(4), (3, 3), 16,
    )
    assert not target.valid.any()


def test_depth_rejects_nonfinite_points() -> None:
    with pytest.raises(ValueError, match="finite"):
        project_lidar_depth(torch.tensor([[float("nan"), 0.0, 1.0]]), torch.eye(3), torch.eye(4), (3, 3), 16)
