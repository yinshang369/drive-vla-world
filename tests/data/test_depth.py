import pytest
import torch

from drive_vla_world.config import GeometryConfig
from drive_vla_world.data.depth import project_lidar_depth


def test_nearest_lidar_point_wins_same_pixel() -> None:
    """Replacing z-buffer min with last-write must not select the farther point."""
    target = project_lidar_depth(
        torch.tensor([[4.0, 4.0, 4.0], [8.0, 8.0, 8.0]]),
        torch.eye(3), torch.eye(4), (3, 3), GeometryConfig(depth_bins=16),
    )
    assert target.valid[1, 1].item()
    assert target.metric_depth[target.valid].tolist() == [4.0]
    assert target.bins[target.valid].tolist() == [0]


def test_projection_masks_behind_and_out_of_image_points() -> None:
    """Dropping image-bound checks would introduce labels for invalid projections."""
    target = project_lidar_depth(
        torch.tensor([[0.0, 0.0, -1.0], [20.0, 0.0, 1.0]]),
        torch.eye(3), torch.eye(4), (3, 3), GeometryConfig(depth_bins=16),
    )
    assert not target.valid.any()


def test_depth_rejects_nonfinite_points() -> None:
    with pytest.raises(ValueError, match="finite"):
        project_lidar_depth(torch.tensor([[float("nan"), 0.0, 1.0]]), torch.eye(3), torch.eye(4), (3, 3), GeometryConfig(depth_bins=16))


def test_depth_bins_share_geometry_boundaries_and_centres() -> None:
    """Changing lidar bin edges independently from lift depths mislabels metres."""
    geometry = GeometryConfig(depth_bins=4, depth_bound=(2.0, 10.0))
    points = torch.tensor([[0.0, 0.0, depth] for depth in (2.0, 3.0, 3.999, 4.0, 9.999, 10.0)])
    target = project_lidar_depth(points, torch.eye(3), torch.eye(4), (1, 1), geometry)
    assert geometry.depth_edges == (2.0, 4.0, 6.0, 8.0, 10.0)
    assert geometry.depth_centres == (3.0, 5.0, 7.0, 9.0)
    # The z-buffer keeps 2m for the shared pixel and exact lower bound belongs to bin zero.
    assert target.metric_depth[target.valid].tolist() == [2.0]
    assert target.bins[target.valid].tolist() == [0]


@pytest.mark.parametrize("depth, expected", [(2.0, 0), (3.999, 0), (4.0, 1), (9.999, 3), (10.0, 3)])
def test_depth_boundary_assignment_matches_physical_contract(depth: float, expected: int) -> None:
    geometry = GeometryConfig(depth_bins=4, depth_bound=(2.0, 10.0))
    target = project_lidar_depth(torch.tensor([[0.0, 0.0, depth]]), torch.eye(3), torch.eye(4), (1, 1), geometry)
    assert target.bins[target.valid].tolist() == [expected]
