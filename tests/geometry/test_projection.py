import pytest
import torch

from drive_vla_world.geometry.projection import project_points


def test_project_points_returns_uv_and_positive_depth_mask() -> None:
    points = torch.tensor([[1.0, 2.0, 2.0], [1.0, 0.0, -1.0]])
    intrinsics = torch.tensor([[100.0, 0.0, 50.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]])

    uv, valid = project_points(points, intrinsics, torch.eye(4))

    assert torch.allclose(uv[0], torch.tensor([100.0, 160.0]))
    assert torch.equal(valid, torch.tensor([True, False]))


def test_project_points_applies_camera_transform() -> None:
    points = torch.tensor([[2.0, 0.0, 2.0]])
    camera_from_world = torch.eye(4)
    camera_from_world[0, 3] = -1.0

    uv, valid = project_points(points, torch.eye(3), camera_from_world)

    assert torch.allclose(uv, torch.tensor([[0.5, 0.0]]))
    assert torch.equal(valid, torch.tensor([True]))


def test_project_points_rejects_nonpositive_intrinsic_depth() -> None:
    intrinsics = torch.eye(3)
    intrinsics[2, 2] = 0.0

    with pytest.raises(ValueError, match="depth"):
        project_points(torch.tensor([[1.0, 1.0, 1.0]]), intrinsics, torch.eye(4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_projection_cuda_matches_cpu() -> None:
    points = torch.tensor([[1.0, 2.0, 2.0]])
    intrinsics = torch.tensor([[100.0, 0.0, 50.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]])

    cpu_uv, cpu_valid = project_points(points, intrinsics, torch.eye(4))
    cuda_uv, cuda_valid = project_points(points.cuda(), intrinsics.cuda(), torch.eye(4, device="cuda"))

    assert torch.allclose(cpu_uv, cuda_uv.cpu())
    assert torch.equal(cpu_valid, cuda_valid.cpu())
