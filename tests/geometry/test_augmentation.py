import pytest
import torch

from drive_vla_world.geometry.augmentation import update_intrinsics
from drive_vla_world.geometry.projection import project_points


def test_resize_scales_focal_length_and_principal_point() -> None:
    intrinsics = torch.tensor([[100.0, 0.0, 50.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]])

    changed = update_intrinsics(intrinsics, (0.5, 0.5), (0.0, 0.0), False)

    assert torch.equal(changed, torch.tensor([[50.0, 0.0, 25.0], [0.0, 60.0, 20.0], [0.0, 0.0, 1.0]]))


def test_crop_then_horizontal_flip_applies_full_image_homography() -> None:
    intrinsics = torch.tensor([[100.0, 3.0, 50.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]])

    changed = update_intrinsics(intrinsics, (1.0, 1.0), (10.0, 5.0), 100)

    assert torch.equal(changed, torch.tensor([[-100.0, -3.0, 59.0], [0.0, 120.0, 35.0], [0.0, 0.0, 1.0]]))


def test_flipped_intrinsics_reproject_like_flipped_image_coordinates() -> None:
    intrinsics = torch.tensor([[100.0, 3.0, 50.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]])
    points = torch.tensor([[1.0, 2.0, 2.0]])

    original_uv, original_valid = project_points(points, intrinsics, torch.eye(4))
    flipped_uv, flipped_valid = project_points(
        points, update_intrinsics(intrinsics, (1.0, 1.0), (0.0, 0.0), 100), torch.eye(4)
    )

    assert torch.allclose(flipped_uv, torch.tensor([[99.0 - original_uv[0, 0], original_uv[0, 1]]]))
    assert torch.equal(flipped_valid, original_valid)


def test_flip_without_its_output_width_is_rejected() -> None:
    with pytest.raises(ValueError, match="width"):
        update_intrinsics(torch.eye(3), (1.0, 1.0), (0.0, 0.0), True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_augmentation_cuda_matches_cpu() -> None:
    intrinsics = torch.tensor([[100.0, 0.0, 50.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]])

    assert torch.allclose(
        update_intrinsics(intrinsics, (0.5, 0.5), (0.0, 0.0), False),
        update_intrinsics(intrinsics.cuda(), (0.5, 0.5), (0.0, 0.0), False).cpu(),
    )
