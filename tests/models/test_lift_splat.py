import torch

from drive_vla_world.config import GeometryConfig
from drive_vla_world.models.lift_splat import LiftSplatEncoder


def _encoder() -> LiftSplatEncoder:
    return LiftSplatEncoder(GeometryConfig())


def test_splat_places_single_feature_in_expected_cell() -> None:
    bev = _encoder().splat(
        points=torch.tensor([[[0.0, 0.0, 1.0]]]),
        features=torch.tensor([[[2.0]]]),
    )
    assert bev.shape == (1, 1, 100, 100)
    assert bev[0, 0, 50, 50].item() == 2.0


def test_splat_masks_points_outside_bev() -> None:
    bev = _encoder().splat(
        points=torch.tensor([[[0.0, 0.0, 1.0], [25.0, 0.0, 1.0]]]),
        features=torch.tensor([[[2.0], [7.0]]]),
    )
    assert bev.sum().item() == 2.0


def test_forward_depth_probabilities_sum_to_one_and_accumulate_cameras() -> None:
    encoder = _encoder()
    features = torch.tensor([[[[[2.0]]], [[[3.0]]]]])
    depth_logits = torch.zeros(1, 2, 16, 1, 1)
    intrinsics = torch.eye(3).repeat(1, 2, 1, 1)
    camera_to_ego = torch.eye(4).repeat(1, 2, 1, 1)
    probabilities = encoder.depth_probabilities(depth_logits)
    bev = encoder(features, depth_logits, intrinsics, camera_to_ego)
    assert torch.allclose(probabilities.sum(dim=2), torch.ones(1, 2, 1, 1))
    assert torch.allclose(bev[0, 0, 50, 50], torch.tensor(5.0))


def test_forward_is_batched_and_has_finite_gradients() -> None:
    encoder = _encoder()
    features = torch.randn(2, 1, 3, 2, 2, requires_grad=True)
    depth_logits = torch.randn(2, 1, 16, 2, 2, requires_grad=True)
    intrinsics = torch.eye(3).repeat(2, 1, 1, 1)
    camera_to_ego = torch.eye(4).repeat(2, 1, 1, 1)
    bev = encoder(features, depth_logits, intrinsics, camera_to_ego)
    bev.square().sum().backward()
    assert bev.shape == (2, 3, 100, 100)
    assert torch.isfinite(features.grad).all()
    assert torch.isfinite(depth_logits.grad).all()


def test_feature_scale_intrinsics_preserve_normalized_input_ray() -> None:
    """Using full-resolution K directly at feature scale changes the normalized ray."""
    encoder = _encoder()
    intrinsics = torch.tensor(
        [[[[12.0, 2.0, 8.0], [0.0, 10.0, 4.0], [0.0, 0.0, 1.0]]]]
    )
    scaled = encoder.scale_intrinsics(
        intrinsics, input_size=(8, 16), feature_size=(2, 4)
    )
    input_pixel = torch.tensor([12.0, 6.0, 1.0])
    feature_pixel = torch.tensor([3.0, 1.5, 1.0])
    input_ray = torch.linalg.inv(intrinsics[0, 0]) @ input_pixel
    feature_ray = torch.linalg.inv(scaled[0, 0]) @ feature_pixel
    assert torch.allclose(feature_ray, input_ray, atol=1e-6)


def test_lift_uses_the_same_metric_depth_centres_as_lidar_targets() -> None:
    """Replacing physical centres with 1..D changes the lifted metre for every class."""
    geometry = GeometryConfig(depth_bins=4, depth_bound=(2.0, 10.0))
    encoder = LiftSplatEncoder(geometry)
    assert encoder.depth_centres(device=torch.device("cpu"), dtype=torch.float32).tolist() == [3.0, 5.0, 7.0, 9.0]
