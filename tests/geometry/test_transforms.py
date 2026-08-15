import math

import pytest
import torch

from drive_vla_world.geometry.transforms import compose_se3, invert_se3


def make_test_transform(tx: float = 2.0, yaw_deg: float = 30.0) -> torch.Tensor:
    yaw = math.radians(yaw_deg)
    transform = torch.eye(4)
    transform[:2, :2] = torch.tensor(
        [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    )
    transform[0, 3] = tx
    return transform


def test_inverse_round_trip_for_two_meter_thirty_degree_transform() -> None:
    transform = make_test_transform()

    actual = compose_se3(transform, invert_se3(transform))

    assert torch.allclose(actual, torch.eye(4), atol=1e-5)


def test_compose_accepts_batched_transforms() -> None:
    transform = make_test_transform().expand(2, 4, 4).clone()

    actual = compose_se3(transform, invert_se3(transform))

    assert torch.allclose(actual, torch.eye(4).expand(2, 4, 4), atol=1e-5)


@pytest.mark.parametrize("invalid", [torch.eye(4).fill_(float("nan")), torch.eye(4).fill_(0.0)])
def test_inverse_rejects_nonfinite_or_singular_transform(invalid: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        invert_se3(invalid)


def test_inverse_rejects_nonhomogeneous_bottom_row() -> None:
    transform = torch.eye(4)
    transform[3, 0] = 1.0

    with pytest.raises(ValueError, match="bottom row"):
        invert_se3(transform)


@pytest.mark.parametrize(
    "invalid",
    [
        torch.diag(torch.tensor([2.0, 1.0, 1.0, 1.0])),
        torch.tensor([[1.0, 0.25, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
        torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0])),
    ],
)
def test_inverse_rejects_scale_and_reflection_that_are_not_proper_rotations(
    invalid: torch.Tensor,
) -> None:
    with pytest.raises(ValueError, match="proper rotation"):
        invert_se3(invalid)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_inverse_cuda_matches_cpu() -> None:
    transform = make_test_transform()

    assert torch.allclose(invert_se3(transform), invert_se3(transform.cuda()).cpu())
