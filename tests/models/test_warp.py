import torch

from drive_vla_world.config import GeometryConfig
from drive_vla_world.models.warp import warp_bev


def _transform(*, x: float = 0.0, y: float = 0.0, radians: float = 0.0) -> torch.Tensor:
    transform = torch.eye(4).unsqueeze(0)
    cosine, sine = torch.cos(torch.tensor(radians)), torch.sin(torch.tensor(radians))
    transform[0, 0, 0], transform[0, 0, 1] = cosine, -sine
    transform[0, 1, 0], transform[0, 1, 1] = sine, cosine
    transform[0, :2, 3] = torch.tensor([x, y])
    return transform


def _one_hot(row: int = 50, column: int = 50) -> torch.Tensor:
    bev = torch.zeros(1, 1, 100, 100)
    bev[0, 0, row, column] = 1.0
    return bev


def test_warp_identity_preserves_bev() -> None:
    bev = _one_hot(47, 53)
    assert torch.allclose(warp_bev(bev, _transform(), GeometryConfig()), bev, atol=1e-6)


def test_warp_identity_preserves_transform_gradients() -> None:
    bev = _one_hot(50, 51)
    transform = torch.eye(4).unsqueeze(0).requires_grad_()
    warped = warp_bev(bev, transform, GeometryConfig())
    warped[0, 0, 50, 50].backward()
    assert transform.grad is not None
    assert torch.isfinite(transform.grad).all()
    assert transform.grad[0, 0, 3].abs().item() > 0


def test_warp_one_meter_moves_two_cells_in_positive_x() -> None:
    moved = warp_bev(_one_hot(), _transform(x=1.0), GeometryConfig())
    assert moved.argmax().item() == 50 * 100 + 52


def test_warp_rotation_uses_previous_to_current_direction() -> None:
    moved = warp_bev(_one_hot(50, 52), _transform(radians=torch.pi / 2), GeometryConfig())
    assert moved.argmax().item() == 52 * 100 + 50


def test_warp_translation_respects_asymmetric_geometry_bounds() -> None:
    geometry = GeometryConfig(x_bound=(-10.0, 30.0, 1.0), y_bound=(-5.0, 15.0, 1.0))
    bev = torch.zeros(1, 1, 20, 40)
    bev[0, 0, 5, 10] = 1.0
    moved = warp_bev(bev, _transform(x=1.0), geometry)
    assert moved.argmax().item() == 5 * 40 + 11
