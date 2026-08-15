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
    assert torch.equal(warp_bev(bev, _transform(), GeometryConfig()), bev)


def test_warp_one_meter_moves_two_cells_in_positive_x() -> None:
    moved = warp_bev(_one_hot(), _transform(x=1.0), GeometryConfig())
    assert moved.argmax().item() == 50 * 100 + 52


def test_warp_rotation_uses_previous_to_current_direction() -> None:
    moved = warp_bev(_one_hot(50, 52), _transform(radians=torch.pi / 2), GeometryConfig())
    assert moved.argmax().item() == 52 * 100 + 50
