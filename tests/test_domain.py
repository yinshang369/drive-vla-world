import pytest
import torch

from drive_vla_world.domain import CameraBatch


def test_camera_batch_rejects_wrong_camera_count() -> None:
    with pytest.raises(ValueError, match="six cameras"):
        CameraBatch(
            images=torch.zeros(1, 3, 5, 3, 256, 448),
            intrinsics=None,
            camera_to_ego=None,
            timestamps=None,
        )
