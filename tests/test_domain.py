import pytest
import torch

from drive_vla_world.domain import CameraBatch, ModelBatch


def valid_camera_inputs() -> dict[str, torch.Tensor]:
    images = torch.zeros(1, 3, 6, 3, 8, 8)
    intrinsics = torch.eye(3).expand(1, 3, 6, 3, 3).clone()
    extrinsics = torch.eye(4).expand(1, 3, 6, 4, 4).clone()
    timestamps = torch.tensor([[0.0, 1.0, 2.0]])
    return {
        "images": images,
        "intrinsics": intrinsics,
        "extrinsics": extrinsics,
        "timestamps": timestamps,
    }


def test_camera_batch_rejects_wrong_camera_count() -> None:
    with pytest.raises(ValueError, match="six cameras"):
        CameraBatch(
            images=torch.zeros(1, 3, 5, 3, 256, 448),
            intrinsics=None,
            camera_to_ego=None,
            timestamps=None,
        )


def test_camera_batch_rejects_singular_full_camera_to_ego_transform() -> None:
    inputs = valid_camera_inputs()
    inputs["extrinsics"][..., 3, :] = 0.0

    with pytest.raises(ValueError, match="invertible"):
        CameraBatch(**inputs)


def test_camera_batch_rejects_nonfinite_intrinsics() -> None:
    inputs = valid_camera_inputs()
    inputs["intrinsics"][..., 0, 0] = torch.nan

    with pytest.raises(ValueError, match="intrinsics must be finite"):
        CameraBatch(**inputs)


def test_camera_batch_rejects_nonfinite_extrinsics() -> None:
    inputs = valid_camera_inputs()
    inputs["extrinsics"][..., 0, 0] = torch.inf

    with pytest.raises(ValueError, match="camera_to_ego transforms must be finite"):
        CameraBatch(**inputs)


def test_camera_batch_rejects_nonmonotonic_timestamps() -> None:
    inputs = valid_camera_inputs()
    inputs["timestamps"] = torch.tensor([[0.0, 2.0, 1.0]])

    with pytest.raises(ValueError, match="timestamps must be monotonic"):
        CameraBatch(**inputs)


@pytest.mark.parametrize("field", ["intrinsics", "extrinsics", "timestamps"])
def test_camera_batch_rejects_mismatched_batch_or_time_axis(field: str) -> None:
    inputs = valid_camera_inputs()
    inputs[field] = inputs[field][:, :2]

    with pytest.raises(ValueError, match="matching images"):
        CameraBatch(**inputs)


def test_model_batch_rejects_ego_poses_with_mismatched_time_axis() -> None:
    """Truncating ego poses must not allow temporal fusion to use stale frames."""
    inputs = valid_camera_inputs()
    with pytest.raises(ValueError, match="ego_to_world must have shape"):
        ModelBatch(CameraBatch(**inputs), ("go straight",), torch.eye(4).expand(1, 2, 4, 4))


def test_model_batch_requires_one_instruction_per_sample() -> None:
    inputs = valid_camera_inputs()
    cameras = CameraBatch(**inputs)
    poses = torch.eye(4).expand(1, 3, 4, 4)
    with pytest.raises(ValueError, match="one instruction per sample"):
        ModelBatch(cameras, "go straight", poses)
    with pytest.raises(ValueError, match="one instruction per sample"):
        ModelBatch(cameras, ("go straight", "turn left"), poses)


def test_model_batch_accepts_documented_instruction_provenance() -> None:
    from drive_vla_world.domain import INSTRUCTION_PROVENANCE

    assert INSTRUCTION_PROVENANCE == frozenset({"trajectory_heuristic", "fixture_authored"})
    cameras = CameraBatch(**valid_camera_inputs())
    batch = ModelBatch(cameras, ("go straight",), torch.eye(4).expand(1, 3, 4, 4), instruction_provenance=("trajectory_heuristic",))
    assert batch.instruction_provenance == ("trajectory_heuristic",)


@pytest.mark.parametrize("provenance", [("undocumented",), ("trajectory_heuristic", "fixture_authored"), "trajectory_heuristic"])
def test_model_batch_rejects_undocumented_or_misaligned_provenance(provenance) -> None:
    cameras = CameraBatch(**valid_camera_inputs())
    with pytest.raises(ValueError, match="instruction_provenance"):
        ModelBatch(cameras, ("go straight",), torch.eye(4).expand(1, 3, 4, 4), instruction_provenance=provenance)
