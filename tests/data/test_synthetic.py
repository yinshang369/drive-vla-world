import torch

from drive_vla_world.data.synthetic import SyntheticDataset


def test_synthetic_scene_is_seed_deterministic() -> None:
    """Changing scene synthesis must change this reproducible content identity."""
    assert SyntheticDataset(7, 2)[0].content_hash == SyntheticDataset(7, 2)[0].content_hash


def test_synthetic_scene_exercises_full_model_batch_contract() -> None:
    """Removing a camera, future label, sparse mask, or VLA target breaks smoke coverage."""
    sample = SyntheticDataset(7, 1)[0]
    assert sample.cameras.images.shape[:3] == (1, 3, 6)
    assert sample.instruction == "turn left"
    assert sample.occupancy_targets.shape[1] == 4
    assert sample.waypoint_targets.shape == (1, 6, 2)
    assert sample.depth_mask.dtype is torch.bool
    assert sample.depth_mask.any() and not sample.depth_mask.all()
    assert sample.collision_targets.tolist() == [0.0]
    assert sample.instruction_adherence_targets.tolist() == [1.0]
