import torch

from drive_vla_world.data.collate import collate_model_batches
from drive_vla_world.data.nuscenes_dataset import NuScenesTemporalDataset
from drive_vla_world.data.synthetic import SyntheticDataset, synthetic_model_config


def test_collate_stacks_unbatched_model_batches_and_preserves_metadata() -> None:
    """Dropping a temporal/calibration axis during collation would corrupt model inputs."""
    items = NuScenesTemporalDataset.from_model_batches(SyntheticDataset(3, 2), config=synthetic_model_config())
    batch = collate_model_batches([items[0], items[1]])
    assert batch.cameras.images.shape == (2, 3, 6, 3, 16, 16)
    assert batch.ego_to_world.shape == (2, 3, 4, 4)
    assert batch.waypoint_targets.shape == (2, 6, 2)
    assert batch.instruction == ["turn left", "turn left"]
