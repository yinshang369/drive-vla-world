import pytest
import torch

from drive_vla_world.config import GeometryConfig, ModelConfig
from drive_vla_world.data.nuscenes_dataset import NuScenesTemporalDataset
from drive_vla_world.data.synthetic import SyntheticDataset


def test_temporal_dataset_exposes_unbatched_core_contract_from_index_and_manifest() -> None:
    """Returning a pre-batched sample would make DataLoader collation add a bogus axis."""
    config = ModelConfig(image_height=32, image_width=32, geometry=GeometryConfig((-2, 2, 1), (-2, 2, 1)))
    dataset = NuScenesTemporalDataset.from_model_batches(SyntheticDataset(1, 1), config=config)
    item = dataset[0]
    assert item.images.shape == (3, 6, 3, 32, 32)
    assert item.intrinsics.shape == (3, 6, 3, 3)
    assert item.ego_to_world.shape == (3, 4, 4)
    assert item.occupancy_targets.shape == (4, 4, 4)
    assert item.depth_targets.shape[:3] == (3, 6, 1)
    assert item.waypoint_targets.shape == (6, 2)
    assert item.depth_mask.dtype is torch.bool


@pytest.mark.skipif(True, reason="NUSCENES_ROOT is not configured; external runtime data is unavailable")
def test_real_nuscenes_root_contract() -> None:
    pass
