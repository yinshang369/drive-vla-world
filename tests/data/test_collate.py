import torch
import pytest
from dataclasses import replace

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
    assert batch.instruction == ("turn left", "turn left")
    assert batch.content_hashes == (items[0].content_hash, items[1].content_hash)
    assert batch.instruction_provenance == ("fixture_authored", "fixture_authored")


def test_from_model_batches_preserves_plural_identity_through_collate() -> None:
    """Replacing valid identities with batch/unknown makes replay and audit metadata ambiguous."""
    source = SyntheticDataset(3, 2)
    batches = [
        replace(source[index], scene_tokens=(f"scene-{index}",), sample_tokens=(f"sample-{index}",), content_hashes=(f"hash-{index}",))
        for index in range(2)
    ]
    items = NuScenesTemporalDataset.from_model_batches(batches, config=synthetic_model_config())
    batch = collate_model_batches([items[0], items[1]])
    assert batch.scene_tokens == ("scene-0", "scene-1")
    assert batch.sample_tokens == ("sample-0", "sample-1")
    assert batch.content_hashes == ("hash-0", "hash-1")


def test_collate_model_batches_flattens_plural_identity_without_fallbacks() -> None:
    first = replace(SyntheticDataset(5, 1)[0], scene_tokens=("scene-a",), sample_tokens=("sample-a",), content_hashes=("hash-a",))
    second = replace(SyntheticDataset(6, 1)[0], scene_tokens=("scene-b",), sample_tokens=("sample-b",), content_hashes=("hash-b",))
    batch = collate_model_batches([first, second])
    assert batch.scene_tokens == ("scene-a", "scene-b")
    assert batch.sample_tokens == ("sample-a", "sample-b")
    assert batch.content_hashes == ("hash-a", "hash-b")


def test_from_model_batches_flattens_every_row_with_aligned_metadata() -> None:
    source = SyntheticDataset(8, 2)
    batched = collate_model_batches([
        replace(source[0], scene_tokens=("scene-a",), sample_tokens=("sample-a",), content_hashes=("hash-a",)),
        replace(source[1], instruction=("go straight",), scene_tokens=("scene-b",), sample_tokens=("sample-b",), content_hashes=("hash-b",)),
    ])
    items = NuScenesTemporalDataset.from_model_batches([batched], config=synthetic_model_config())

    assert len(items) == 2
    assert [items[index].instruction for index in range(2)] == ["turn left", "go straight"]
    assert [items[index].scene_token for index in range(2)] == ["scene-a", "scene-b"]
    assert [items[index].sample_token for index in range(2)] == ["sample-a", "sample-b"]
    assert [items[index].content_hash for index in range(2)] == ["hash-a", "hash-b"]
    assert torch.equal(items[1].images, batched.cameras.images[1])


@pytest.mark.parametrize("metadata_name", ["scene_tokens", "sample_tokens", "content_hashes"])
def test_collate_rejects_metadata_group_not_matching_its_own_batch(metadata_name: str) -> None:
    source = SyntheticDataset(9, 3)
    first = collate_model_batches([source[0], source[1]])
    second = source[2]
    object.__setattr__(first, metadata_name, ("only-one",))
    object.__setattr__(second, metadata_name, ("extra-a", "extra-b"))

    with pytest.raises(ValueError, match=rf"{metadata_name}.*batch size"):
        collate_model_batches([first, second])
