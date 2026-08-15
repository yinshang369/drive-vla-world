import json
from pathlib import Path

from drive_vla_world.data.nuscenes_index import build_index
from drive_vla_world.data.splits import split_scenes
from test_nuscenes_index import write_fake_nuscenes


def test_split_is_scene_isolated_and_deterministic(tmp_path: Path) -> None:
    """Splitting individual samples would leak temporally adjacent frames across evaluation."""
    write_fake_nuscenes(tmp_path, scenes=9)
    index = build_index(tmp_path, "v1.0-mini")
    first = split_scenes(index, seed=17, ratios=(0.7, 0.15, 0.15))
    second = split_scenes(index, seed=17, ratios=(0.7, 0.15, 0.15))
    groups = (set(first.train_scenes), set(first.val_scenes), set(first.test_scenes))
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert first.content_hash == second.content_hash
    assert set(first.sample_splits.values()) == {"train", "val", "test"}
    assert first.to_dict()["source_version"] == "v1.0-mini"
    assert first.to_dict()["excluded_samples"] == []


def test_manifest_json_is_canonical_and_includes_its_hash(tmp_path: Path) -> None:
    """Omitting provenance or a stable hash makes a split impossible to audit or reproduce."""
    write_fake_nuscenes(tmp_path, scenes=3)
    manifest = split_scenes(build_index(tmp_path, "v1.0-mini"), seed=2, ratios=(0.34, 0.33, 0.33))
    payload = json.loads(manifest.to_json())
    assert payload["hash"] == manifest.content_hash
    assert payload["seed"] == 2
    assert payload["ratios"] == [0.34, 0.33, 0.33]
    assert payload["source_version"] == "v1.0-mini"
