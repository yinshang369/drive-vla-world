import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from drive_vla_world.config import GeometryConfig, ModelConfig
from drive_vla_world.data.nuscenes_dataset import NuScenesTemporalDataset
from drive_vla_world.semantics import SemanticID
from drive_vla_world.data.nuscenes_index import build_index
from drive_vla_world.data.splits import split_scenes
from drive_vla_world.data.synthetic import SyntheticDataset


def test_temporal_dataset_exposes_unbatched_core_contract_from_index_and_manifest() -> None:
    """Returning a pre-batched sample would make DataLoader collation add a bogus axis."""
    config = ModelConfig(image_height=32, image_width=32, geometry=GeometryConfig((-2, 2, 1), (-2, 2, 1)))
    dataset = NuScenesTemporalDataset.from_model_batches(SyntheticDataset(1, 1), config=config)
    item = dataset[0]
    assert item.images.shape == (3, 6, 3, 16, 16)
    assert item.intrinsics.shape == (3, 6, 3, 3)
    assert item.ego_to_world.shape == (3, 4, 4)
    assert item.occupancy_targets.shape[0] == 4
    assert item.depth_targets.shape[:3] == (3, 6, 1)
    assert item.waypoint_targets.shape == (6, 2)
    assert item.depth_mask.dtype is torch.bool


@pytest.mark.skipif(not __import__("os").environ.get("NUSCENES_ROOT"), reason="NUSCENES_ROOT is not configured; external runtime data is unavailable")
def test_real_nuscenes_root_contract() -> None:
    root = Path(__import__("os").environ["NUSCENES_ROOT"])
    index = build_index(root, "v1.0-mini")
    manifest = split_scenes(index, 17, (0.8, 0.1, 0.1))
    config = ModelConfig()
    datasets = [NuScenesTemporalDataset(index, manifest, split, config) for split in ("train", "val", "test")]
    dataset = next(candidate for candidate in datasets if len(candidate))
    item = dataset[0]
    assert item.images.shape == (3, 6, 3, 256, 448)
    assert item.occupancy_targets.shape == (4, 100, 100)
    assert item.scene_token and item.sample_token and item.content_hash


def _raw_scene(root: Path, frames: int = 7) -> tuple[object, object]:
    version = root / "v1.0-mini"; version.mkdir(parents=True)
    cameras = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
    samples, data, poses = [], [], []
    sensors = [{"token": f"sensor-{name}", "channel": name, "modality": "camera"} for name in cameras]
    sensors.append({"token": "sensor-lidar", "channel": "LIDAR_TOP", "modality": "lidar"})
    calibration = [{"token": f"c-{name}", "sensor_token": f"sensor-{name}", "camera_intrinsic": [[20, 0, 8], [0, 20, 8], [0, 0, 1]], "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]} for name in cameras]
    calibration.append({"token": "c-lidar", "sensor_token": "sensor-lidar", "camera_intrinsic": [], "translation": [0,0,0], "rotation": [1,0,0,0]})
    annotations = []
    for index in range(frames):
        token = f"s{index}"; record = {"token": token, "scene_token": "scene", "timestamp": index * 1_000_000, "prev": f"s{index-1}" if index else "", "next": f"s{index+1}" if index + 1 < frames else "", "data": {}, "anns": [f"ann-v{index}", f"ann-p{index}"]}
        for camera, camera_offset in zip(cameras, (5, 0, 4, 1, 3, 2)):
            filename = f"samples/{camera}/{token}.png"; path = root / filename; path.parent.mkdir(parents=True, exist_ok=True); Image.new("RGB", (16, 16), (index, 0, 0)).save(path)
            dtoken = f"{token}-{camera}"; data.append({"token": dtoken, "sample_token": token, "filename": filename, "timestamp": index * 1_000_000 + camera_offset, "calibrated_sensor_token": f"c-{camera}", "ego_pose_token": f"p{index}"}); record["data"][camera] = dtoken
        lidar = root / f"lidar/{token}.bin"; lidar.parent.mkdir(parents=True, exist_ok=True); torch.tensor([[0., 0., 10., 1., 0.]]).numpy().astype("float32").tofile(lidar)
        data.append({"token": f"{token}-lidar", "sample_token": token, "filename": f"lidar/{token}.bin", "timestamp": index * 1_000_000, "calibrated_sensor_token": "c-lidar", "ego_pose_token": f"p{index}"}); record["data"]["LIDAR_TOP"] = f"{token}-lidar"
        poses.append({"token": f"p{index}", "translation": [float(index), 0, 0], "rotation": [1,0,0,0]}); samples.append(record)
        annotations.extend([
            {"token": f"ann-v{index}", "sample_token": token, "instance_token": "instance-v", "translation": [float(index) + 1.0, 0.0, 0.0], "size": [1.0, 2.0, 1.5], "rotation": [1,0,0,0]},
            {"token": f"ann-p{index}", "sample_token": token, "instance_token": "instance-p", "translation": [float(index) - 1.0, 1.0, 0.0], "size": [1.2, 1.2, 1.8], "rotation": [1,0,0,0]},
        ])
    tables = {
        "scene": [{"token":"scene", "first_sample_token":"s0", "log_token": "log"}],
        "log": [{"token": "log", "location": "test-location"}],
        "sample": samples, "sample_data": data, "sensor": sensors,
        "calibrated_sensor": calibration, "ego_pose": poses,
        "sample_annotation": annotations,
        "instance": [{"token": "instance-v", "category_token": "cat-v"}, {"token": "instance-p", "category_token": "cat-p"}],
        "category": [{"token": "cat-v", "name": "vehicle.car"}, {"token": "cat-p", "name": "human.pedestrian.adult"}],
    }
    for name, rows in tables.items(): (version / f"{name}.json").write_text(json.dumps(rows))
    expansion = root / "maps" / "expansion"; expansion.mkdir(parents=True)
    nodes = [{"token": f"n{i}", "x": x, "y": y} for i, (x, y) in enumerate(((-1,-3),(10,-3),(10,3),(-1,3)))]
    (expansion / "test-location.json").write_text(json.dumps({"node": nodes, "polygon": [{"token": "poly", "exterior_node_tokens": ["n0","n1","n2","n3"]}], "drivable_area": [{"token": "road", "polygon_tokens": ["poly"]}]}))
    index = build_index(root, "v1.0-mini"); return index, split_scenes(index, 1, (1,0,0))


def test_raw_tables_yield_only_anchor_with_three_history_and_three_future(tmp_path: Path) -> None:
    """Including a scene edge would fabricate temporal context across an unavailable frame."""
    index, manifest = _raw_scene(tmp_path)
    dataset = NuScenesTemporalDataset(index, manifest, "train", ModelConfig(image_height=16, image_width=16, geometry=GeometryConfig((-2,2,1),(-2,2,1))))
    assert len(dataset) == 2
    item = dataset[0]
    assert item.images.shape == (3, 6, 3, 16, 16)
    assert item.occupancy_targets.shape == (4, 4, 4)
    assert item.depth_targets.shape == (3, 6, 1, 1)
    assert item.depth_mask.any()
    assert {SemanticID.DRIVABLE, SemanticID.VEHICLE, SemanticID.PEDESTRIAN}.issubset(set(item.occupancy_targets[0].unique().tolist()))
    assert item.scene_token == "scene"
    assert item.sample_token == "s2"
    assert len(item.content_hash) == 64


def test_raw_dataset_reports_missing_lidar_token_and_path(tmp_path: Path) -> None:
    """A generic decoder failure hides which external asset must be repaired."""
    index, manifest = _raw_scene(tmp_path)
    (tmp_path / "lidar" / "s2.bin").unlink()
    dataset = NuScenesTemporalDataset(index, manifest, "train", ModelConfig(image_height=16, image_width=16, geometry=GeometryConfig((-2,2,1),(-2,2,1))))
    with pytest.raises(ValueError, match=r"s2.*lidar"):
        dataset[0]
