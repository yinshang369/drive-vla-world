import json
from pathlib import Path

import numpy as np
from PIL import Image
from typer.testing import CliRunner
import yaml

from drive_vla_world.cli import app


CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def _write_native_root(root: Path, frames: int = 7) -> None:
    version = root / "v1.0-mini"
    version.mkdir(parents=True)
    samples, sample_data, poses, annotations = [], [], [], []
    sensors = [{"token": f"sensor-{camera}", "channel": camera, "modality": "camera"} for camera in CAMERAS]
    sensors.append({"token": "sensor-lidar", "channel": "LIDAR_TOP", "modality": "lidar"})
    calibrations = [
        {"token": f"cal-{camera}", "sensor_token": f"sensor-{camera}", "camera_intrinsic": [[20, 0, 8], [0, 20, 8], [0, 0, 1]], "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]}
        for camera in CAMERAS
    ]
    calibrations.append({"token": "cal-lidar", "sensor_token": "sensor-lidar", "camera_intrinsic": [], "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]})
    for frame in range(frames):
        token = f"sample-{frame}"
        row = {"token": token, "scene_token": "scene", "timestamp": frame * 1_000_000, "prev": f"sample-{frame - 1}" if frame else "", "next": f"sample-{frame + 1}" if frame + 1 < frames else "", "data": {}, "anns": [f"ann-{frame}"]}
        for offset, camera in enumerate(CAMERAS):
            filename = f"samples/{camera}/{token}.png"
            path = root / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), (frame, offset, 0)).save(path)
            data_token = f"{token}-{camera}"
            sample_data.append({"token": data_token, "sample_token": token, "filename": filename, "timestamp": frame * 1_000_000 + offset, "calibrated_sensor_token": f"cal-{camera}", "ego_pose_token": f"pose-{frame}"})
            row["data"][camera] = data_token
        lidar_filename = f"samples/LIDAR_TOP/{token}.bin"
        lidar_path = root / lidar_filename
        lidar_path.parent.mkdir(parents=True, exist_ok=True)
        np.asarray([[0.0, 0.0, 10.0, 1.0, 0.0]], dtype=np.float32).tofile(lidar_path)
        lidar_token = f"{token}-lidar"
        sample_data.append({"token": lidar_token, "sample_token": token, "filename": lidar_filename, "timestamp": frame * 1_000_000, "calibrated_sensor_token": "cal-lidar", "ego_pose_token": f"pose-{frame}"})
        row["data"]["LIDAR_TOP"] = lidar_token
        samples.append(row)
        poses.append({"token": f"pose-{frame}", "translation": [float(frame), 0, 0], "rotation": [1, 0, 0, 0]})
        annotations.append({"token": f"ann-{frame}", "sample_token": token, "instance_token": "instance", "translation": [float(frame) + 1, 0, 0], "size": [1, 2, 1.5], "rotation": [1, 0, 0, 0]})
    tables = {
        "scene": [{"token": "scene", "first_sample_token": "sample-0", "log_token": "log"}],
        "log": [{"token": "log", "location": "test-location"}],
        "sample": samples,
        "sample_data": sample_data,
        "sensor": sensors,
        "calibrated_sensor": calibrations,
        "ego_pose": poses,
        "sample_annotation": annotations,
        "instance": [{"token": "instance", "category_token": "category"}],
        "category": [{"token": "category", "name": "vehicle.car"}],
    }
    for name, rows in tables.items():
        (version / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    maps = root / "maps" / "expansion"
    maps.mkdir(parents=True)
    nodes = [{"token": f"node-{index}", "x": x, "y": y} for index, (x, y) in enumerate(((-2, -2), (10, -2), (10, 2), (-2, 2)))]
    (maps / "test-location.json").write_text(json.dumps({"node": nodes, "polygon": [{"token": "polygon", "exterior_node_tokens": [node["token"] for node in nodes]}], "drivable_area": [{"token": "road", "polygon_tokens": ["polygon"]}]}), encoding="utf-8")


def test_nuscenes_mini_cli_runs_four_native_bounded_experiments(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "native"
    output = tmp_path / "output"
    _write_native_root(root)
    monkeypatch.setenv("NUSCENES_ROOT", str(root))
    result = CliRunner().invoke(app, ["ablate", "--source", "nuscenes_mini", "--max-steps", "1", "--output", str(output)])
    assert result.exit_code == 0, result.output
    records = json.loads((output / "ablation_runs.json").read_text(encoding="utf-8"))
    assert [record["name"] for record in records] == ["full", "no_temporal", "no_language", "no_world_loss"]
    assert all(record["status"] == "completed" and record["source"] == "nuscenes_mini" for record in records)
    assert all(record["training_steps"] == 1 and record["sample_count"] > 0 for record in records)
    assert all(len(record["config_hash"]) == len(record["checkpoint_hash"]) == len(record["split_manifest_hash"]) == 64 for record in records)
    report = (output / "ablation_report.md").read_text(encoding="utf-8")
    assert "unavailable" not in report.lower()


def test_nuscenes_mini_cli_records_typed_data_failure_without_synthetic_fallback(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "broken"
    root.mkdir()
    monkeypatch.setenv("NUSCENES_ROOT", str(root))
    output = tmp_path / "output"
    result = CliRunner().invoke(app, ["ablate", "--source", "nuscenes_mini", "--max-steps", "1", "--output", str(output)])
    assert result.exit_code == 0, result.output
    records = json.loads((output / "ablation_runs.json").read_text(encoding="utf-8"))
    assert all(record["status"] == "failed_real_data" for record in records)
    assert all(record["source"] == "nuscenes_mini" and "reason" in record for record in records)
    assert "synthetic" not in json.dumps(records).lower()


def test_train_config_then_evaluate_run_executes_fake_native_pipeline(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "native"
    output = tmp_path / "runs"
    _write_native_root(root)
    monkeypatch.setenv("NUSCENES_ROOT", str(root))
    config_path = tmp_path / "native.yaml"
    config_path.write_text(yaml.safe_dump({
        "source": "nuscenes_mini", "output": str(output), "epochs": 1, "max_steps": 1,
        "gradient_accumulation_steps": 1, "amp": False, "device": "cpu", "seed": 7,
        "feature_channels": 4, "freeze_backbone_epochs": 0,
    }), encoding="utf-8")
    trained = CliRunner().invoke(app, ["train", "--config", str(config_path)])
    assert trained.exit_code == 0, trained.output
    run_dir = Path(trained.output.split("run_dir=", 1)[1].strip().splitlines()[0])
    assert (run_dir / "eligible_manifest.json").is_file() and (run_dir / "checkpoint.pt").is_file()
    evaluated = CliRunner().invoke(app, ["evaluate", "--run", str(run_dir)])
    assert evaluated.exit_code == 0, evaluated.output
    report = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert report["source"] == "nuscenes_mini" and report["sample_count"] > 0
    assert (run_dir / "evaluation_report.md").is_file()
