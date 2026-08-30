import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from drive_vla_world.cli import app
from native_fixtures import BOUNDED_PROFILE, write_native_root


def test_synthetic_train_config_then_evaluate_run_reloads_checkpoint(tmp_path: Path) -> None:
    config_path = tmp_path / "synthetic.yaml"
    config_path.write_text(yaml.safe_dump({
        "source": "synthetic", "output": str(tmp_path / "runs"), "epochs": 1, "max_steps": 1,
        "gradient_accumulation_steps": 1, "amp": False, "device": "cpu", "seed": 7,
        "feature_channels": 4, "freeze_backbone_epochs": 0, "dataset_count": 1,
    }), encoding="utf-8")
    trained = CliRunner().invoke(app, ["train", "--config", str(config_path)])
    assert trained.exit_code == 0, trained.output
    run_dir = Path(trained.output.split("run_dir=", 1)[1].strip().splitlines()[0])
    evaluated = CliRunner().invoke(app, ["evaluate", "--run", str(run_dir)])
    assert evaluated.exit_code == 0, evaluated.output
    report = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert report["source"] == "synthetic" and report["sample_count"] == 1
    assert report["checkpoint_hash"] and report["split_manifest_hash"]
    assert report["timing_protocol"]["measured_batches"] == 1
    assert report["metrics"]["latency_seconds"]["validity_denominator"] == 1


def test_evaluate_native_run_without_external_root_is_honestly_incomplete(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("NUSCENES_ROOT", raising=False)
    run = tmp_path / "native-run"; run.mkdir()
    config = {"source": "nuscenes_mini", "model_config": {}, "feature_channels": 4}
    (run / "config.json").write_text(json.dumps({"schema_version": 1, "config_hash": "x", "config": config}), encoding="utf-8")
    (run / "eligible_manifest.json").write_text(json.dumps({"eligible_samples": []}), encoding="utf-8")
    result = CliRunner().invoke(app, ["evaluate", "--run", str(run)])
    assert result.exit_code == 0, result.output
    report = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))
    assert report == {"source": "nuscenes_mini", "status": "acceptance_incomplete", "reason": "NUSCENES_ROOT is not configured; no metrics were produced"}


def test_train_config_then_evaluate_run_executes_fake_native_pipeline(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "native"
    output = tmp_path / "runs"
    write_native_root(root)
    monkeypatch.setenv("NUSCENES_ROOT", str(root))
    config_path = tmp_path / "native.yaml"
    config_path.write_text(yaml.safe_dump({
        "source": "nuscenes_mini", "output": str(output), "epochs": 1, "max_steps": 1,
        **BOUNDED_PROFILE, "feature_channels": 4, "freeze_backbone_epochs": 0,
    }), encoding="utf-8")
    trained = CliRunner().invoke(app, ["train", "--config", str(config_path)])
    assert trained.exit_code == 0, trained.output
    run_dir = Path(trained.output.split("run_dir=", 1)[1].strip().splitlines()[0])
    assert (run_dir / "eligible_manifest.json").is_file() and (run_dir / "checkpoint.pt").is_file()
    manifest = json.loads((run_dir / "eligible_manifest.json").read_text(encoding="utf-8"))
    # Fixed protocol: scene-isolated split under the documented seed and ratios.
    assert manifest["seed"] == 17 and manifest["split_ratios"] == [0.8, 0.1, 0.1]
    assert manifest["instruction_provenance"] == "trajectory_heuristic"
    assert len(manifest["split_manifest"]["hash"]) == 64
    assert not set(manifest["split_manifest"]["train_scenes"]) & set(manifest["split_manifest"]["val_scenes"])
    assert not set(manifest["split_manifest"]["train_scenes"]) & set(manifest["split_manifest"]["test_scenes"])
    # YAML controls the model profile; the old hidden 16x16 native default is gone.
    assert manifest["source"] == "nuscenes_mini"
    evaluated = CliRunner().invoke(app, ["evaluate", "--run", str(run_dir)])
    assert evaluated.exit_code == 0, evaluated.output
    report = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert report["source"] == "nuscenes_mini" and report["sample_count"] > 0
    assert report["provenance"]["evaluation_split"] == "val"
    assert report["provenance"]["instruction_provenance"] == "trajectory_heuristic"
    isolation = report["provenance"]["scene_isolation"]
    assert isolation["evaluation_scenes"] and not set(isolation["train_scenes"]) & set(isolation["evaluation_scenes"])
    assert (run_dir / "evaluation_report.md").is_file()
    assert "instruction_consistency_rate" in report["metrics"]


def test_evaluate_native_run_rejects_train_split_request(tmp_path: Path) -> None:
    run = tmp_path / "native-run"; run.mkdir()
    config = {"source": "nuscenes_mini", "model_config": {}, "feature_channels": 4}
    (run / "config.json").write_text(json.dumps({"schema_version": 1, "config_hash": "x", "config": config}), encoding="utf-8")
    (run / "eligible_manifest.json").write_text(json.dumps({"eligible_samples": []}), encoding="utf-8")
    result = CliRunner().invoke(app, ["evaluate", "--run", str(run), "--split", "train"])
    assert result.exit_code != 0
    assert "split" in result.output


def test_oom_ladder_is_the_documented_fixed_order_and_starts_at_request() -> None:
    from drive_vla_world.cli import OOM_LADDER, _ladder_index

    assert [profile["image_size"] for profile in OOM_LADDER] == [[256, 448], [192, 320], [128, 224]]
    assert [profile["bev_shape"] for profile in OOM_LADDER] == [[100, 100], [80, 80], [64, 64]]
    assert _ladder_index({}) == 0
    assert _ladder_index({"image_size": [192, 320]}) == 1
    assert _ladder_index({"image_size": [128, 224]}) == 2
    assert _ladder_index({"image_size": [999, 999]}) == 0


def test_yaml_model_config_controls_native_profile_resolution_bev_and_depth() -> None:
    from drive_vla_world.cli import _model_config_from_request

    config = _model_config_from_request({
        "image_size": [192, 320],
        "bev_shape": [80, 80],
        "bev_resolution": 0.5,
        "depth_bins": 12,
        "depth_bound": [1.0, 60.0],
        "historical_frames": 4,
    })
    assert (config.image_height, config.image_width) == (192, 320)
    assert config.geometry.bev_shape == (80, 80)
    assert config.geometry.x_bound == (-20.0, 20.0, 0.5)
    assert config.geometry.depth_bins == 12
    assert config.geometry.depth_bound == (1.0, 60.0)
    assert config.historical_frames == 4
    # Absent keys fall back to the documented GTX plan profile, not a hidden tiny one.
    default = _model_config_from_request({})
    assert (default.image_height, default.image_width) == (256, 448)
    assert default.geometry.bev_shape == (100, 100)
    assert default.geometry.depth_bins == 16
