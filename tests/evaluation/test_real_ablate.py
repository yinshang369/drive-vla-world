import json
from pathlib import Path

from typer.testing import CliRunner
import yaml

from drive_vla_world.cli import app
from native_fixtures import BOUNDED_PROFILE, write_native_root


def test_nuscenes_mini_cli_runs_four_native_bounded_experiments(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "native"
    output = tmp_path / "output"
    write_native_root(root)
    monkeypatch.setenv("NUSCENES_ROOT", str(root))
    config_path = tmp_path / "bounded.yaml"
    config_path.write_text(yaml.safe_dump(BOUNDED_PROFILE), encoding="utf-8")
    result = CliRunner().invoke(app, ["ablate", "--source", "nuscenes_mini", "--max-steps", "1", "--output", str(output), "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    records = json.loads((output / "ablation_runs.json").read_text(encoding="utf-8"))
    assert [record["name"] for record in records] == ["full", "no_temporal", "no_language", "no_world_loss"]
    assert all(record["status"] == "completed" and record["source"] == "nuscenes_mini" for record in records)
    assert all(record["training_steps"] == 1 and record["sample_count"] > 0 for record in records)
    assert all(len(record["config_hash"]) == len(record["checkpoint_hash"]) == len(record["split_manifest_hash"]) == 64 for record in records)
    report = (output / "ablation_report.md").read_text(encoding="utf-8")
    assert "unavailable" not in report.lower()
    # All four ablations must share one fixed protocol split (seed 17, scene isolation).
    split_manifest = json.loads((output / "split_manifest.json").read_text(encoding="utf-8"))
    assert split_manifest["seed"] == 17 and split_manifest["ratios"] == [0.8, 0.1, 0.1]
    assert not set(split_manifest["train_scenes"]) & set(split_manifest["val_scenes"])
    assert not set(split_manifest["train_scenes"]) & set(split_manifest["test_scenes"])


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


def test_nuscenes_mini_cli_refuses_train_split_evaluation_when_val_is_empty(tmp_path: Path, monkeypatch) -> None:
    """With no val scene the run must end acceptance-incomplete, never evaluate on train."""
    root = tmp_path / "native"
    output = tmp_path / "output"
    write_native_root(root, scenes=2)
    monkeypatch.setenv("NUSCENES_ROOT", str(root))
    config_path = tmp_path / "bounded.yaml"
    config_path.write_text(yaml.safe_dump(BOUNDED_PROFILE), encoding="utf-8")
    result = CliRunner().invoke(app, ["ablate", "--source", "nuscenes_mini", "--max-steps", "1", "--output", str(output), "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    records = json.loads((output / "ablation_runs.json").read_text(encoding="utf-8"))
    assert all(record["status"] == "acceptance_incomplete" for record in records)
    assert all("forbidden" in record.get("reason", "") for record in records)
    assert all("checkpoint_hash" not in record and "metrics" not in record for record in records)
