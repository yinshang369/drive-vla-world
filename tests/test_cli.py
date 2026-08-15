import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from drive_vla_world.cli import app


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
