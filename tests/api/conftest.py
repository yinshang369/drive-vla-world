"""Shared fixtures: bounded artifact root populated with one fake experiment."""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

TESTS_DIR = str(Path(__file__).parents[1])
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)


def populate_run(root: Path, experiment_id: str = "run-abc-1", *, source: str = "synthetic") -> Path:
    run = root / experiment_id
    run.mkdir(parents=True)
    config = {
        "schema_version": 1,
        "config_hash": "a" * 64,
        "config": {"source": source, "seed": 17, "model_config": {"image_height": 16}, "data_root": "E:/data/nuscenes"},
    }
    (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run / "result.json").write_text(json.dumps({"status": "completed", "metrics": {"steps": 2}}), encoding="utf-8")
    (run / "evaluation.json").write_text(json.dumps({
        "source": source,
        "sample_count": 2,
        "checkpoint_hash": "b" * 64,
        "split_manifest_hash": "c" * 64,
        "metrics": {"occupancy_miou": {"value": 0.5, "validity_denominator": 2}, "instruction_consistency_rate": {"value": 0.5, "validity_denominator": 2}},
    }), encoding="utf-8")
    (run / "failure_records.json").write_text(json.dumps([{"sample_token": "s0", "ade": 1.5}]), encoding="utf-8")
    (run / "trace.json").write_text(json.dumps({"events": ["config", "train", "checkpoint", "result"]}), encoding="utf-8")
    replay = run / "replay"
    replay.mkdir()
    (replay / "index.json").write_text(json.dumps({
        "schema_version": 1,
        "source": source,
        "source_label": "Synthetic" if source == "synthetic" else "nuScenes-mini",
        "samples": [{
            "sample_token": "sample-0",
            "scene_token": "scene-0",
            "instruction": "turn left",
            "instruction_provenance": "fixture_authored" if source == "synthetic" else "trajectory_heuristic",
            "cameras": {"CAM_FRONT": {"artifact_path": f"replay/sample-0/CAM_FRONT.png"}},
            "waypoints": {"predicted": [[1.0, 0.1]], "target": [[1.0, 0.5]]},
            "bev": {"current": f"replay/sample-0/bev_current.png"},
            "metrics": {"ade": 0.4},
        }],
    }), encoding="utf-8")
    png = bytes.fromhex("89504e470d0a1a0a0000000d494844520000000100000001080600000" "01f15c4890000000d49444154789c626001000000ffff03000006000557bfabd40000000049454e44ae426082")
    (replay / "sample-0").mkdir()
    (replay / "sample-0" / "CAM_FRONT.png").write_bytes(png)
    (replay / "sample-0" / "bev_current.png").write_bytes(png)
    return run


@pytest.fixture()
def artifact_root(tmp_path: Path) -> Path:
    root = tmp_path / "experiments"
    root.mkdir()
    populate_run(root)
    return root


@pytest.fixture()
def client(artifact_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from drive_vla_world.api import app
    from drive_vla_world.settings import WorkbenchSettings

    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setattr("drive_vla_world.api.settings", WorkbenchSettings(artifact_root=artifact_root, data_root=data_root))
    return TestClient(app, raise_server_exceptions=False)
