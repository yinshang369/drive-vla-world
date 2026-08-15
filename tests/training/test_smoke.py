import json

from drive_vla_world.training.smoke import run_smoke


def test_smoke_loss_decreases_and_writes_replayable_artifacts(tmp_path) -> None:
    """Dropping a training stage or artifact makes the offline smoke result unusable."""
    result = run_smoke(tmp_path, steps=12, seed=7)
    assert result.final_loss < result.initial_loss
    for name in ("checkpoint.pt", "metrics.json", "manifest.json", "result.json", "replay.json"):
        assert (tmp_path / name).is_file()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["source"] == "synthetic"
    assert manifest["seed"] == 7
    assert manifest["config_hash"]
    assert manifest["initial_loss"] == result.initial_loss
    assert manifest["final_loss"] == result.final_loss
    assert set(manifest["file_checksums"]) >= {"checkpoint.pt", "metrics.json", "result.json", "replay.json"}
    assert manifest["environment"]["python"]
