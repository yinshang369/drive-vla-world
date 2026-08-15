import json
import torch

from drive_vla_world.data.synthetic import SyntheticDataset, synthetic_model_config
from drive_vla_world.models.network import DriveVLAWorld
from drive_vla_world.training.losses import compute_losses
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
    assert manifest["model"] == "DriveVLAWorld"
    checkpoint = torch.load(tmp_path / "checkpoint.pt", map_location="cpu")
    assert checkpoint["model"] == "DriveVLAWorld"
    assert {"occupancy", "depth", "waypoints"} <= set(checkpoint["loss_components"])
    restored = DriveVLAWorld(synthetic_model_config(), pretrained_backbone=False, feature_channels=4)
    restored.load_state_dict(checkpoint["model_state_dict"])
    assert checkpoint["parameter_changed"]
    replay = json.loads((tmp_path / "replay.json").read_text())
    assert replay["stages"].index("evaluation") > replay["stages"].index("backward")
    assert "result" in replay["stages"]
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    required = {"occupancy_miou", "occupancy_miou/current", "occupancy_miou/future", "ade", "fde"}
    assert required <= set(metrics["evaluation"])
    assert all(set(metrics["evaluation"][key]) == {"value", "numerator", "denominator"} for key in required)
    assert manifest["git_commit"]
    assert manifest["optimizer"]["name"] == "Adam"
    assert manifest["loss_config"]
    assert manifest["fixture_identity"]["sample_content_hash"]
    assert {"torch", "torchvision", "numpy"} <= set(manifest["package_versions"])
    assert manifest["deterministic_settings"]["seed"] == 7


def test_production_model_and_multitask_loss_backpropagate_on_synthetic_scene() -> None:
    """Replacing the production forward/loss path with a scalar surrogate breaks this integration."""
    torch.manual_seed(7)
    model = DriveVLAWorld(synthetic_model_config(), pretrained_backbone=False, feature_channels=4)
    report = compute_losses(model(SyntheticDataset(7, 1)[0]), SyntheticDataset(7, 1)[0])
    report.total.backward()
    assert report.valid_counts == {"occupancy": 528, "depth": 9, "waypoints": 6}
    assert any(parameter.grad is not None for parameter in model.parameters())
