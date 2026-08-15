import torch
from types import SimpleNamespace
import json
from pathlib import Path

from drive_vla_world.training.trainer import Trainer


def test_oom_result_preserves_requested_profile_and_recommends_lower_memory(tmp_path) -> None:
    """Changing the profile after OOM hides the configuration that failed."""
    config = {"source": "synthetic", "image_size": [256, 448], "bev_shape": [100, 100], "batch_size": 1}
    trainer = Trainer(config, artifact_root=tmp_path, step=lambda: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("oom")))
    result = trainer.fit()
    assert result.status == "failed"
    assert result.requested_config == config
    assert "lower" in result.recommendation.lower()


def test_two_epoch_synthetic_training_writes_replayable_artifacts(tmp_path) -> None:
    """Omitting provenance or the checkpoint makes a two-epoch result unreproducible."""
    model = torch.nn.Linear(1, 1)
    batches = [torch.tensor([[1.0]]), torch.tensor([[2.0]])]

    def loss_fn(output, batch, _weights):
        return SimpleNamespace(total=(output - batch).square().mean(), components={"tiny": (output - batch).square().mean()}, valid_counts={"tiny": 1})

    result = Trainer({"source": "synthetic", "seed": 7, "epochs": 2, "gradient_accumulation_steps": 1, "amp": False, "device": "cpu"}, artifact_root=tmp_path, model=model, train_data=batches, loss_fn=loss_fn).fit()
    assert result.status == "completed"
    for name in ("config.json", "manifest.json", "checkpoint.pt", "metrics.json", "trace.json", "result.json"):
        assert (Path(result.run_dir) / name).is_file()
    manifest = json.loads((Path(result.run_dir) / "manifest.json").read_text())
    assert manifest["dataset_source"] == "synthetic"
    assert manifest["config_hash"]
