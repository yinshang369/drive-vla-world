import torch
from types import SimpleNamespace
import json
from pathlib import Path
import pytest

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


def test_evaluation_interval_records_validation_loss(tmp_path) -> None:
    """Skipping validation at the configured interval hides model evaluation."""
    model = torch.nn.Linear(1, 1)
    batch = torch.tensor([[1.0]])
    def loss_fn(output, expected, _weights):
        value = (output - expected).square().mean()
        return SimpleNamespace(total=value, components={"tiny": value}, valid_counts={"tiny": 1})
    result = Trainer({"source": "synthetic", "epochs": 2, "evaluation_interval": 1, "gradient_accumulation_steps": 1, "amp": False, "device": "cpu"}, artifact_root=tmp_path, model=model, train_data=[batch], val_data=[batch], loss_fn=loss_fn).fit()
    assert len(result.metrics["validation_losses"]) == 2


def test_empty_train_data_has_clear_error(tmp_path) -> None:
    """An empty iterable must not fail with an unbound local variable."""
    with pytest.raises(ValueError, match="train_data is empty"):
        Trainer({"device": "cpu"}, artifact_root=tmp_path, model=torch.nn.Linear(1, 1), train_data=[]).fit()


def test_determinism_rejects_cuda_initialized_without_workspace(monkeypatch, tmp_path) -> None:
    """Setting the workspace after CUDA initialization cannot make CuBLAS deterministic."""
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    trainer = Trainer({}, artifact_root=tmp_path, step=lambda: None)
    with pytest.raises(RuntimeError, match="before CUDA initialization"):
        trainer._seed()


def test_max_steps_bounds_training_across_epochs(tmp_path) -> None:
    """A CLI max-steps bound must cap actual Trainer forwards, not just metadata."""
    class CountingLinear(torch.nn.Linear):
        calls = 0

        def forward(self, value):
            self.calls += 1
            return super().forward(value)

    model = CountingLinear(1, 1)
    batches = [torch.tensor([[1.0]]), torch.tensor([[2.0]])]

    def loss_fn(output, batch, _weights):
        value = (output - batch).square().mean()
        return SimpleNamespace(total=value, components={"tiny": value}, valid_counts={"tiny": 1})

    result = Trainer(
        {"source": "synthetic", "epochs": 5, "max_steps": 3, "gradient_accumulation_steps": 1, "amp": False, "device": "cpu"},
        artifact_root=tmp_path,
        model=model,
        train_data=batches,
        loss_fn=loss_fn,
    ).fit()
    assert result.status == "completed"
    assert model.calls == 3
    assert result.metrics["steps"] == 3
