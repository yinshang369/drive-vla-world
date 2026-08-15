import torch
from types import SimpleNamespace
import json
from pathlib import Path
import pytest
import hashlib
import copy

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
    checkpoint = torch.load(Path(result.run_dir) / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == 1
    assert checkpoint["global_step"] == 3


def test_trainer_persists_exact_eligible_manifest_and_aggregates_all_losses(tmp_path) -> None:
    model = torch.nn.Linear(1, 1)
    batches = [torch.tensor([[1.0]]), torch.tensor([[3.0]])]
    eligible = {"eligible_samples": [{"sample_token": "a"}, {"sample_token": "b"}], "exclusions": {"edge": ["z"]}, "exclusion_counts": {"edge": 1}}

    def loss_fn(output, batch, _weights):
        value = batch.mean()
        return SimpleNamespace(total=output.square().mean() + value, components={"tiny": value}, valid_counts={"tiny": int(value.item())})

    result = Trainer({"source": "synthetic", "epochs": 1, "gradient_accumulation_steps": 1, "amp": False, "device": "cpu", "eligible_manifest": eligible}, artifact_root=tmp_path, model=model, train_data=batches, loss_fn=loss_fn).fit()
    manifest_path = Path(result.run_dir) / "eligible_manifest.json"
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == eligible
    exact_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    run_manifest = json.loads((Path(result.run_dir) / "manifest.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(Path(result.run_dir) / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert run_manifest["eligible_manifest_hash"] == exact_hash == checkpoint["manifest_hash"]
    assert result.metrics["loss_components"] == {"tiny": 2.0}
    assert result.metrics["valid_counts"] == {"tiny": 4}


def test_interrupted_resume_matches_uninterrupted_training_with_accumulation(tmp_path) -> None:
    torch.manual_seed(23)
    initial = torch.nn.Linear(1, 1).state_dict()
    batches = [torch.tensor([[value]]) for value in (1.0, 2.0, 3.0, 4.0)]
    config = {"source": "synthetic", "seed": 17, "epochs": 2, "gradient_accumulation_steps": 2, "amp": False, "device": "cpu", "eligible_manifest": {"eligible_samples": [1, 2, 3, 4], "exclusions": {}, "exclusion_counts": {}}}

    def ordinary(output, batch, _weights):
        value = (output - batch).square().mean()
        return SimpleNamespace(total=value, components={"tiny": value}, valid_counts={"tiny": 1})

    full_model = torch.nn.Linear(1, 1); full_model.load_state_dict(copy.deepcopy(initial))
    full = Trainer(config, artifact_root=tmp_path / "full", model=full_model, train_data=batches, loss_fn=ordinary).fit()
    assert full.status == "completed"

    calls = 0
    def interrupting(output, batch, weights):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise KeyboardInterrupt
        return ordinary(output, batch, weights)

    interrupted_model = torch.nn.Linear(1, 1); interrupted_model.load_state_dict(copy.deepcopy(initial))
    interrupted = Trainer(config, artifact_root=tmp_path / "interrupted", model=interrupted_model, train_data=batches, loss_fn=interrupting).fit()
    assert interrupted.status == "interrupted"
    resume_path = Path(interrupted.run_dir) / "interrupted.pt"
    interrupted_payload = torch.load(resume_path, map_location="cpu", weights_only=True)
    assert interrupted_payload["global_step"] == 3
    assert interrupted_payload["accumulation_step"] == 1

    resumed_model = torch.nn.Linear(1, 1)
    resumed = Trainer(config, artifact_root=tmp_path / "resumed", model=resumed_model, train_data=batches, loss_fn=ordinary, resume_from=resume_path).fit()
    assert resumed.status == "completed"
    assert resumed.metrics["steps"] == 8
    for name, expected in full_model.state_dict().items():
        assert torch.equal(resumed_model.state_dict()[name], expected)
