import pytest
import torch

from drive_vla_world.training.checkpoints import CheckpointError, load_checkpoint, save_checkpoint


def test_checkpoint_rejects_config_mismatch_before_model_mutation(tmp_path) -> None:
    """Removing the config guard would silently load incompatible weights."""
    source = torch.nn.Linear(2, 1)
    path = save_checkpoint(tmp_path / "model.pt", source, {"model": "tiny"}, epoch=1)
    target = torch.nn.Linear(2, 1)
    before = {name: value.detach().clone() for name, value in target.state_dict().items()}
    with pytest.raises(CheckpointError, match="config hash"):
        load_checkpoint(path, target, {"model": "other"})
    assert all(torch.equal(value, target.state_dict()[name]) for name, value in before.items())


def test_checkpoint_rejects_unknown_schema(tmp_path) -> None:
    """Accepting a future schema would make artifact interpretation unsafe."""
    path = tmp_path / "bad.pt"
    torch.save({"schema_version": 99, "config_hash": "x", "model_state_dict": {}}, path)
    with pytest.raises(CheckpointError, match="schema"):
        load_checkpoint(path, torch.nn.Linear(2, 1), {"model": "tiny"})


def test_checkpoint_rejects_nonportable_extra_before_writing(tmp_path) -> None:
    """Arbitrary Python objects make weights-only restoration unsafe."""
    path = tmp_path / "unsafe.pt"
    with pytest.raises(CheckpointError, match="payload"):
        save_checkpoint(path, torch.nn.Linear(2, 1), {"model": "tiny"}, epoch=1, extra={"bad": object()})
    assert not path.exists()


def test_checkpoint_round_trips_with_weights_only_loader(tmp_path) -> None:
    """A checkpoint must remain readable by Torch's safe weights-only loader."""
    path = save_checkpoint(tmp_path / "safe.pt", torch.nn.Linear(2, 1), {"model": "tiny"}, epoch=1, extra={"counts": [1, 2]})
    assert torch.load(path, map_location="cpu", weights_only=True)["extra"] == {"counts": [1, 2]}


def test_checkpoint_rejects_nonportable_optimizer_state_before_writing(tmp_path) -> None:
    """An optimizer object in its state would defeat weights-only checkpoint loading."""
    class UnsafeOptimizer(torch.optim.SGD):
        def state_dict(self):
            return {"state": {"bad": object()}, "param_groups": []}

    path = tmp_path / "unsafe-optimizer.pt"
    with pytest.raises(CheckpointError, match="payload"):
        save_checkpoint(path, torch.nn.Linear(2, 1), {"model": "tiny"}, epoch=1, optimizer=UnsafeOptimizer(torch.nn.Linear(2, 1).parameters(), lr=0.1))
    assert not path.exists()


def test_checkpoint_with_optimizer_round_trips_weights_only(tmp_path) -> None:
    """Optimizer tensor state must remain accepted by the safe Torch loader."""
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    model(torch.ones(1, 2)).sum().backward(); optimizer.step()
    path = save_checkpoint(tmp_path / "optimizer.pt", model, {"model": "tiny"}, epoch=1, optimizer=optimizer)
    assert "optimizer_state_dict" in torch.load(path, map_location="cpu", weights_only=True)


def test_checkpoint_save_is_atomic_when_serialization_fails(tmp_path, monkeypatch) -> None:
    """A failed save must not replace the last reloadable checkpoint with partial bytes."""
    path = tmp_path / "atomic.pt"
    path.write_bytes(b"known-good")

    def fail_save(_payload, destination):
        destination = destination.name if hasattr(destination, "write") else destination
        __import__("pathlib").Path(destination).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(path, torch.nn.Linear(1, 1), {"model": "tiny"}, epoch=0)
    assert path.read_bytes() == b"known-good"


def test_checkpoint_records_truthful_training_cursor(tmp_path) -> None:
    path = save_checkpoint(
        tmp_path / "cursor.pt",
        torch.nn.Linear(1, 1),
        {"model": "tiny"},
        epoch=1,
        global_step=3,
        batch_in_epoch=1,
        accumulation_step=1,
        manifest_hash="a" * 64,
    )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert {key: payload[key] for key in ("epoch", "global_step", "batch_in_epoch", "accumulation_step")} == {
        "epoch": 1, "global_step": 3, "batch_in_epoch": 1, "accumulation_step": 1
    }
    assert payload["manifest_hash"] == "a" * 64
