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
    with pytest.raises(CheckpointError, match="extra"):
        save_checkpoint(path, torch.nn.Linear(2, 1), {"model": "tiny"}, epoch=1, extra={"bad": object()})
    assert not path.exists()


def test_checkpoint_round_trips_with_weights_only_loader(tmp_path) -> None:
    """A checkpoint must remain readable by Torch's safe weights-only loader."""
    path = save_checkpoint(tmp_path / "safe.pt", torch.nn.Linear(2, 1), {"model": "tiny"}, epoch=1, extra={"counts": [1, 2]})
    assert torch.load(path, map_location="cpu", weights_only=True)["extra"] == {"counts": [1, 2]}
