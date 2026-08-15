"""Schema-checked, portable checkpoint serialization."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

import torch

SCHEMA_VERSION = 1


class CheckpointError(ValueError):
    pass


def _portable(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, float, str, torch.Tensor)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_portable(item) for item in value)
    # Torch optimizer state uses integer parameter IDs as mapping keys.  They
    # are primitives too and retaining them preserves optimizer restoration.
    return isinstance(value, dict) and all(isinstance(key, (str, int)) and _portable(item) for key, item in value.items())


def _config_value(config: Mapping[str, Any] | Any) -> Any:
    return asdict(config) if is_dataclass(config) else config


def canonical_config_hash(config: Mapping[str, Any] | Any) -> str:
    value = _config_value(config)
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def save_checkpoint(path: str | Path, model: torch.nn.Module, config: Mapping[str, Any] | Any, *, epoch: int, global_step: int = 0, batch_in_epoch: int = 0, accumulation_step: int = 0, manifest_hash: str | None = None, optimizer: torch.optim.Optimizer | None = None, scheduler: Any = None, scaler: Any = None, sampler_state: Mapping[str, Any] | None = None, rng_state: Mapping[str, Any] | None = None, gradients: Mapping[str, torch.Tensor] | None = None, extra: Mapping[str, Any] | None = None) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "config_hash": canonical_config_hash(config), "config": _config_value(config), "epoch": int(epoch), "global_step": int(global_step), "batch_in_epoch": int(batch_in_epoch), "accumulation_step": int(accumulation_step), "model_state_dict": model.state_dict()}
    if manifest_hash is not None:
        payload["manifest_hash"] = manifest_hash
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    if sampler_state is not None:
        payload["sampler_state"] = dict(sampler_state)
    if rng_state is not None:
        payload["rng_state"] = dict(rng_state)
    if gradients is not None:
        payload["gradients"] = dict(gradients)
    if extra:
        payload["extra"] = dict(extra)
    if not _portable(payload):
        raise CheckpointError("checkpoint payload must contain only tensors and portable primitives")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
        torch.save(payload, temporary)
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    return target


def _torch_load(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 2.0
        return torch.load(path, map_location="cpu")


def load_checkpoint(path: str | Path, model: torch.nn.Module, config: Mapping[str, Any] | Any, *, optimizer: torch.optim.Optimizer | None = None, scheduler: Any = None, scaler: Any = None, expected_manifest_hash: str | None = None) -> dict[str, Any]:
    payload = _torch_load(Path(path))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise CheckpointError("checkpoint schema version is unsupported")
    if payload.get("config_hash") != canonical_config_hash(config):
        raise CheckpointError("checkpoint config hash does not match requested config")
    if expected_manifest_hash is not None and payload.get("manifest_hash") != expected_manifest_hash:
        raise CheckpointError("checkpoint eligible manifest hash does not match requested manifest")
    state = payload.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise CheckpointError("checkpoint lacks model weights")
    expected_state = model.state_dict()
    if state.keys() != expected_state.keys() or any(not isinstance(state[name], torch.Tensor) or state[name].shape != expected_state[name].shape for name in expected_state):
        raise CheckpointError("checkpoint model weights are incompatible")
    if optimizer is not None and "optimizer_state_dict" in payload and not isinstance(payload["optimizer_state_dict"], Mapping):
        raise CheckpointError("checkpoint optimizer state is invalid")
    if scheduler is not None and "scheduler_state_dict" in payload and not isinstance(payload["scheduler_state_dict"], Mapping):
        raise CheckpointError("checkpoint scheduler state is invalid")
    # Every rejection above happens before any mutable state is changed.
    model.load_state_dict(state)
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in payload:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in payload:
        scaler.load_state_dict(payload["scaler_state_dict"])
    return payload
