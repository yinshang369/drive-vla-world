"""Schema-checked, portable checkpoint serialization."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path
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


def save_checkpoint(path: str | Path, model: torch.nn.Module, config: Mapping[str, Any] | Any, *, epoch: int, optimizer: torch.optim.Optimizer | None = None, scheduler: Any = None, extra: Mapping[str, Any] | None = None) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "config_hash": canonical_config_hash(config), "config": _config_value(config), "epoch": int(epoch), "model_state_dict": model.state_dict()}
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if extra:
        payload["extra"] = dict(extra)
    if not _portable(payload):
        raise CheckpointError("checkpoint payload must contain only tensors and portable primitives")
    torch.save(payload, target)
    return target


def _torch_load(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 2.0
        return torch.load(path, map_location="cpu")


def load_checkpoint(path: str | Path, model: torch.nn.Module, config: Mapping[str, Any] | Any, *, optimizer: torch.optim.Optimizer | None = None, scheduler: Any = None) -> dict[str, Any]:
    payload = _torch_load(Path(path))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise CheckpointError("checkpoint schema version is unsupported")
    if payload.get("config_hash") != canonical_config_hash(config):
        raise CheckpointError("checkpoint config hash does not match requested config")
    state = payload.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise CheckpointError("checkpoint lacks model weights")
    # Every rejection above happens before any mutable state is changed.
    model.load_state_dict(state)
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in payload:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    return payload
