"""Bounded, atomic experiment artifact storage."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping
from uuid import uuid4

from .checkpoints import SCHEMA_VERSION, canonical_config_hash

MAX_JSON_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class ExperimentRun:
    path: Path
    config_hash: str

    def _target(self, name: str) -> Path:
        candidate = (self.path / name).resolve()
        if candidate != self.path.resolve() and self.path.resolve() not in candidate.parents:
            raise ValueError("artifact path must not escape experiment root")
        return candidate

    def write_json(self, name: str, value: Any) -> Path:
        target = self._target(name)
        payload = json.dumps(value, sort_keys=True, indent=2, default=str).encode("utf-8")
        if len(payload) > MAX_JSON_BYTES:
            raise ValueError("artifact JSON exceeds bounded write limit")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("wb", dir=target.parent, delete=False) as handle:
            handle.write(payload)
            handle.flush(); os.fsync(handle.fileno())
            temporary = Path(handle.name)
        os.replace(temporary, target)
        return target


class ArtifactStore:
    """Store runs below an explicit root, defaulting to ``runtime/experiments``."""
    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root if root is not None else Path.cwd() / "runtime" / "experiments").resolve()

    def create(self, config: Mapping[str, Any]) -> ExperimentRun:
        self.root.mkdir(parents=True, exist_ok=True)
        path = (self.root / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}").resolve()
        if self.root not in path.parents:
            raise ValueError("experiment path must remain under configured root")
        path.mkdir()
        run = ExperimentRun(path, canonical_config_hash(config))
        run.write_json("config.json", {"schema_version": SCHEMA_VERSION, "config_hash": run.config_hash, "config": config})
        return run
