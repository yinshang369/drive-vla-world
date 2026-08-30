"""Bounded workbench settings resolved once per process."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os

MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_TRACE_EVENTS = 2000
MAX_STREAM_STEPS = 12
EXPERIMENT_ID_PATTERN = r"^[a-zA-Z0-9_-]{1,64}$"


@dataclass(frozen=True)
class WorkbenchSettings:
    """Filesystem roots the read-only API may ever touch."""

    artifact_root: Path
    data_root: Path | None = None
    max_json_bytes: int = field(default=MAX_JSON_BYTES)
    max_image_bytes: int = field(default=MAX_IMAGE_BYTES)
    max_trace_events: int = field(default=MAX_TRACE_EVENTS)
    max_stream_steps: int = field(default=MAX_STREAM_STEPS)

    @classmethod
    def from_env(cls) -> "WorkbenchSettings":
        artifact = Path(os.environ.get("DVW_ARTIFACT_ROOT", Path.cwd() / "runtime" / "experiments"))
        data_value = os.environ.get("DVW_DATA_ROOT") or os.environ.get("NUSCENES_ROOT")
        return cls(artifact_root=artifact, data_root=Path(data_value) if data_value else None)
