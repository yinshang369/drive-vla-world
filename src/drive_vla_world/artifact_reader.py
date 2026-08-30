"""Bounded, containment-checked artifact reads for the workbench API."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from drive_vla_world.data.errors import DatasetFileError
from drive_vla_world.data.paths import resolve_under_root
from drive_vla_world.settings import WorkbenchSettings

EXPERIMENT_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class ArtifactNotFoundError(LookupError):
    pass


class ArtifactTooLargeError(ValueError):
    pass


def valid_experiment_id(experiment_id: str) -> str:
    if not isinstance(experiment_id, str) or not EXPERIMENT_ID.fullmatch(experiment_id):
        raise ValueError("experiment id must match ^[a-zA-Z0-9_-]{1,64}$")
    return experiment_id


def experiment_path(settings: WorkbenchSettings, experiment_id: str) -> Path:
    """Resolve an experiment directory strictly beneath the artifact root."""
    valid_experiment_id(experiment_id)
    candidate = resolve_under_root(settings.artifact_root, settings.artifact_root / experiment_id, f"experiment {experiment_id}")
    if not candidate.is_dir():
        raise ArtifactNotFoundError(f"experiment {experiment_id} does not exist")
    return candidate


def read_json(path: Path, *, max_bytes: int, label: str) -> Any:
    resolved = path if path.is_absolute() else Path(path)
    if not resolved.is_file():
        raise ArtifactNotFoundError(f"missing {label}: {resolved.name}")
    size = resolved.stat().st_size
    if size > max_bytes:
        raise ArtifactTooLargeError(f"{label} exceeds the {max_bytes} byte limit")
    try:
        return json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetFileError(f"invalid {label}: {exc}") from exc


def read_image(path: Path, *, max_bytes: int, label: str) -> bytes:
    if not path.is_file():
        raise ArtifactNotFoundError(f"missing {label}: {path.name}")
    if path.stat().st_size > max_bytes:
        raise ArtifactTooLargeError(f"{label} exceeds the {max_bytes} byte image limit")
    payload = path.read_bytes()
    if not payload.startswith(_PNG_MAGIC):
        raise DatasetFileError(f"{label} is not a PNG image")
    return payload


def artifact_image(settings: WorkbenchSettings, experiment_id: str, relative: str) -> bytes:
    """Read a PNG stored inside one experiment's artifact directory."""
    directory = experiment_path(settings, experiment_id)
    if not isinstance(relative, str) or not relative or relative.startswith(("/", "\\")):
        raise ValueError("artifact relative path is required")
    candidate = resolve_under_root(directory, directory / relative, f"artifact {relative}")
    return read_image(candidate, max_bytes=settings.max_image_bytes, label=f"artifact {relative}")


def dataset_image(settings: WorkbenchSettings, relative: str) -> bytes:
    """Read a camera PNG from the configured data root (read-only, bounded)."""
    if settings.data_root is None:
        raise ArtifactNotFoundError("no data root is configured for native camera replay")
    if not isinstance(relative, str) or not relative or relative.startswith(("/", "\\")):
        raise ValueError("dataset relative path is required")
    candidate = resolve_under_root(settings.data_root, settings.data_root / relative, f"dataset image {relative}")
    return read_image(candidate, max_bytes=settings.max_image_bytes, label=f"dataset image {relative}")


def bounded_trace(trace: Any, *, max_events: int) -> Any:
    if not isinstance(trace, dict) or not isinstance(trace.get("events"), list):
        raise DatasetFileError("trace artifact must contain an events list")
    events = trace["events"]
    if len(events) > max_events:
        events = events[:max_events]
        trace = dict(trace)
        trace["events"] = events
        trace["truncated"] = True
    return trace
