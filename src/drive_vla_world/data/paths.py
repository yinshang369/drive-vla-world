"""Containment checks for every native nuScenes filesystem read."""

from pathlib import Path

from .errors import DatasetFileError


def resolve_under_root(root: Path, candidate: Path, label: str, *, require_file: bool = False) -> Path:
    """Resolve links/reparse points and reject any path outside ``root``."""
    trusted_root = Path(root).resolve()
    resolved = Path(candidate).resolve()
    try:
        resolved.relative_to(trusted_root)
    except ValueError as exc:
        raise DatasetFileError(f"{label} escapes configured root: {candidate}") from exc
    if require_file and not resolved.is_file():
        raise DatasetFileError(f"missing {label}: {candidate}")
    return resolved
