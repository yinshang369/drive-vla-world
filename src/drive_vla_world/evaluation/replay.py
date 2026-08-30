"""Bounded replay-artifact writer for the visual workbench.

Writes ``replay/index.json`` plus per-sample BEV renders and, for fixture
sources, camera snapshots.  Real-data camera files are referenced by their
data-root-relative path and never copied into the artifact tree.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence
import json

import torch
from PIL import Image

MAX_REPLAY_SAMPLES = 16
BEV_SIZE = 240  # rendered PNG edge in pixels

# Deterministic palette per semantic id (drivable, vehicle, pedestrian, void).
_PALETTE = {
    0: (38, 42, 48),      # drivable
    1: (214, 74, 74),     # vehicle
    2: (74, 122, 214),    # pedestrian
    3: (110, 110, 116),   # void/unknown
}

CAMERA_ORDER = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def _render_bev(
    occupancy: torch.Tensor,
    waypoints_predicted: torch.Tensor | None,
    waypoints_target: torch.Tensor | None,
    geometry: Any,
) -> Image.Image:
    height, width = int(occupancy.shape[0]), int(occupancy.shape[1])
    cell = max(1, BEV_SIZE // max(height, width))
    image = Image.new("RGB", (width * cell, height * cell), (18, 20, 24))
    pixels = image.load()
    grid = occupancy.detach().cpu().tolist()
    for row in range(height):
        for column in range(width):
            colour = _PALETTE.get(int(grid[row][column]), _PALETTE[3])
            for dy in range(cell):
                for dx in range(cell):
                    pixels[column * cell + dx, row * cell + dy] = colour
    x_min, _, x_res = geometry.x_bound
    y_min, _, y_res = geometry.y_bound

    def plot(points: torch.Tensor | None, colour: tuple[int, int, int]) -> None:
        if points is None:
            return
        for point in points.detach().cpu().tolist():
            column, row = int((float(point[0]) - x_min) / x_res), int((float(point[1]) - y_min) / y_res)
            if 0 <= column < width and 0 <= row < height:
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        cx, cy = column * cell + cell // 2 + dx, row * cell + cell // 2 + dy
                        if 0 <= cx < image.width and 0 <= cy < image.height:
                            pixels[cx, cy] = colour

    plot(waypoints_target, (96, 220, 112))
    plot(waypoints_predicted, (240, 96, 96))
    return image


def _snapshot_cameras(images: torch.Tensor, sample_dir: Path, root: Path) -> dict[str, str]:
    """Save the current-frame six-camera tensor as bounded PNGs."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    for camera, camera_index in zip(CAMERA_ORDER, range(images.shape[0])):
        image = images[camera_index]
        array = (image.detach().cpu().permute(1, 2, 0).numpy() * 255).clip(0, 255).astype("uint8")
        relative = sample_dir.relative_to(root) / f"{camera}.png"
        Image.fromarray(array).save(root / relative)
        entries[camera] = {"artifact_path": str(relative).replace("\\", "/")}
    return entries


def _camera_entries(batch: Any, index: int, sample_dir: Path, root: Path) -> dict[str, dict[str, str]]:
    paths = getattr(batch, "camera_paths", None)
    item = paths[index] if paths is not None and index < len(paths) else None
    if item:
        return {camera: {"data_path": str(item[camera])} for camera in CAMERA_ORDER if camera in item}
    return _snapshot_cameras(batch.cameras.images[index, -1], sample_dir, root)


def _waypoint_rows(tensor: torch.Tensor | None) -> list[list[float]] | None:
    if tensor is None:
        return None
    return [[round(float(value), 4) for value in row] for row in tensor.detach().cpu().tolist()]


def write_replay_artifacts(
    output_dir: str | Path,
    *,
    source: str,
    config_hash: str,
    batches: Sequence[Any],
    outputs: Sequence[Any],
    reports: Sequence[Mapping[str, Any]],
    horizons: int,
    limit: int,
    geometry: Any,
    instruction_provenance: str,
) -> Path:
    """Persist bounded replay evidence; returns the replay index path."""
    root = Path(output_dir)
    if limit > MAX_REPLAY_SAMPLES:
        raise ValueError(f"replay is bounded to {MAX_REPLAY_SAMPLES} samples per run")
    replay_dir = root / "replay"
    replay_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for entry_index in range(min(limit, len(batches))):
        batch, output, report = batches[entry_index], outputs[entry_index], reports[entry_index]
        # Every entry is already a single-sample slice, so rows are read at 0.
        row = 0
        token = str(_identity(batch, "sample_tokens", row, "sample"))
        scene = str(_identity(batch, "scene_tokens", row, "scene"))
        sample_dir = replay_dir / token
        sample_dir.mkdir(parents=True, exist_ok=True)
        waypoint_target = getattr(batch, "waypoint_targets", None)
        waypoint_target = None if waypoint_target is None else waypoint_target[row]
        predicted = getattr(output, "waypoints", None)
        predicted = None if predicted is None else predicted[row]
        bev_files: dict[str, str] = {}
        occupancy = getattr(batch, "occupancy_targets", None)
        if occupancy is not None:
            for horizon in range(min(horizons, occupancy.shape[1])):
                name = "current" if horizon == 0 else f"future_{horizon}"
                relative = f"replay/{token}/bev_{name}.png"
                _render_bev(
                    occupancy[row, horizon],
                    predicted,
                    waypoint_target,
                    geometry,
                ).save(root / relative)
                bev_files[name] = relative
        entries.append({
            "sample_token": token,
            "scene_token": scene,
            "instruction": str(batch.instruction[row]),
            "instruction_provenance": instruction_provenance,
            "cameras": _camera_entries(batch, row, sample_dir, root),
            "waypoints": {
                "predicted": _waypoint_rows(predicted),
                "target": _waypoint_rows(waypoint_target),
            },
            "bev": bev_files,
            "metrics": {
                name: (metric.value if getattr(metric, "value", None) is not None else None)
                for name, metric in report.items()
            },
        })
    index_payload = {
        "schema_version": 1,
        "source": source,
        # Honest labelling: "real" is a property of the mounted data root, which
        # the workbench displays verbatim; fixture runs record fixture: true.
        "source_label": "Synthetic" if source == "synthetic" else "nuScenes-mini",
        "config_hash": config_hash,
        "instruction_provenance": instruction_provenance,
        "samples": entries,
    }
    index_path = replay_dir / "index.json"
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    return index_path


def _identity(batch: Any, name: str, index: int, fallback: str) -> Any:
    value = getattr(batch, name, None)
    if value is None:
        return f"{fallback}-{index}"
    if isinstance(value, (tuple, list)):
        return value[index]
    return value
