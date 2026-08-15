"""Small, read-only nuScenes-mini table index with no devkit dependency."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, Tuple, Union

from .errors import CalibrationError, DatasetFileError, MissingTableError, UnsupportedVersionError


CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
_TABLES = ("scene", "sample", "sample_data", "calibrated_sensor", "ego_pose")


@dataclass(frozen=True)
class CameraFrame:
    channel: str
    sample_data_token: str
    filename: Path
    timestamp: int
    intrinsic: Tuple[Tuple[float, ...], ...]


@dataclass(frozen=True)
class IndexedSample:
    token: str
    scene_token: str
    cameras: Tuple[str, ...]
    frames: Tuple[CameraFrame, ...]
    timestamps: Tuple[int, ...]


@dataclass(frozen=True)
class DatasetIndex:
    root: Path
    version: str
    scene_tokens: Tuple[str, ...]
    samples: Tuple[IndexedSample, ...]


def _read_tables(root: Path, version: str) -> Dict[str, list]:
    if version != "v1.0-mini":
        raise UnsupportedVersionError(f"unsupported nuScenes version: {version}")
    table_dir = _resolve_under_root(root, root / version, "version directory")
    if not table_dir.is_dir():
        raise MissingTableError(f"missing required version directory: {table_dir}")
    tables = {}
    for table in _TABLES:
        path = _resolve_under_root(root, table_dir / f"{table}.json", f"required table {table}")
        if not path.is_file():
            raise MissingTableError(f"missing required table: {table} ({path})")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise MissingTableError(f"invalid required table: {table} ({path})") from exc
        if not isinstance(value, list):
            raise MissingTableError(f"required table must contain a JSON list: {table}")
        tables[table] = value
    sensor_path = _resolve_under_root(root, table_dir / "sensor.json", "optional native table sensor")
    if sensor_path.is_file():
        try:
            sensor_rows = json.loads(sensor_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise MissingTableError(f"invalid required table: sensor ({sensor_path})") from exc
        if not isinstance(sensor_rows, list):
            raise MissingTableError("required table must contain a JSON list: sensor")
        tables["sensor"] = sensor_rows
    return tables


def _resolve_under_root(root: Path, path: Path, label: str) -> Path:
    """Resolve links/reparse points and reject any result outside the trusted root."""
    resolved = path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise DatasetFileError(f"{label} escapes configured root: {path}") from exc
    return resolved


def _by_token(rows: list, table: str) -> Dict[str, dict]:
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise MissingTableError(f"invalid row in {table}: expected JSON object")
        token = row.get("token")
        if not isinstance(token, str) or not token or token in result:
            raise MissingTableError(f"invalid or duplicate token in {table}")
        result[token] = row
    return result


def _finite(values: object) -> bool:
    if isinstance(values, (list, tuple)):
        return all(_finite(value) for value in values)
    return isinstance(values, (int, float)) and math.isfinite(values)


def _det3(matrix: list) -> float:
    return (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )


def _validate_calibration(row: dict, token: str) -> Tuple[Tuple[float, ...], ...]:
    intrinsic = row.get("camera_intrinsic")
    translation, rotation = row.get("translation"), row.get("rotation")
    if not (isinstance(intrinsic, list) and len(intrinsic) == 3 and all(isinstance(r, list) and len(r) == 3 for r in intrinsic)):
        raise CalibrationError(f"calibration {token} has invalid intrinsics")
    if not _finite(intrinsic) or abs(_det3(intrinsic)) < 1e-12:
        raise CalibrationError(f"calibration {token} has non-finite or non-invertible intrinsics")
    if not (isinstance(translation, list) and len(translation) == 3 and isinstance(rotation, list) and len(rotation) == 4 and _finite(translation) and _finite(rotation)):
        raise CalibrationError(f"calibration {token} has non-finite extrinsics")
    if sum(value * value for value in rotation) < 1e-12:
        raise CalibrationError(f"calibration {token} has non-invertible extrinsics")
    return tuple(tuple(float(value) for value in line) for line in intrinsic)


def _safe_file(root: Path, filename: object, channel: str, sample_token: str) -> Path:
    if not isinstance(filename, str) or not filename:
        raise DatasetFileError(f"{channel} for sample {sample_token} has no filename")
    candidate = _resolve_under_root(root, root / filename, f"{channel} for sample {sample_token}")
    if not candidate.is_file():
        raise DatasetFileError(f"missing {channel} file for sample {sample_token}: {filename}")
    return candidate


def build_index(root: Union[str, Path], version: str) -> DatasetIndex:
    """Read and validate just the tables needed for six-camera mini samples."""
    resolved_root = Path(root).resolve()
    tables = _read_tables(resolved_root, version)
    scenes = _by_token(tables["scene"], "scene")
    samples = _by_token(tables["sample"], "sample")
    sample_data = _by_token(tables["sample_data"], "sample_data")
    sensors = _by_token(tables.get("sensor", []), "sensor")
    calibrations = _by_token(tables["calibrated_sensor"], "calibrated_sensor")
    poses = _by_token(tables["ego_pose"], "ego_pose")
    indexed = []
    for sample in samples.values():
        token, scene_token, data = sample.get("token"), sample.get("scene_token"), sample.get("data")
        if not isinstance(token, str) or scene_token not in scenes or not isinstance(data, dict):
            raise MissingTableError("sample references missing scene or camera data")
        frames = []
        for channel in CAMERAS:
            data_token = data.get(channel)
            row = sample_data.get(data_token)
            calibration = calibrations.get(row.get("calibrated_sensor_token")) if row is not None else None
            sensor = sensors.get(calibration.get("sensor_token")) if calibration is not None else None
            actual_channel = sensor.get("channel") if sensor is not None else (row.get("channel") if row is not None else None)
            if row is None or row.get("sample_token") != token or actual_channel != channel:
                raise DatasetFileError(f"missing {channel} sample_data for sample {token}")
            calibration_token, pose_token = row.get("calibrated_sensor_token"), row.get("ego_pose_token")
            if calibration_token not in calibrations or pose_token not in poses:
                raise CalibrationError(f"{channel} for sample {token} references missing calibration or ego pose")
            intrinsic = _validate_calibration(calibrations[calibration_token], str(calibration_token))
            pose = poses[pose_token]
            pose_translation, pose_rotation = pose.get("translation"), pose.get("rotation")
            if not (isinstance(pose_translation, list) and len(pose_translation) == 3 and isinstance(pose_rotation, list) and len(pose_rotation) == 4 and _finite(pose_translation) and _finite(pose_rotation) and sum(value * value for value in pose_rotation) >= 1e-12):
                raise CalibrationError(f"ego pose {pose_token} has invalid or non-invertible extrinsics")
            timestamp = row.get("timestamp")
            if not isinstance(timestamp, int):
                raise DatasetFileError(f"{channel} for sample {token} has invalid timestamp")
            frames.append(CameraFrame(channel, data_token, _safe_file(resolved_root, row.get("filename"), channel, token), timestamp, intrinsic))
        timestamps = tuple(frame.timestamp for frame in frames)
        indexed.append(IndexedSample(token, scene_token, CAMERAS, tuple(frames), timestamps))
    return DatasetIndex(resolved_root, version, tuple(sorted(scenes)), tuple(sorted(indexed, key=lambda item: item.token)))
