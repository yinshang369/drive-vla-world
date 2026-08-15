import json
from pathlib import Path

import pytest

from drive_vla_world.data.errors import (
    CalibrationError,
    DatasetFileError,
    MissingTableError,
    UnsupportedVersionError,
)
from drive_vla_world.data.nuscenes_index import build_index


CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def write_fake_nuscenes(root: Path, *, scenes: int = 3) -> None:
    table_dir = root / "v1.0-mini"
    table_dir.mkdir(parents=True)
    sample_data, samples, scene_rows, calibrations, poses = [], [], [], [], []
    for scene_number in range(scenes):
        sample_token = f"sample-{scene_number}"
        data = {}
        for camera_number, camera in enumerate(CAMERAS):
            token = f"data-{scene_number}-{camera}"
            filename = f"samples/{camera}/{token}.jpg"
            image = root / filename
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(b"image")
            sample_data.append({"token": token, "sample_token": sample_token, "channel": camera, "filename": filename, "timestamp": scene_number * 100 + camera_number, "calibrated_sensor_token": f"cal-{camera}", "ego_pose_token": f"pose-{scene_number}-{camera}"})
            data[camera] = token
            poses.append({"token": f"pose-{scene_number}-{camera}", "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]})
        samples.append({"token": sample_token, "scene_token": f"scene-{scene_number}", "data": data, "timestamp": scene_number * 100})
        scene_rows.append({"token": f"scene-{scene_number}", "first_sample_token": sample_token})
    for camera in CAMERAS:
        calibrations.append({"token": f"cal-{camera}", "camera_intrinsic": [[10, 0, 1], [0, 10, 1], [0, 0, 1]], "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]})
    for name, rows in {"scene": scene_rows, "sample": samples, "sample_data": sample_data, "calibrated_sensor": calibrations, "ego_pose": poses}.items():
        (table_dir / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")


def test_build_index_reads_six_camera_samples_with_ordered_timestamps(tmp_path: Path) -> None:
    """Dropping a camera or reordering capture times must reject an unusable training sample."""
    write_fake_nuscenes(tmp_path)
    index = build_index(tmp_path, "v1.0-mini")
    assert len(index.samples) == 3
    assert tuple(index.samples[0].cameras) == CAMERAS
    assert index.samples[0].timestamps == tuple(range(6))
    assert index.samples[0].scene_token == "scene-0"


def test_missing_camera_file_names_camera_and_sample_token(tmp_path: Path) -> None:
    """Treating a missing image as a generic error would hide the actionable repair target."""
    write_fake_nuscenes(tmp_path)
    (tmp_path / "samples" / "CAM_FRONT" / "data-0-CAM_FRONT.jpg").unlink()
    with pytest.raises(DatasetFileError, match=r"CAM_FRONT.*sample-0"):
        build_index(tmp_path, "v1.0-mini")


def test_each_sample_requires_all_six_cameras(tmp_path: Path) -> None:
    """A partial rig changes the model input shape and must not be silently indexed."""
    write_fake_nuscenes(tmp_path)
    path = tmp_path / "v1.0-mini" / "sample.json"
    rows = json.loads(path.read_text())
    del rows[0]["data"]["CAM_BACK"]
    path.write_text(json.dumps(rows))
    with pytest.raises(DatasetFileError, match=r"CAM_BACK.*sample-0"):
        build_index(tmp_path, "v1.0-mini")


@pytest.mark.parametrize("version", ["v1.0-trainval", "mini"])
def test_unsupported_versions_are_rejected_before_reading_tables(tmp_path: Path, version: str) -> None:
    """Accepting another release would silently apply mini-only assumptions to incompatible data."""
    with pytest.raises(UnsupportedVersionError):
        build_index(tmp_path, version)


def test_missing_required_table_is_typed(tmp_path: Path) -> None:
    """A malformed dataset install must identify the required table instead of producing a KeyError."""
    write_fake_nuscenes(tmp_path)
    (tmp_path / "v1.0-mini" / "ego_pose.json").unlink()
    with pytest.raises(MissingTableError, match="ego_pose"):
        build_index(tmp_path, "v1.0-mini")


def test_non_invertible_intrinsics_are_rejected(tmp_path: Path) -> None:
    """A singular camera matrix cannot project labels and must not reach training."""
    write_fake_nuscenes(tmp_path)
    path = tmp_path / "v1.0-mini" / "calibrated_sensor.json"
    rows = json.loads(path.read_text())
    rows[0]["camera_intrinsic"] = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    path.write_text(json.dumps(rows))
    with pytest.raises(CalibrationError, match="cal-CAM_FRONT"):
        build_index(tmp_path, "v1.0-mini")


def test_path_traversal_is_rejected_even_when_target_exists(tmp_path: Path) -> None:
    """Allowing a filename to escape the configured root can make the index read arbitrary files."""
    write_fake_nuscenes(tmp_path)
    outside = tmp_path.parent / "outside.jpg"
    outside.write_bytes(b"outside")
    path = tmp_path / "v1.0-mini" / "sample_data.json"
    rows = json.loads(path.read_text())
    rows[0]["filename"] = "../outside.jpg"
    path.write_text(json.dumps(rows))
    with pytest.raises(DatasetFileError, match="escapes"):
        build_index(tmp_path, "v1.0-mini")


def test_symlink_to_file_outside_root_is_rejected(tmp_path: Path) -> None:
    """Checking only the lexical filename would let an in-root link disclose outside files."""
    write_fake_nuscenes(tmp_path)
    outside = tmp_path.parent / "outside-link-target.jpg"
    outside.write_bytes(b"outside")
    link = tmp_path / "samples" / "CAM_FRONT" / "data-0-CAM_FRONT.jpg"
    link.unlink()
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation is unavailable on this Windows host")
    with pytest.raises(DatasetFileError, match="escapes"):
        build_index(tmp_path, "v1.0-mini")


def test_table_directory_link_escape_is_rejected_before_table_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A linked version directory can redirect all required tables outside the configured root."""
    write_fake_nuscenes(tmp_path)
    original_resolve = Path.resolve

    def resolve_with_escaped_table_dir(path: Path, *args, **kwargs) -> Path:
        if path == tmp_path / "v1.0-mini":
            return tmp_path.parent
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_with_escaped_table_dir)
    with pytest.raises(DatasetFileError, match="version directory.*escapes"):
        build_index(tmp_path, "v1.0-mini")


def test_table_file_link_escape_is_rejected_before_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each table itself must be contained, even if the version directory is safe."""
    write_fake_nuscenes(tmp_path)
    table = tmp_path / "v1.0-mini" / "scene.json"
    original_resolve = Path.resolve

    def resolve_with_escaped_table(path: Path, *args, **kwargs) -> Path:
        if path == table:
            return tmp_path.parent / "outside-scene.json"
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_with_escaped_table)
    with pytest.raises(DatasetFileError, match="required table scene.*escapes"):
        build_index(tmp_path, "v1.0-mini")


@pytest.mark.parametrize("pose", [{"translation": [0, 0], "rotation": [1, 0, 0, 0]}, {"translation": [0, 0, 0], "rotation": [0, 0, 0, 0]}])
def test_malformed_or_zero_ego_pose_is_rejected(tmp_path: Path, pose: dict) -> None:
    """A pose without an invertible rigid transform cannot define ego-frame labels."""
    write_fake_nuscenes(tmp_path)
    path = tmp_path / "v1.0-mini" / "ego_pose.json"
    rows = json.loads(path.read_text())
    rows[0].update(pose)
    path.write_text(json.dumps(rows))
    with pytest.raises(CalibrationError, match="ego pose pose-0-CAM_FRONT"):
        build_index(tmp_path, "v1.0-mini")


def test_non_mapping_table_row_is_a_typed_table_error(tmp_path: Path) -> None:
    """Non-object JSON rows must not leak an AttributeError from internal lookups."""
    write_fake_nuscenes(tmp_path)
    path = tmp_path / "v1.0-mini" / "scene.json"
    rows = json.loads(path.read_text())
    rows[0] = []
    path.write_text(json.dumps(rows))
    with pytest.raises(MissingTableError, match="invalid row in scene"):
        build_index(tmp_path, "v1.0-mini")
