"""Shared fake-native nuScenes root builder for CLI-protocol tests.

Every scene uses tiny 16x16 cameras and one lidar point; the geometry is only
required to satisfy the native table/index validation contracts.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
SCENE_COUNT = 10  # mirrors real nuScenes-mini so the fixed split yields train/val/test scenes
BOUNDED_PROFILE = {
    "image_size": [16, 16],
    "bev_shape": [4, 4],
    "bev_resolution": 1.0,
    "depth_bins": 4,
    "gradient_accumulation_steps": 1,
    "amp": False,
    "device": "cpu",
}


def write_native_root(root: Path, scenes: int = SCENE_COUNT, frames: int = 7) -> None:
    version = root / "v1.0-mini"
    version.mkdir(parents=True)
    samples, sample_data, poses, annotations = [], [], [], []
    sensors = [{"token": f"sensor-{camera}", "channel": camera, "modality": "camera"} for camera in CAMERAS]
    sensors.append({"token": "sensor-lidar", "channel": "LIDAR_TOP", "modality": "lidar"})
    calibrations = [
        {"token": f"cal-{camera}", "sensor_token": f"sensor-{camera}", "camera_intrinsic": [[20, 0, 8], [0, 20, 8], [0, 0, 1]], "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]}
        for camera in CAMERAS
    ]
    calibrations.append({"token": "cal-lidar", "sensor_token": "sensor-lidar", "camera_intrinsic": [], "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]})
    for scene in range(scenes):
        scene_token = f"scene-{scene}"
        for frame in range(frames):
            token = f"sample-{scene}-{frame}"
            row = {"token": token, "scene_token": scene_token, "timestamp": frame * 1_000_000, "prev": f"sample-{scene}-{frame - 1}" if frame else "", "next": f"sample-{scene}-{frame + 1}" if frame + 1 < frames else "", "data": {}, "anns": [f"ann-{scene}-{frame}"]}
            for offset, camera in enumerate(CAMERAS):
                filename = f"samples/{camera}/{token}.png"
                path = root / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (16, 16), (frame, offset, scene)).save(path)
                data_token = f"{token}-{camera}"
                sample_data.append({"token": data_token, "sample_token": token, "filename": filename, "timestamp": frame * 1_000_000 + offset, "calibrated_sensor_token": f"cal-{camera}", "ego_pose_token": f"pose-{scene}-{frame}"})
                row["data"][camera] = data_token
            lidar_filename = f"samples/LIDAR_TOP/{token}.bin"
            lidar_path = root / lidar_filename
            lidar_path.parent.mkdir(parents=True, exist_ok=True)
            np.asarray([[0.0, 0.0, 10.0, 1.0, 0.0]], dtype=np.float32).tofile(lidar_path)
            lidar_token = f"{token}-lidar"
            sample_data.append({"token": lidar_token, "sample_token": token, "filename": lidar_filename, "timestamp": frame * 1_000_000, "calibrated_sensor_token": "cal-lidar", "ego_pose_token": f"pose-{scene}-{frame}"})
            row["data"]["LIDAR_TOP"] = lidar_token
            samples.append(row)
            poses.append({"token": f"pose-{scene}-{frame}", "translation": [float(frame), 0, 0], "rotation": [1, 0, 0, 0]})
            annotations.append({"token": f"ann-{scene}-{frame}", "sample_token": token, "instance_token": f"instance-{scene}", "translation": [float(frame) + 1, 0, 0], "size": [1, 2, 1.5], "rotation": [1, 0, 0, 0]})
    tables = {
        "scene": [{"token": f"scene-{scene}", "first_sample_token": f"sample-{scene}-0", "log_token": f"log-{scene}"} for scene in range(scenes)],
        "log": [{"token": f"log-{scene}", "location": "test-location"} for scene in range(scenes)],
        "sample": samples,
        "sample_data": sample_data,
        "sensor": sensors,
        "calibrated_sensor": calibrations,
        "ego_pose": poses,
        "sample_annotation": annotations,
        "instance": [{"token": f"instance-{scene}", "category_token": "category"} for scene in range(scenes)],
        "category": [{"token": "category", "name": "vehicle.car"}],
    }
    for name, rows in tables.items():
        (version / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    maps = root / "maps" / "expansion"
    maps.mkdir(parents=True)
    nodes = [{"token": f"node-{index}", "x": x, "y": y} for index, (x, y) in enumerate(((-2, -2), (10, -2), (10, 2), (-2, 2)))]
    (maps / "test-location.json").write_text(json.dumps({"node": nodes, "polygon": [{"token": "polygon", "exterior_node_tokens": [node["token"] for node in nodes]}], "drivable_area": [{"token": "road", "polygon_tokens": ["polygon"]}]}), encoding="utf-8")
