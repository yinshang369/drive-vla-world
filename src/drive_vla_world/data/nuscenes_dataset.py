"""Read-only temporal nuScenes table adapter."""
from __future__ import annotations
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence
import numpy as np
from PIL import Image
import torch
from drive_vla_world.config import ModelConfig
from drive_vla_world.domain import ModelBatch
from drive_vla_world.data.errors import DatasetFileError, CalibrationError, MissingTableError
from drive_vla_world.data.rasterize import rasterize_map_and_boxes
from drive_vla_world.data.targets import future_waypoints
from drive_vla_world.data.instructions import derive_instruction
from drive_vla_world.data.depth import project_lidar_depth
from drive_vla_world.data.paths import resolve_under_root
from drive_vla_world.geometry.augmentation import update_intrinsics
from drive_vla_world.geometry.transforms import invert_se3
from drive_vla_world.semantics import SEMANTIC_IDS

CAMERAS=("CAM_FRONT","CAM_FRONT_LEFT","CAM_FRONT_RIGHT","CAM_BACK","CAM_BACK_LEFT","CAM_BACK_RIGHT")
@dataclass(frozen=True)
class TemporalSample:
    images: torch.Tensor; intrinsics: torch.Tensor; camera_to_ego: torch.Tensor; timestamps: torch.Tensor; instruction: str; ego_to_world: torch.Tensor
    ego_speed: torch.Tensor|None=None; ego_yaw_rate: torch.Tensor|None=None; occupancy_targets: torch.Tensor|None=None; occupancy_mask: torch.Tensor|None=None; depth_targets: torch.Tensor|None=None; depth_mask: torch.Tensor|None=None; waypoint_targets: torch.Tensor|None=None; waypoint_mask: torch.Tensor|None=None; collision_targets: torch.Tensor|None=None; collision_mask: torch.Tensor|None=None; instruction_adherence_targets: torch.Tensor|None=None; instruction_adherence_mask: torch.Tensor|None=None
    scene_token: str=""; sample_token: str=""; content_hash: str=""; instruction_provenance: str=""; current_camera_paths: dict|None=None

def _tables(root: Path, version: str) -> dict:
    out={}
    for name in ("sample","sample_data","calibrated_sensor","ego_pose","sample_annotation","instance","category","scene","log"):
        path=resolve_under_root(root,root/version/f"{name}.json",f"required table {name}",require_file=True)
        try: out[name]={row["token"]:row for row in json.loads(path.read_text())}
        except (OSError, ValueError, KeyError) as exc: raise MissingTableError(f"invalid required table {name}: {path}") from exc
    return out
def _pose(row: dict, token: str) -> torch.Tensor:
    try:
        q=row["rotation"]; t=row["translation"]; w,x,y,z=map(float,q)
        n=(w*w+x*x+y*y+z*z)**.5
        if n==0: raise ValueError
        w,x,y,z=w/n,x/n,y/n,z/n
        R=torch.tensor([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]],dtype=torch.float32)
        result=torch.eye(4); result[:3,:3]=R; result[:3,3]=torch.tensor(t,dtype=torch.float32); return result
    except (KeyError, ValueError, TypeError) as exc: raise CalibrationError(f"invalid pose/calibration {token}") from exc

def _map_tables(root: Path, location: str) -> dict[str, dict]:
    path = resolve_under_root(root, root / "maps" / "expansion" / f"{location}.json", f"map {location}", require_file=True)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {name: {row["token"]: row for row in payload[name]} for name in ("node", "polygon", "drivable_area")}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DatasetFileError(f"map {location} missing or corrupt: {path}") from exc

def _world_xy_to_ego(vertices: Sequence[Sequence[float]], current_ego_to_world: torch.Tensor) -> list[tuple[float, float]]:
    points = torch.tensor(vertices, dtype=torch.float32)
    if points.ndim != 2 or points.shape[1] != 2 or not torch.isfinite(points).all():
        raise ValueError("map polygon nodes must be finite world [x,y] coordinates")
    homogeneous = torch.cat((points, torch.zeros((len(points), 1)), torch.ones((len(points), 1))), dim=1)
    ego = (invert_se3(current_ego_to_world) @ homogeneous.T).T
    return [(float(point[0]), float(point[1])) for point in ego]

def _drivable_polygons(map_tables: dict[str, dict], current_ego_to_world: torch.Tensor) -> list[tuple[str, list[tuple[float, float]]]]:
    result = []
    try:
        for area in map_tables["drivable_area"].values():
            for polygon_token in area["polygon_tokens"]:
                polygon = map_tables["polygon"][polygon_token]
                nodes = [map_tables["node"][token] for token in polygon["exterior_node_tokens"]]
                result.append(("drivable", _world_xy_to_ego([(node["x"], node["y"]) for node in nodes], current_ego_to_world)))
    except (KeyError, TypeError, ValueError) as exc:
        raise DatasetFileError("map node/polygon/drivable_area graph is invalid") from exc
    return result

def _category_semantic(name: object) -> str | None:
    if isinstance(name, str) and name.startswith("vehicle"):
        return "vehicle"
    if isinstance(name, str) and name.startswith("human.pedestrian"):
        return "pedestrian"
    return None

def _boxes_in_current_ego(tables: dict, sample: dict, current_ego_to_world: torch.Tensor) -> list[tuple[str, tuple[float, float, float, float, float]]]:
    world_to_ego = invert_se3(current_ego_to_world)
    boxes = []
    try:
        for annotation_token in sample["anns"]:
            annotation = tables["sample_annotation"][annotation_token]
            instance = tables["instance"][annotation["instance_token"]]
            category = tables["category"][instance["category_token"]]
            semantic = _category_semantic(category["name"])
            if semantic is None:
                continue
            translation = annotation["translation"]
            center_world = torch.tensor([translation[0], translation[1], translation[2], 1.0], dtype=torch.float32)
            center_ego = world_to_ego @ center_world
            box_to_world = _pose(annotation, annotation_token)
            box_to_ego = world_to_ego @ box_to_world
            yaw = math.atan2(float(box_to_ego[1, 0]), float(box_to_ego[0, 0]))
            width, length = map(float, annotation["size"][:2])
            boxes.append((semantic, (float(center_ego[0]), float(center_ego[1]), length, width, yaw)))
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise DatasetFileError(f"sample {sample.get('token')} has invalid native annotations") from exc
    return boxes

def _temporal_content_hash(sample: TemporalSample) -> str:
    digest = hashlib.sha256()
    for name in (
        "images", "intrinsics", "camera_to_ego", "timestamps", "instruction", "ego_to_world", "ego_speed", "ego_yaw_rate",
        "occupancy_targets", "occupancy_mask", "depth_targets", "depth_mask", "waypoint_targets", "waypoint_mask",
        "collision_targets", "collision_mask", "instruction_adherence_targets", "instruction_adherence_mask", "scene_token", "sample_token",
        "instruction_provenance", "current_camera_paths",
    ):
        value: Any = getattr(sample, name)
        digest.update(name.encode("utf-8"))
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            digest.update(str(tensor.dtype).encode("ascii")); digest.update(json.dumps(list(tensor.shape)).encode("ascii")); digest.update(tensor.numpy().tobytes())
        else:
            digest.update(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()

def _lidar_reference(tables: dict, row: dict) -> tuple[torch.Tensor, float, dict]:
    """Return the documented LIDAR_TOP keyframe pose and timestamp in seconds."""
    lidar = tables["sample_data"].get(row.get("data", {}).get("LIDAR_TOP"))
    if lidar is None:
        raise DatasetFileError(f"{row.get('token')} lidar missing sample_data")
    pose_row = tables["ego_pose"].get(lidar.get("ego_pose_token"))
    timestamp = lidar.get("timestamp")
    if pose_row is None or not isinstance(timestamp, int):
        raise CalibrationError(f"{row.get('token')} lidar reference pose/timestamp is invalid")
    return _pose(pose_row, str(lidar.get("ego_pose_token"))), timestamp / 1e6, lidar

def _motion_rates(poses: Sequence[torch.Tensor], timestamps: Sequence[float]) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive interval translation speeds in m/s and signed yaw rates in rad/s."""
    speeds=[]; yaw_rates=[]
    for previous, current, start, end in zip(poses, poses[1:], timestamps, timestamps[1:]):
        delta=end-start
        if delta <= 0: raise CalibrationError("lidar reference timestamps must be strictly increasing")
        speeds.append(torch.linalg.vector_norm(current[:2,3]-previous[:2,3])/delta)
        previous_yaw=torch.atan2(previous[1,0],previous[0,0]); current_yaw=torch.atan2(current[1,0],current[0,0])
        yaw_delta=torch.atan2(torch.sin(current_yaw-previous_yaw),torch.cos(current_yaw-previous_yaw))
        yaw_rates.append(yaw_delta/delta)
    return torch.stack(speeds),torch.stack(yaw_rates)

def _collision_label(waypoints: torch.Tensor, occupancy: torch.Tensor, config: ModelConfig) -> torch.Tensor:
    geometry=config.geometry; collisions=[]
    for index,point in enumerate(waypoints):
        column=math.floor((float(point[0])-geometry.x_bound[0])/geometry.x_bound[2])
        row=math.floor((float(point[1])-geometry.y_bound[0])/geometry.y_bound[2])
        if 0 <= row < occupancy.shape[-2] and 0 <= column < occupancy.shape[-1]:
            semantic=int(occupancy[min(index,occupancy.shape[0]-1),row,column])
            collisions.append(semantic in (SEMANTIC_IDS["vehicle"],SEMANTIC_IDS["pedestrian"]))
    return torch.tensor(float(any(collisions)),dtype=torch.float32)

class NuScenesTemporalDataset:
    def __init__(self,index=None,manifest=None,split: str|None=None,config: ModelConfig=ModelConfig(),*,model_batches: Sequence[ModelBatch]=()):
        if not isinstance(config,ModelConfig): raise ValueError("config must be a ModelConfig")
        self.index,self.manifest,self.split,self.config=index,manifest,split,config; self._batches=tuple(model_batches); self.exclusions={}; self.exclusion_counts={}; self._map_cache={}
        if self._batches:
            self._anchors=tuple((batch_index, row_index) for batch_index,batch in enumerate(self._batches) for row_index in range(batch.cameras.images.shape[0]))
            return
        if index is None or manifest is None or split not in {"train","val","test"}: raise ValueError("index, manifest, and split are required")
        self.t=_tables(index.root,index.version); samples=self.t["sample"]
        self._anchors=[]
        for token,row in samples.items():
            if manifest.sample_splits.get(token)!=split: continue
            hist=[]; cur=row
            for _ in range(config.historical_frames-1):
                prev=cur.get("prev"); cur=samples.get(prev)
                if not cur or cur.get("scene_token")!=row.get("scene_token"): break
                hist.append(cur)
            future=[]; cur=row
            for _ in range(3):
                nxt=cur.get("next"); cur=samples.get(nxt)
                if not cur or cur.get("scene_token")!=row.get("scene_token"): break
                future.append(cur)
            if len(hist)==config.historical_frames-1 and len(future)==3: self._anchors.append(token)
            else:
                reason="insufficient_same_scene_context"; self.exclusions[token]=reason; self.exclusion_counts[reason]=self.exclusion_counts.get(reason,0)+1
    @classmethod
    def from_model_batches(cls,batches: Sequence[ModelBatch],*,config: ModelConfig): return cls(config=config,model_batches=tuple(batches))
    def __len__(self): return len(self._anchors)
    def _file(self, filename, token, label):
        return resolve_under_root(self.index.root,self.index.root/str(filename),f"{token} {label}",require_file=True)
    def __getitem__(self,pos):
        if self._batches:
            batch_index,row_index=self._anchors[pos]; v=self._batches[batch_index]; size=v.cameras.images.shape[0]
            if not isinstance(v.instruction, tuple) or len(v.instruction) != size:
                raise ValueError("batched ModelBatch instruction must contain one value per item")
            instruction=v.instruction[row_index]
            scene_token = v.scene_tokens[row_index] if v.scene_tokens is not None else ""
            sample_token = v.sample_tokens[row_index] if v.sample_tokens is not None else ""
            content_hash = v.content_hashes[row_index] if v.content_hashes is not None else ((v.content_hash or "") if size == 1 else "")
            provenance = v.instruction_provenance[row_index] if v.instruction_provenance is not None else ""
            camera_paths = v.camera_paths[row_index] if v.camera_paths is not None else None
            return TemporalSample(images=v.cameras.images[row_index],intrinsics=v.cameras.intrinsics[row_index],camera_to_ego=v.cameras.camera_to_ego[row_index],timestamps=v.cameras.timestamps[row_index],instruction=instruction,ego_to_world=v.ego_to_world[row_index],ego_speed=None if v.ego_speed is None else v.ego_speed[row_index],ego_yaw_rate=None if v.ego_yaw_rate is None else v.ego_yaw_rate[row_index],occupancy_targets=None if v.occupancy_targets is None else v.occupancy_targets[row_index],occupancy_mask=None if v.occupancy_mask is None else v.occupancy_mask[row_index],depth_targets=None if v.depth_targets is None else v.depth_targets[row_index],depth_mask=None if v.depth_mask is None else v.depth_mask[row_index],waypoint_targets=None if v.waypoint_targets is None else v.waypoint_targets[row_index],waypoint_mask=None if v.waypoint_mask is None else v.waypoint_mask[row_index],collision_targets=None if v.collision_targets is None else v.collision_targets[row_index],collision_mask=None if v.collision_mask is None else v.collision_mask[row_index],instruction_adherence_targets=None if v.instruction_adherence_targets is None else v.instruction_adherence_targets[row_index],instruction_adherence_mask=None if v.instruction_adherence_mask is None else v.instruction_adherence_mask[row_index],scene_token=scene_token,sample_token=sample_token,content_hash=content_hash,instruction_provenance=provenance,current_camera_paths=dict(camera_paths) if camera_paths else None)
        anchor=self.t["sample"][self._anchors[pos]]; samples=self.t["sample"]; chain=[anchor]
        while len(chain)<self.config.historical_frames: chain.insert(0,samples[chain[0]["prev"]])
        images=[]; ks=[]; es=[]; ts=[]; poses=[]; depth=[]; dmask=[]
        for row in chain:
            lidar_ego_to_world, lidar_timestamp, lidar_row = _lidar_reference(self.t,row)
            lidar_path=self._file(lidar_row.get("filename"),row['token'],"lidar")
            try:
                lidar=np.fromfile(lidar_path,dtype=np.float32)
                if lidar.size % 5: raise ValueError("bad canonical lidar stride")
            except (OSError, ValueError) as exc: raise DatasetFileError(f"{row['token']} lidar corrupt: {lidar_path}") from exc
            lidar_cal=self.t["calibrated_sensor"].get(lidar_row.get("calibrated_sensor_token"))
            if not lidar_cal: raise CalibrationError(f"{row['token']} lidar missing calibration")
            lidar_to_ego=_pose(lidar_cal,str(lidar_row.get("calibrated_sensor_token")))
            points=torch.from_numpy(lidar.reshape(-1,5)[:,:3].copy())
            frame_images=[]; frame_k=[]; frame_e=[]; frame_d=[]; frame_m=[]
            for channel in CAMERAS:
                sd=self.t["sample_data"].get(row["data"].get(channel))
                if not sd: raise DatasetFileError(f"{row['token']} {channel} missing sample_data")
                cal=self.t["calibrated_sensor"].get(sd.get("calibrated_sensor_token")); pr=self.t["ego_pose"].get(sd.get("ego_pose_token"))
                if not cal or not pr: raise CalibrationError(f"{row['token']} {channel} missing calibration")
                try:
                    with Image.open(self._file(sd.get("filename"),row['token'],channel)) as opened:
                        original=opened.convert("RGB"); original_width,original_height=original.size
                        im=original.resize((self.config.image_width,self.config.image_height)); frame_images.append(torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/255)
                    K=update_intrinsics(torch.tensor(cal["camera_intrinsic"],dtype=torch.float32),(self.config.image_width/original_width,self.config.image_height/original_height),(0.,0.),False)
                except (OSError, ValueError) as exc: raise DatasetFileError(f"{row['token']} {channel} corrupt image") from exc
                camera_to_sensor_ego=_pose(cal,str(sd.get("calibrated_sensor_token"))); camera_ego_to_world=_pose(pr,str(sd.get("ego_pose_token")))
                camera_to_reference=invert_se3(lidar_ego_to_world) @ camera_ego_to_world @ camera_to_sensor_ego
                h,w=max(1,self.config.image_height//16),max(1,self.config.image_width//16)
                feature_k=update_intrinsics(K,(w/self.config.image_width,h/self.config.image_height),(0.,0.),False)
                lidar_to_camera=invert_se3(camera_to_sensor_ego) @ invert_se3(camera_ego_to_world) @ lidar_ego_to_world @ lidar_to_ego
                target=project_lidar_depth(points,feature_k,lidar_to_camera,(h,w),self.config.geometry)
                frame_k.append(K); frame_e.append(camera_to_reference); frame_d.append(target.bins); frame_m.append(target.valid)
            images.append(torch.stack(frame_images));ks.append(torch.stack(frame_k));es.append(torch.stack(frame_e));ts.append(lidar_timestamp);poses.append(lidar_ego_to_world);depth.append(torch.stack(frame_d));dmask.append(torch.stack(frame_m))
            if row is chain[-1]:
                current_camera_paths={channel:str(self.t["sample_data"][row["data"][channel]].get("filename")) for channel in CAMERAS}
        future=[]; cur=anchor
        for _ in range(3): cur=samples[cur["next"]]; future.append(cur)
        target_rows=[anchor]+future
        references=[_lidar_reference(self.t,row) for row in target_rows]
        target_poses=[reference[0] for reference in references]
        target_timestamps=[reference[1] for reference in references]
        current_ego_to_world=target_poses[0]
        wp=future_waypoints(list(zip(target_poses,target_timestamps)),0)
        try:
            scene=self.t["scene"][anchor["scene_token"]]; log=self.t["log"][scene["log_token"]]; location=log["location"]
        except (KeyError, TypeError) as exc:
            raise DatasetFileError(f"scene {anchor.get('scene_token')} has invalid scene/log location") from exc
        if location not in self._map_cache: self._map_cache[location]=_map_tables(self.index.root,location)
        map_polygons=_drivable_polygons(self._map_cache[location],current_ego_to_world)
        boxes=[_boxes_in_current_ego(self.t,row,current_ego_to_world) for row in target_rows]
        occ=rasterize_map_and_boxes(map_polygons,boxes,self.config.geometry)
        historical_speeds,historical_yaw_rates=_motion_rates(poses,ts)
        future_speeds,_=_motion_rates(target_poses,target_timestamps)
        instruction_speeds=torch.cat((historical_speeds[-1:],future_speeds))
        instruction=derive_instruction(wp,instruction_speeds).text
        collision=_collision_label(wp,occ,self.config)
        # The instruction above was auto-derived from the same waypoints that the
        # label would be checked against, so a self-consistent "adherence" label
        # would be 1 by construction.  Native samples therefore carry a neutral
        # target and an explicitly disabled supervision mask; instruction
        # consistency is only ever measured at evaluation time from *predicted*
        # waypoints (see evaluation.metrics._instruction_consistency).
        adherence=torch.zeros((),dtype=torch.float32)
        adherence_mask=torch.zeros((),dtype=torch.bool)
        sample=TemporalSample(images=torch.stack(images),intrinsics=torch.stack(ks),camera_to_ego=torch.stack(es),timestamps=torch.tensor(ts),instruction=instruction,ego_to_world=torch.stack(poses),ego_speed=historical_speeds[-1],ego_yaw_rate=historical_yaw_rates[-1],occupancy_targets=occ,occupancy_mask=torch.ones_like(occ,dtype=torch.bool),depth_targets=torch.stack(depth),depth_mask=torch.stack(dmask),waypoint_targets=wp,waypoint_mask=torch.ones(6,dtype=torch.bool),collision_targets=collision,collision_mask=torch.tensor(True),instruction_adherence_targets=adherence,instruction_adherence_mask=adherence_mask,scene_token=anchor["scene_token"],sample_token=anchor["token"],instruction_provenance="trajectory_heuristic",current_camera_paths=current_camera_paths)
        return replace(sample,content_hash=_temporal_content_hash(sample))
