"""Read-only temporal nuScenes table adapter."""
from __future__ import annotations
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Sequence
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
from drive_vla_world.geometry.augmentation import update_intrinsics
from drive_vla_world.geometry.transforms import invert_se3

CAMERAS=("CAM_FRONT","CAM_FRONT_LEFT","CAM_FRONT_RIGHT","CAM_BACK","CAM_BACK_LEFT","CAM_BACK_RIGHT")
@dataclass(frozen=True)
class TemporalSample:
    images: torch.Tensor; intrinsics: torch.Tensor; camera_to_ego: torch.Tensor; timestamps: torch.Tensor; instruction: str; ego_to_world: torch.Tensor
    ego_speed: torch.Tensor|None=None; occupancy_targets: torch.Tensor|None=None; occupancy_mask: torch.Tensor|None=None; depth_targets: torch.Tensor|None=None; depth_mask: torch.Tensor|None=None; waypoint_targets: torch.Tensor|None=None; waypoint_mask: torch.Tensor|None=None; collision_targets: torch.Tensor|None=None; instruction_adherence_targets: torch.Tensor|None=None
    scene_token: str=""; sample_token: str=""; content_hash: str=""

def _tables(root: Path, version: str) -> dict:
    out={}
    for name in ("sample","sample_data","calibrated_sensor","ego_pose"):
        path=root/version/f"{name}.json"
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

class NuScenesTemporalDataset:
    def __init__(self,index=None,manifest=None,split: str|None=None,config: ModelConfig=ModelConfig(),*,model_batches: Sequence[ModelBatch]=()):
        if not isinstance(config,ModelConfig): raise ValueError("config must be a ModelConfig")
        self.index,self.manifest,self.split,self.config=index,manifest,split,config; self._batches=tuple(model_batches); self.exclusions={}; self.exclusion_counts={}
        if self._batches: self._anchors=tuple(range(len(self._batches))); return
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
        path=(self.index.root/str(filename)).resolve()
        if not path.is_file(): raise DatasetFileError(f"{token} {label} missing: {path}")
        try: path.relative_to(self.index.root.resolve())
        except ValueError as exc: raise DatasetFileError(f"{token} {label} escapes root: {path}") from exc
        return path
    def __getitem__(self,pos):
        if self._batches:
            v=self._batches[pos]; return TemporalSample(v.cameras.images[0],v.cameras.intrinsics[0],v.cameras.camera_to_ego[0],v.cameras.timestamps[0],v.instruction,v.ego_to_world[0],None if v.ego_speed is None else v.ego_speed[0],None if v.occupancy_targets is None else v.occupancy_targets[0],None if v.occupancy_mask is None else v.occupancy_mask[0],None if v.depth_targets is None else v.depth_targets[0],None if v.depth_mask is None else v.depth_mask[0],None if v.waypoint_targets is None else v.waypoint_targets[0],None if v.waypoint_mask is None else v.waypoint_mask[0],None if v.collision_targets is None else v.collision_targets[0],None if v.instruction_adherence_targets is None else v.instruction_adherence_targets[0])
        anchor=self.t["sample"][self._anchors[pos]]; samples=self.t["sample"]; chain=[anchor]
        while len(chain)<self.config.historical_frames: chain.insert(0,samples[chain[0]["prev"]])
        images=[]; ks=[]; es=[]; ts=[]; poses=[]; depth=[]; dmask=[]
        for row in chain:
            lidar_token=row.get("data",{}).get("LIDAR_TOP")
            lidar_row=self.t["sample_data"].get(lidar_token)
            if not lidar_row: raise DatasetFileError(f"{row['token']} lidar missing sample_data")
            lidar_path=self._file(lidar_row.get("filename"),row['token'],"lidar")
            try:
                lidar=np.fromfile(lidar_path,dtype=np.float32)
                if lidar.size % 5: raise ValueError("bad canonical lidar stride")
            except (OSError, ValueError) as exc: raise DatasetFileError(f"{row['token']} lidar corrupt: {lidar_path}") from exc
            lidar_cal=self.t["calibrated_sensor"].get(lidar_row.get("calibrated_sensor_token"))
            if not lidar_cal: raise CalibrationError(f"{row['token']} lidar missing calibration")
            lidar_to_ego=_pose(lidar_cal,str(lidar_row.get("calibrated_sensor_token")))
            points=torch.from_numpy(lidar.reshape(-1,5)[:,:3].copy())
            lidar_pose_row=self.t["ego_pose"].get(lidar_row.get("ego_pose_token"))
            if not lidar_pose_row: raise CalibrationError(f"{row['token']} lidar missing ego pose")
            lidar_ego_to_world=_pose(lidar_pose_row,str(lidar_row.get("ego_pose_token")))
            pose=None; frame_images=[]; frame_k=[]; frame_e=[]; frame_d=[]; frame_m=[]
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
                camera_to_ego=_pose(cal,str(sd.get("calibrated_sensor_token"))); pose=_pose(pr,str(sd.get("ego_pose_token")))
                h,w=max(1,self.config.image_height//16),max(1,self.config.image_width//16)
                feature_k=update_intrinsics(K,(w/self.config.image_width,h/self.config.image_height),(0.,0.),False)
                lidar_to_camera=invert_se3(camera_to_ego) @ invert_se3(pose) @ lidar_ego_to_world @ lidar_to_ego
                target=project_lidar_depth(points,feature_k,lidar_to_camera,(h,w),self.config.geometry.depth_bins)
                frame_k.append(K); frame_e.append(camera_to_ego); frame_d.append(target.bins); frame_m.append(target.valid)
            images.append(torch.stack(frame_images));ks.append(torch.stack(frame_k));es.append(torch.stack(frame_e));ts.append(float(row["timestamp"])/1e6);poses.append(pose);depth.append(torch.stack(frame_d));dmask.append(torch.stack(frame_m))
        future=[]; cur=anchor
        for _ in range(3): cur=samples[cur["next"]]; future.append(cur)
        wp=future_waypoints([( _pose(self.t['ego_pose'][r['data'] and self.t['sample_data'][r['data'][CAMERAS[0]]]['ego_pose_token']],r['token']),float(r['timestamp'])/1e6) for r in [anchor]+future],0)
        occ=rasterize_map_and_boxes([(str(x[0]),x[1]) for x in anchor.get("map_polygons",[])],[r.get("boxes",[]) for r in [anchor]+future],self.config.geometry)
        instruction=derive_instruction(wp,torch.tensor([0.,0.])).text
        return TemporalSample(torch.stack(images),torch.stack(ks),torch.stack(es),torch.tensor(ts),instruction,torch.stack(poses),torch.tensor([0.]),occ,torch.ones_like(occ,dtype=torch.bool),torch.stack(depth),torch.stack(dmask),wp,torch.ones(6,dtype=torch.bool),torch.tensor(0.),torch.tensor(1.),anchor["scene_token"],anchor["token"])
