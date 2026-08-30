"""Source-labelled, evidence-preserving evaluation."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass, replace
import hashlib, json, time
from pathlib import Path
from typing import Any, Iterable, Mapping
import torch

from .metrics import compute_metrics
from drive_vla_world.training.checkpoints import load_checkpoint
from drive_vla_world.config import GeometryConfig


def _get(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _move(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor): return value.to(device)
    if isinstance(value, Mapping): return {key: _move(item, device) for key, item in value.items()}
    if isinstance(value, list): return [_move(item, device) for item in value]
    if isinstance(value, tuple): return tuple(_move(item, device) for item in value)
    if is_dataclass(value): return type(value)(**{key: _move(getattr(value, key), device) for key in value.__dataclass_fields__})
    return value


def _batch_size(batch: Any) -> int:
    cameras = _get(batch, "cameras")
    if cameras is not None and isinstance(_get(cameras, "images"), torch.Tensor): return int(_get(cameras, "images").shape[0])
    for name in ("occupancy_targets", "waypoint_targets", "depth_targets"):
        value = _get(batch, name)
        if isinstance(value, torch.Tensor): return int(value.shape[0])
    return 1


def _sample(value: Any, index: int) -> Any:
    if isinstance(value, torch.Tensor): return value[index:index + 1]
    if isinstance(value, Mapping): return {name: _sample(item, index) for name, item in value.items()}
    if isinstance(value, list): return [_sample(item, index) for item in value]
    if isinstance(value, tuple): return (value[index],) if value and isinstance(value[0], (str, dict)) else tuple(_sample(item, index) for item in value)
    if is_dataclass(value): return type(value)(**{key: _sample(getattr(value, key), index) for key in value.__dataclass_fields__})
    return value


class Evaluator:
    def __init__(self, model: torch.nn.Module, *, source: str, split_manifest_hash: str, checkpoint_hash: str, device: str | None = None, warmup_steps: int = 1) -> None:
        if source not in {"synthetic", "nuscenes_mini"}: raise ValueError("source must be synthetic or nuscenes_mini")
        self.model, self.source, self.split_manifest_hash, self.checkpoint_hash = model, source, split_manifest_hash, checkpoint_hash
        self.device, self.warmup_steps = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")), max(0, warmup_steps)
        self.geometry = getattr(getattr(model, "config", None), "geometry", GeometryConfig())

    @classmethod
    def from_checkpoint(cls, model: torch.nn.Module, checkpoint: str | Path, config: Mapping[str, Any], *, source: str, split_manifest: str | Path, device: str | None = None, warmup_steps: int = 1) -> "Evaluator":
        """Validate weights before evaluation and derive provenance from bytes on disk."""
        checkpoint_path, split_path = Path(checkpoint), Path(split_manifest)
        split_hash=hashlib.sha256(split_path.read_bytes()).hexdigest()
        payload=load_checkpoint(checkpoint_path, model, config)
        if payload.get("manifest_hash") is not None and payload["manifest_hash"] != split_hash:
            raise ValueError("checkpoint eligible manifest hash does not match evaluation manifest")
        return cls(model, source=source, checkpoint_hash=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(), split_manifest_hash=split_hash, device=device, warmup_steps=warmup_steps)

    def _forward_with_timing(self, batch: Any) -> tuple[Any, float]:
        if self.device.type == "cuda": torch.cuda.synchronize(self.device)
        started=time.perf_counter(); output=self.model(batch)
        if self.device.type == "cuda": torch.cuda.synchronize(self.device)
        return output,time.perf_counter()-started

    def evaluate(self, data: Iterable[Any], *, output_dir: str | Path | None = None, extra_provenance: Mapping[str, Any] | None = None, replay_samples: int = 0) -> dict[str, Any]:
        self.model.to(self.device).eval(); numerators: dict[str, float] = {}; denominators: dict[str, int] = {}; failures=[]; samples=0; latencies=[]; batch_sizes=[]
        replay_batches=[]; replay_outputs=[]; replay_reports=[]
        if self.device.type == "cuda": torch.cuda.reset_peak_memory_stats(self.device)
        with torch.no_grad():
            for index, original in enumerate(data):
                batch = _move(original, self.device); output,elapsed=self._forward_with_timing(batch)
                batch_size=_batch_size(batch); batch_sizes.append(batch_size)
                if index >= self.warmup_steps: latencies.append(elapsed)
                report=compute_metrics(output, batch, geometry=self.geometry).metrics
                samples += batch_size
                for name, metric in report.items():
                    numerators[name]=numerators.get(name,0.0)+metric.numerator; denominators[name]=denominators.get(name,0)+metric.denominator
                scenes=_get(original,"scene_tokens") or tuple(f"{self.source}-scene-{index}" for _ in range(batch_size)); tokens=_get(original,"sample_tokens") or tuple(f"{self.source}-sample-{index}-{i}" for i in range(batch_size))
                for item in range(batch_size):
                    single = compute_metrics(_sample(output, item), _sample(batch, item), geometry=self.geometry).metrics
                    ade=single.get("ade"); collision=single.get("collision_proxy_rate"); dynamic=[v.value for k,v in single.items() if k.startswith("dynamic_iou/") and v.value is not None]
                    failures.append({"scene_token": scenes[item], "sample_token": tokens[item], "ade": ade.value if ade else None, "collision_proxy": collision.value if collision else None, "dynamic_iou": min(dynamic) if dynamic else None})
                    if len(replay_batches) < replay_samples:
                        replay_batches.append(_sample(batch, item)); replay_outputs.append(_sample(output, item)); replay_reports.append(single)
        metrics={}
        for name, numerator in numerators.items():
            denominator=denominators[name]; value=None if denominator == 0 else numerator/denominator
            metrics[name]={"value":value,"numerator":numerator,"validity_denominator":denominator,"source":self.source,"split_manifest_hash":self.split_manifest_hash,"checkpoint_hash":self.checkpoint_hash,"sample_count":samples}
        if latencies: metrics["latency_seconds"]={"value":sum(latencies)/len(latencies),"numerator":sum(latencies),"validity_denominator":len(latencies),"source":self.source,"split_manifest_hash":self.split_manifest_hash,"checkpoint_hash":self.checkpoint_hash,"sample_count":samples}
        peak=torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0
        metrics["cuda_peak_memory_bytes"]={"value":float(peak),"numerator":float(peak),"validity_denominator":1,"source":self.source,"split_manifest_hash":self.split_manifest_hash,"checkpoint_hash":self.checkpoint_hash,"sample_count":samples}
        failures.sort(key=lambda f: (-(f["ade"] or 0), -(f["collision_proxy"] or 0), f["dynamic_iou"] if f["dynamic_iou"] is not None else 1))
        timing={"device":str(self.device),"timer":"perf_counter_cuda_synchronized" if self.device.type=="cuda" else "perf_counter","warmup_steps":self.warmup_steps,"batch_sizes":batch_sizes,"measured_batches":len(latencies)}
        result={"source":self.source,"split_manifest_hash":self.split_manifest_hash,"checkpoint_hash":self.checkpoint_hash,"sample_count":samples,"timing_protocol":timing,"metrics":metrics,"failures":failures[:25]}
        if extra_provenance:
            result["provenance"] = dict(extra_provenance)
        if output_dir and replay_samples:
            from drive_vla_world.evaluation.replay import write_replay_artifacts

            occupancy = getattr(replay_batches[0], "occupancy_targets", None) if replay_batches else None
            replay_index = write_replay_artifacts(
                output_dir,
                source=self.source,
                config_hash=self.checkpoint_hash,
                batches=replay_batches,
                outputs=replay_outputs,
                reports=replay_reports,
                horizons=int(occupancy.shape[1]) if occupancy is not None else 1,
                limit=replay_samples,
                geometry=self.geometry,
                instruction_provenance=str((extra_provenance or {}).get("instruction_provenance", "trajectory_heuristic")),
            )
            result["replay_index"] = str(replay_index)
        if output_dir:
            path=Path(output_dir); path.mkdir(parents=True, exist_ok=True); (path/"evaluation.json").write_text(json.dumps(result,indent=2),encoding="utf-8"); (path/"failure_records.json").write_text(json.dumps(result["failures"],indent=2),encoding="utf-8")
        return result
