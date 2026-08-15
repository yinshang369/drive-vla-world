"""Source-labelled, evidence-preserving evaluation."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass, replace
import hashlib, json, time
from pathlib import Path
from typing import Any, Iterable, Mapping
import torch

from .metrics import compute_metrics


def _get(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _move(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor): return value.to(device)
    if is_dataclass(value): return type(value)(**{key: _move(getattr(value, key), device) for key in value.__dataclass_fields__})
    return value


class Evaluator:
    def __init__(self, model: torch.nn.Module, *, source: str, split_manifest_hash: str, checkpoint_hash: str, device: str | None = None, warmup_steps: int = 1) -> None:
        if source not in {"synthetic", "nuscenes_mini"}: raise ValueError("source must be synthetic or nuscenes_mini")
        self.model, self.source, self.split_manifest_hash, self.checkpoint_hash = model, source, split_manifest_hash, checkpoint_hash
        self.device, self.warmup_steps = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")), max(0, warmup_steps)

    def evaluate(self, data: Iterable[Any], *, output_dir: str | Path | None = None) -> dict[str, Any]:
        self.model.to(self.device).eval(); totals: dict[str, list[float]] = {}; numerators: dict[str, float] = {}; denominators: dict[str, int] = {}; failures=[]; samples=0; latencies=[]
        if self.device.type == "cuda": torch.cuda.reset_peak_memory_stats(self.device)
        with torch.no_grad():
            for index, original in enumerate(data):
                batch = _move(original, self.device); started=time.perf_counter(); output=self.model(batch)
                if index >= self.warmup_steps: latencies.append(time.perf_counter()-started)
                report=compute_metrics(output, batch).metrics; batch_size=int(_get(_get(batch, "cameras", {}), "images", torch.empty(1)).shape[0]) if not isinstance(batch, Mapping) else int(_get(_get(batch,"occupancy_targets"), "shape", [1])[0])
                samples += batch_size
                for name, metric in report.items():
                    numerators[name]=numerators.get(name,0.0)+metric.numerator; denominators[name]=denominators.get(name,0)+metric.denominator
                ade=report.get("ade"); collision=report.get("collision_proxy_rate"); dynamic=[v.value for k,v in report.items() if k.startswith("dynamic_iou/") and v.value is not None]
                scenes=_get(original,"scene_tokens") or tuple(f"{self.source}-scene-{index}" for _ in range(batch_size)); tokens=_get(original,"sample_tokens") or tuple(f"{self.source}-sample-{index}-{i}" for i in range(batch_size))
                for item in range(batch_size): failures.append({"scene_token": scenes[item], "sample_token": tokens[item], "ade": ade.value if ade else None, "collision_proxy": collision.value if collision else None, "dynamic_iou": min(dynamic) if dynamic else None})
        metrics={}
        for name, numerator in numerators.items():
            denominator=denominators[name]; value=None if denominator == 0 else numerator/denominator
            metrics[name]={"value":value,"numerator":numerator,"validity_denominator":denominator,"source":self.source,"split_manifest_hash":self.split_manifest_hash,"checkpoint_hash":self.checkpoint_hash,"sample_count":samples}
        if latencies: metrics["latency_seconds"]={"value":sum(latencies)/len(latencies),"numerator":sum(latencies),"validity_denominator":len(latencies),"source":self.source,"split_manifest_hash":self.split_manifest_hash,"checkpoint_hash":self.checkpoint_hash,"sample_count":samples}
        peak=torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0
        metrics["cuda_peak_memory_bytes"]={"value":float(peak),"numerator":float(peak),"validity_denominator":1,"source":self.source,"split_manifest_hash":self.split_manifest_hash,"checkpoint_hash":self.checkpoint_hash,"sample_count":samples}
        failures.sort(key=lambda f: (-(f["ade"] or 0), -(f["collision_proxy"] or 0), f["dynamic_iou"] if f["dynamic_iou"] is not None else 1))
        result={"source":self.source,"split_manifest_hash":self.split_manifest_hash,"checkpoint_hash":self.checkpoint_hash,"sample_count":samples,"metrics":metrics,"failures":failures[:25]}
        if output_dir:
            path=Path(output_dir); path.mkdir(parents=True, exist_ok=True); (path/"evaluation.json").write_text(json.dumps(result,indent=2),encoding="utf-8"); (path/"failure_records.json").write_text(json.dumps(result["failures"],indent=2),encoding="utf-8")
        return result
