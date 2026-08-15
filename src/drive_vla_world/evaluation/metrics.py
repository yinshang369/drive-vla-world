"""Numerator/denominator metrics; controller outputs are intentionally excluded."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor


@dataclass(frozen=True)
class MetricValue:
    value: float | None
    numerator: float
    denominator: int


@dataclass(frozen=True)
class MetricReport:
    metrics: Mapping[str, MetricValue]


def _get(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)


def _ratio(numerator: Tensor | float, denominator: Tensor | int | float) -> MetricValue:
    numerator = float(numerator.item() if isinstance(numerator, Tensor) else numerator)
    denominator = int(denominator.item() if isinstance(denominator, Tensor) else denominator)
    return MetricValue(None if denominator == 0 else numerator / denominator, numerator, denominator)


def compute_metrics(output: Any, batch: Any) -> MetricReport:
    """Evaluate learned occupancy and waypoint heads, never controller commands."""
    result: dict[str, MetricValue] = {}
    logits, target = _get(output, "occupancy_logits"), _get(batch, "occupancy_targets")
    if isinstance(logits, Tensor) and isinstance(target, Tensor):
        if target.shape != logits.shape[:2] + logits.shape[3:]:
            raise ValueError("occupancy targets must have shape [B,Horizon,Height,Width]")
        target = target.to(logits.device)
        prediction = logits.argmax(2)
        valid = (target >= 0) & (target < logits.shape[2])
        mask = _get(batch, "occupancy_mask")
        if mask is not None:
            if mask.shape != target.shape:
                raise ValueError("occupancy_mask must match occupancy targets")
            valid = valid & mask.to(device=logits.device, dtype=torch.bool)
        class_values = []
        for cls in range(logits.shape[2]):
            intersection = ((prediction == cls) & (target == cls) & valid).sum()
            union = (((prediction == cls) | (target == cls)) & valid).sum()
            metric = _ratio(intersection, union)
            result[f"occupancy_iou/class_{cls}"] = metric
            if metric.value is not None:
                class_values.append(metric.value)
            for horizon in range(logits.shape[1]):
                horizon_valid = valid[:, horizon]
                timing = "current" if horizon == 0 else f"future_{horizon}"
                result[f"occupancy_iou/{timing}/class_{cls}"] = _ratio(
                    ((prediction[:, horizon] == cls) & (target[:, horizon] == cls) & horizon_valid).sum(),
                    (((prediction[:, horizon] == cls) | (target[:, horizon] == cls)) & horizon_valid).sum(),
                )
        result["occupancy_miou"] = MetricValue(None if not class_values else sum(class_values) / len(class_values), float(sum(class_values)), len(class_values))
        for name, cls in (("vehicle", 1), ("pedestrian", 2)):
            if cls < logits.shape[2]:
                result[f"dynamic_iou/{name}"] = result[f"occupancy_iou/class_{cls}"]
    waypoints, waypoint_targets = _get(output, "waypoints"), _get(batch, "waypoint_targets")
    if isinstance(waypoints, Tensor) and isinstance(waypoint_targets, Tensor):
        if waypoints.shape != waypoint_targets.shape or waypoints.ndim != 3 or waypoints.shape[-1] != 2:
            raise ValueError("waypoint targets must match [B,Waypoint,2]")
        waypoint_targets = waypoint_targets.to(waypoints.device)
        valid = torch.isfinite(waypoint_targets).all(-1)
        mask = _get(batch, "waypoint_mask")
        if mask is not None:
            if mask.shape != valid.shape:
                raise ValueError("waypoint_mask must match waypoint targets")
            valid = valid & mask.to(device=waypoints.device, dtype=torch.bool)
        errors = torch.linalg.vector_norm(waypoints - waypoint_targets, dim=-1)
        result["ade"] = _ratio(errors[valid].sum(), valid.sum())
        if waypoints.shape[1] == 0:
            result["fde"] = MetricValue(None, 0.0, 0)
        else:
            final_valid, final_errors = valid[:, -1], errors[:, -1]
            result["fde"] = _ratio(final_errors[final_valid].sum(), final_valid.sum())
    collisions = _get(batch, "collision_targets")
    collision_predictions = _get(output, "collision_predictions")
    if isinstance(collisions, Tensor) and isinstance(collision_predictions, Tensor):
        if collisions.shape != collision_predictions.shape:
            raise ValueError("collision_targets must match collision_predictions")
        collisions = collisions.to(collision_predictions.device)
        valid = torch.isfinite(collisions)
        result["collision_proxy_rate"] = _ratio(((collision_predictions > 0) & (collisions > 0) & valid).sum(), valid.sum())
    adherence = _get(batch, "instruction_adherence_targets")
    if adherence is None:
        adherence = _get(batch, "instruction_adherence")
    if isinstance(adherence, Tensor):
        valid = adherence >= 0
        result["instruction_adherence_rate"] = _ratio((adherence[valid] > 0).sum(), valid.sum())
    return MetricReport(result)
