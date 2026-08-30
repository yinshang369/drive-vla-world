"""Evidence-preserving metrics derived from model outputs and explicit targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor

from drive_vla_world.semantics import SEMANTIC_IDS
from drive_vla_world.config import GeometryConfig
from drive_vla_world.data.instructions import derive_instruction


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


def _mean_evidence(values: list[MetricValue]) -> MetricValue:
    present = [metric.value for metric in values if metric.value is not None]
    return MetricValue(
        None if not present else float(sum(present) / len(present)),
        float(sum(present)),
        len(present),
    )


def _occupancy_metrics(
    result: dict[str, MetricValue], logits: Tensor, target: Tensor, mask: Tensor | None
) -> tuple[Tensor, Tensor]:
    if target.shape != logits.shape[:2] + logits.shape[3:]:
        raise ValueError("occupancy targets must have shape [B,Horizon,Height,Width]")
    target = target.to(logits.device)
    prediction = logits.argmax(2)
    valid = (target >= 0) & (target < logits.shape[2])
    if mask is not None:
        if mask.shape != target.shape:
            raise ValueError("occupancy_mask must match occupancy targets")
        valid &= mask.to(device=logits.device, dtype=torch.bool)

    aggregate_classes: list[MetricValue] = []
    horizon_classes: list[list[MetricValue]] = [[] for _ in range(logits.shape[1])]
    for cls in range(logits.shape[2]):
        metric = _ratio(
            ((prediction == cls) & (target == cls) & valid).sum(),
            (((prediction == cls) | (target == cls)) & valid).sum(),
        )
        result[f"occupancy_iou/class_{cls}"] = metric
        aggregate_classes.append(metric)
        for horizon in range(logits.shape[1]):
            horizon_valid = valid[:, horizon]
            timing = "current" if horizon == 0 else f"future_{horizon}"
            horizon_metric = _ratio(
                ((prediction[:, horizon] == cls) & (target[:, horizon] == cls) & horizon_valid).sum(),
                (((prediction[:, horizon] == cls) | (target[:, horizon] == cls)) & horizon_valid).sum(),
            )
            result[f"occupancy_iou/{timing}/class_{cls}"] = horizon_metric
            horizon_classes[horizon].append(horizon_metric)

    result["occupancy_miou"] = _mean_evidence(aggregate_classes)
    horizon_mious: list[MetricValue] = []
    for horizon, class_metrics in enumerate(horizon_classes):
        timing = "current" if horizon == 0 else f"future_{horizon}"
        result[f"occupancy_miou/{timing}"] = _mean_evidence(class_metrics)
        horizon_mious.append(result[f"occupancy_miou/{timing}"])
    result["occupancy_miou/future"] = _mean_evidence(horizon_mious[1:])
    for name in ("vehicle", "pedestrian"):
        class_id = SEMANTIC_IDS[name]
        if class_id < logits.shape[2]:
            result[f"dynamic_iou/{name}"] = result[f"occupancy_iou/class_{class_id}"]
    return prediction, valid


def _collision_metric(
    waypoints: Tensor,
    occupancy: Tensor,
    valid_occupancy: Tensor,
    geometry: GeometryConfig,
) -> MetricValue:
    batch, count = waypoints.shape[:2]
    height, width = occupancy.shape[-2:]
    x = torch.floor((waypoints[..., 0] - geometry.x_bound[0]) / geometry.x_bound[2]).long()
    y = torch.floor((waypoints[..., 1] - geometry.y_bound[0]) / geometry.y_bound[2]).long()
    finite = torch.isfinite(waypoints).all(-1)
    inside = finite & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    collisions = 0
    denominator = 0
    for batch_index in range(batch):
        for waypoint_index in range(count):
            if not bool(inside[batch_index, waypoint_index]):
                continue
            horizon = min(waypoint_index, occupancy.shape[1] - 1)
            row, column = int(y[batch_index, waypoint_index]), int(x[batch_index, waypoint_index])
            if not bool(valid_occupancy[batch_index, horizon, row, column]):
                continue
            denominator += 1
            semantic_id = int(occupancy[batch_index, horizon, row, column])
            collisions += semantic_id in (SEMANTIC_IDS["vehicle"], SEMANTIC_IDS["pedestrian"])
    return _ratio(collisions, denominator)


def _instruction_consistency(instruction: Any, waypoints: Tensor, ego_speed: Any) -> MetricValue:
    """Compare the input instruction with the behaviour implied by *predicted* waypoints.

    This is the predicted-trajectory–instruction consistency rate: the same
    rule that generates controlled-language instructions is applied to the
    model's own waypoint prediction.  It is NOT an independent navigation
    success rate and native data never supplies a supervision label for it.
    """
    if not isinstance(instruction, (tuple, list)) or len(instruction) != waypoints.shape[0] or waypoints.shape[1] == 0:
        return MetricValue(None, 0.0, 0)
    speed = ego_speed.to(waypoints.device).reshape(-1) if isinstance(ego_speed, Tensor) else None
    matches = 0
    valid = 0
    for index, token in enumerate(instruction):
        if not torch.isfinite(waypoints[index]).all():
            continue
        current_speed = speed[index] if speed is not None and len(speed) == waypoints.shape[0] and torch.isfinite(speed[index]) else torch.tensor(0.0, device=waypoints.device)
        predicted_speed = torch.linalg.vector_norm(waypoints[index, -1]) / waypoints.shape[1]
        derived = derive_instruction(waypoints[index], torch.stack((current_speed, predicted_speed))).text
        matches += derived == token
        valid += 1
    return _ratio(matches, valid)


def compute_metrics(output: Any, batch: Any, *, geometry: GeometryConfig = GeometryConfig()) -> MetricReport:
    """Evaluate semantic occupancy and waypoint behavior, never copied score labels."""
    result: dict[str, MetricValue] = {}
    logits, target = _get(output, "occupancy_logits"), _get(batch, "occupancy_targets")
    prediction = valid_occupancy = None
    if isinstance(logits, Tensor) and isinstance(target, Tensor):
        prediction, valid_occupancy = _occupancy_metrics(
            result, logits, target, _get(batch, "occupancy_mask")
        )

    waypoints, waypoint_targets = _get(output, "waypoints"), _get(batch, "waypoint_targets")
    if isinstance(waypoints, Tensor) and isinstance(waypoint_targets, Tensor):
        if waypoints.shape != waypoint_targets.shape or waypoints.ndim != 3 or waypoints.shape[-1] != 2:
            raise ValueError("waypoint targets must match [B,Waypoint,2]")
        waypoint_targets = waypoint_targets.to(waypoints.device)
        valid = torch.isfinite(waypoint_targets).all(-1)
        waypoint_mask = _get(batch, "waypoint_mask")
        if waypoint_mask is not None:
            if waypoint_mask.shape != valid.shape:
                raise ValueError("waypoint_mask must match waypoint targets")
            valid &= waypoint_mask.to(device=waypoints.device, dtype=torch.bool)
        errors = torch.linalg.vector_norm(waypoints - waypoint_targets, dim=-1)
        result["ade"] = _ratio(errors[valid].sum(), valid.sum())
        if waypoints.shape[1] == 0:
            result["fde"] = MetricValue(None, 0.0, 0)
        else:
            final_valid = valid[:, -1]
            result["fde"] = _ratio(errors[:, -1][final_valid].sum(), final_valid.sum())

    if isinstance(waypoints, Tensor):
        result["instruction_consistency_rate"] = _instruction_consistency(
            _get(batch, "instruction"), waypoints, _get(batch, "ego_speed")
        )
        if isinstance(prediction, Tensor) and isinstance(valid_occupancy, Tensor):
            predicted_collision = _collision_metric(waypoints, prediction, valid_occupancy, geometry)
            target_collision = _collision_metric(
                waypoints, target.to(waypoints.device), valid_occupancy, geometry
            )
            result["collision_proxy_rate"] = predicted_collision
            result["collision_proxy_rate/predicted"] = predicted_collision
            result["collision_proxy_rate/target"] = target_collision
    return MetricReport(result)
