"""Differentiable, explicitly accounted multi-task training losses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class LossReport:
    total: Tensor
    components: Mapping[str, Tensor]
    weights: Mapping[str, float]
    valid_counts: Mapping[str, int]


def _get(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)


def _zero(reference: Tensor) -> Tensor:
    return reference.sum() * 0.0


def _occupancy_loss(logits: Tensor, targets: Tensor, mask: Tensor | None, decay: float) -> tuple[Tensor, Tensor, Tensor, int]:
    if logits.ndim != 5 or targets.shape != logits.shape[:2] + logits.shape[3:]:
        raise ValueError("occupancy targets must have shape [B,Horizon,Height,Width]")
    valid = (targets >= 0) & (targets < logits.shape[2])
    if mask is not None:
        if mask.shape != targets.shape:
            raise ValueError("occupancy_mask must match occupancy targets")
        valid = valid & mask.to(device=logits.device, dtype=torch.bool)
    current = _zero(logits)
    future = _zero(logits)
    total_weight = 0.0
    for horizon in range(logits.shape[1]):
        mask = valid[:, horizon]
        if not mask.any():
            continue
        selected_logits = logits[:, horizon].permute(0, 2, 3, 1)[mask]
        selected_targets = targets[:, horizon][mask].long()
        ce = F.cross_entropy(selected_logits, selected_targets, reduction="none")
        focal = ((1 - selected_logits.softmax(-1).gather(1, selected_targets[:, None]).squeeze(1)) ** 2 * ce).mean()
        probabilities = logits[:, horizon].softmax(1)
        safe_targets = targets[:, horizon].clamp(0, logits.shape[2] - 1).long()
        one_hot = F.one_hot(safe_targets, logits.shape[2]).permute(0, 3, 1, 2).to(logits.dtype)
        mask_float = mask[:, None].to(logits.dtype)
        intersection = (probabilities * one_hot * mask_float).sum((0, 2, 3))
        dice = 1 - ((2 * intersection + 1e-6) / ((probabilities * mask_float).sum((0, 2, 3)) + (one_hot * mask_float).sum((0, 2, 3)) + 1e-6)).mean()
        value = focal + dice
        weight = decay ** horizon
        total_weight += weight
        if horizon == 0:
            current = value
        else:
            future = future + weight * value
    combined = current if logits.shape[1] == 1 else (current + future) / max(total_weight, 1.0)
    return combined, current, future, int(valid.sum().item())


def compute_losses(output: Any, batch: Any, weights: Mapping[str, float] | None = None) -> LossReport:
    """Compute focal+Dice occupancy, masked depth CE, and Smooth L1 waypoint loss.

    Labels outside categorical ranges are ignored.  The report preserves raw
    components, applied weights, and valid supervision counts for honest logs.
    """
    weights = dict(weights or {})
    occupancy_logits = _get(output, "occupancy_logits")
    depth_logits = _get(output, "depth_logits")
    waypoints = _get(output, "waypoints")
    reference = next(value for value in (occupancy_logits, depth_logits, waypoints) if isinstance(value, Tensor))
    components: dict[str, Tensor] = {}
    counts: dict[str, int] = {}
    applied = {name: float(weights.get(name, 1.0)) for name in ("occupancy", "depth", "waypoints")}
    total = _zero(reference)
    target = _get(batch, "occupancy_targets")
    if isinstance(occupancy_logits, Tensor) and isinstance(target, Tensor):
        loss, current, future, count = _occupancy_loss(occupancy_logits, target.to(occupancy_logits.device), _get(batch, "occupancy_mask"), float(weights.get("future_decay", 1.0)))
        components.update(occupancy=loss, occupancy_current=current, occupancy_future=future)
        counts["occupancy"] = count
        total = total + applied["occupancy"] * loss
    target = _get(batch, "depth_targets")
    if isinstance(depth_logits, Tensor) and isinstance(target, Tensor):
        expected = depth_logits.shape[:3] + depth_logits.shape[4:]
        if target.shape != expected:
            raise ValueError("depth targets must have shape [B,T,Camera,Height,Width]")
        target = target.to(depth_logits.device)
        valid = (target >= 0) & (target < depth_logits.shape[3])
        mask = _get(batch, "depth_mask")
        if mask is not None:
            if mask.shape != target.shape:
                raise ValueError("depth_mask must match depth targets")
            valid = valid & mask.to(device=depth_logits.device, dtype=torch.bool)
        count = int(valid.sum().item())
        flat_logits = depth_logits.permute(0, 1, 2, 4, 5, 3)[valid]
        loss = F.cross_entropy(flat_logits, target[valid].long()) if count else _zero(depth_logits)
        components["depth"], counts["depth"] = loss, count
        total = total + applied["depth"] * loss
    target = _get(batch, "waypoint_targets")
    if isinstance(waypoints, Tensor) and isinstance(target, Tensor):
        if target.shape != waypoints.shape:
            raise ValueError("waypoint targets must match [B,Waypoint,2]")
        target = target.to(waypoints.device)
        valid = torch.isfinite(target).all(-1)
        mask = _get(batch, "waypoint_mask")
        if mask is not None:
            if mask.shape != valid.shape:
                raise ValueError("waypoint_mask must match waypoint targets")
            valid = valid & mask.to(device=waypoints.device, dtype=torch.bool)
        count = int(valid.sum().item())
        loss = F.smooth_l1_loss(waypoints[valid], target[valid]) if count else _zero(waypoints)
        components["waypoints"], counts["waypoints"] = loss, count
        total = total + applied["waypoints"] * loss
    return LossReport(total, components, applied, counts)
