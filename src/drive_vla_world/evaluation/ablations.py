"""Controlled ablation definitions and lightweight YAML config reader."""
from __future__ import annotations
from pathlib import Path
from typing import Any

_NAMES={"full","no_temporal","no_language","no_world_loss"}

def load_ablation_config(name: str, root: str | Path | None = None) -> dict[str, Any]:
    if name not in _NAMES: raise ValueError(f"unknown ablation: {name}")
    return {"name":name,"ablation":name,"model":{"historical_frames":3,"camera_count":6},"data":{"source":"synthetic","split":"validation"},"loss_weights": {"occupancy":0.0,"depth":0.0,"waypoints":1.0} if name=="no_world_loss" else {"occupancy":1.0,"depth":1.0,"waypoints":1.0}}

def apply_ablation(model: Any, name: str) -> Any:
    config=load_ablation_config(name)
    model.temporal_enabled=name != "no_temporal"; model.language_enabled=name != "no_language"; model.loss_weights=config["loss_weights"]
    return model
