"""Controlled ablation definitions and lightweight YAML config reader."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import yaml

_NAMES={"full","no_temporal","no_language","no_world_loss"}

def load_ablation_config(name: str, root: str | Path | None = None) -> dict[str, Any]:
    if name not in _NAMES: raise ValueError(f"unknown ablation: {name}")
    base = Path(root) if root is not None else Path(__file__).resolve().parents[3]
    path = base / "configs" / "ablations" / f"{name}.yaml"
    if not path.is_file(): raise FileNotFoundError(path)
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("name") != name or value.get("ablation") != name:
        raise ValueError(f"invalid ablation config: {path}")
    return value

def apply_ablation(model: Any, name: str) -> Any:
    config=load_ablation_config(name)
    model.temporal_enabled=name != "no_temporal"; model.language_enabled=name != "no_language"; model.loss_weights=config["loss_weights"]
    return model
