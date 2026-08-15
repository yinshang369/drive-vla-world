"""Bounded deterministic offline smoke training and replay artifact generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from typing import Any

import torch

from drive_vla_world.data.synthetic import SyntheticDataset

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class SmokeResult:
    initial_loss: float
    final_loss: float
    steps: int
    seed: int
    output_dir: str


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_smoke(output_dir: str | Path, steps: int = 12, seed: int = 7) -> SmokeResult:
    """Train a tiny deterministic multi-target surrogate and record replayable evidence."""
    if not 1 <= steps <= 12:
        raise ValueError("steps must be between 1 and 12")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample = SyntheticDataset(seed, 1)[0]
    config = {"schema_version": SCHEMA_VERSION, "source": "synthetic", "steps": steps, "seed": seed, "device_profile": "gtx-1660-ti-6gb", "surrogate": "multi_target_scalar_v1"}
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    traces = ["dataset"]
    targets = torch.tensor([1.0, 0.25, -0.5], device=device)
    prediction = torch.nn.Parameter(torch.zeros(3, device=device))
    optimizer = torch.optim.SGD([prediction], lr=0.45)
    losses: list[float] = []
    for _ in range(steps):
        traces.append("forward")
        output = prediction
        traces.append("loss")
        loss = torch.mean((output - targets) ** 2)
        losses.append(float(loss.detach().cpu()))
        traces.append("backward")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    checkpoint = root / "checkpoint.pt"
    traces.append("checkpoint")
    torch.save({"schema_version": SCHEMA_VERSION, "config_hash": config_hash, "state_dict": {"prediction": prediction.detach().cpu()}}, checkpoint)
    traces.append("evaluation")
    metrics = {"schema_version": SCHEMA_VERSION, "source": "synthetic", "initial_loss": losses[0], "final_loss": losses[-1], "losses": losses}
    _atomic_json(root / "metrics.json", metrics)
    traces.append("replay")
    _atomic_json(root / "replay.json", {"schema_version": SCHEMA_VERSION, "source": "synthetic", "sample_content_hash": sample.content_hash, "instruction": sample.instruction, "stages": traces})
    result = SmokeResult(losses[0], losses[-1], steps, seed, str(root))
    traces.append("result")
    _atomic_json(root / "result.json", asdict(result))
    files = ["checkpoint.pt", "metrics.json", "replay.json", "result.json"]
    manifest = {"schema_version": SCHEMA_VERSION, "source": "synthetic", "seed": seed, "config_hash": config_hash,
        "initial_loss": result.initial_loss, "final_loss": result.final_loss,
        "file_checksums": {name: _checksum(root / name) for name in files},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__, "device": str(device)}, "stages": traces}
    _atomic_json(root / "manifest.json", manifest)
    return result
