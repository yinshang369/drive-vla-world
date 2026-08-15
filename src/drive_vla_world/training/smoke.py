"""Bounded deterministic offline smoke training and replay artifact generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import sys
import subprocess
import tempfile
from typing import Any

import torch

from drive_vla_world.data.synthetic import SyntheticDataset
from drive_vla_world.domain import CameraBatch, ModelBatch
from drive_vla_world.evaluation.metrics import compute_metrics
from drive_vla_world.models.network import DriveVLAWorld
from drive_vla_world.training.losses import compute_losses
from drive_vla_world.training.checkpoints import canonical_config_hash
from drive_vla_world.evaluation.ablations import apply_ablation, load_ablation_config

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


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, check=True, text=True
    )
    return completed.stdout.strip()


def _package_versions() -> dict[str, str]:
    versions = {}
    for package in ("torch", "torchvision", "numpy"):
        versions[package] = metadata.version(package)
    return versions


def _to_device(batch: ModelBatch, device: torch.device) -> ModelBatch:
    cameras = batch.cameras
    moved_cameras = CameraBatch(cameras.images.to(device), cameras.intrinsics.to(device), cameras.camera_to_ego.to(device), cameras.timestamps.to(device))
    values = {name: (value.to(device) if isinstance(value, torch.Tensor) else value) for name, value in batch.__dict__.items() if name != "cameras"}
    return replace(batch, cameras=moved_cameras, **values)


def run_smoke(output_dir: str | Path, steps: int = 12, seed: int = 7, ablation: str = "full") -> SmokeResult:
    """Train the compact production world model and record replayable evidence."""
    if not 1 <= steps <= 12:
        raise ValueError("steps must be between 1 and 12")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # The smoke path is a replay oracle: CPU avoids CUDA grid-sampler kernels
    # whose backward pass is nondeterministic on supported development GPUs.
    device = torch.device("cpu")
    sample = _to_device(SyntheticDataset(seed, 1)[0], device)
    from drive_vla_world.data.synthetic import synthetic_model_config
    model_config = synthetic_model_config()
    optimizer_config = {"name": "Adam", "learning_rate": 1e-3}
    loss_config = dict(load_ablation_config(ablation)["loss_weights"]); loss_config["future_decay"] = 1.0
    config = {"schema_version": SCHEMA_VERSION, "source": "synthetic", "ablation": ablation, "steps": steps, "seed": seed, "device_profile": "gtx-1660-ti-6gb", "model": "DriveVLAWorld", "model_config": asdict(model_config), "feature_channels": 4, "optimizer": optimizer_config, "loss_config": loss_config}
    config_hash = canonical_config_hash(config)
    traces = ["dataset"]
    model = apply_ablation(DriveVLAWorld(model_config, pretrained_backbone=False, feature_channels=4), ablation).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=optimizer_config["learning_rate"])
    first_parameter = next(model.parameters()).detach().clone()
    losses: list[float] = []
    for _ in range(steps):
        traces.append("forward")
        output = model(sample)
        traces.append("loss")
        report = compute_losses(output, sample, loss_config)
        loss = report.total
        losses.append(float(loss.detach().cpu()))
        traces.append("backward")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    traces.append("evaluation")
    with torch.no_grad():
        evaluation = compute_metrics(model(sample), sample)
    serialized_evaluation = {
        name: asdict(metric) for name, metric in evaluation.metrics.items()
    }
    checkpoint = root / "checkpoint.pt"
    traces.append("checkpoint")
    parameter_changed = not torch.equal(first_parameter, next(model.parameters()).detach())
    torch.save({"schema_version": SCHEMA_VERSION, "config_hash": config_hash, "config": config, "model": "DriveVLAWorld", "model_config": asdict(model_config), "feature_channels": 4, "model_state_dict": model.cpu().state_dict(), "optimizer_state_dict": optimizer.state_dict(), "loss_components": list(report.components), "parameter_changed": parameter_changed}, checkpoint)
    metrics = {"schema_version": SCHEMA_VERSION, "source": "synthetic", "initial_loss": losses[0], "final_loss": losses[-1], "losses": losses, "evaluation": serialized_evaluation}
    _atomic_json(root / "metrics.json", metrics)
    traces.append("replay")
    traces.append("result")
    _atomic_json(root / "replay.json", {"schema_version": SCHEMA_VERSION, "source": "synthetic", "sample_content_hash": sample.content_hash, "instruction": sample.instruction, "stages": traces})
    result = SmokeResult(losses[0], losses[-1], steps, seed, str(root))
    _atomic_json(root / "result.json", asdict(result))
    files = ["checkpoint.pt", "metrics.json", "replay.json", "result.json"]
    manifest = {"schema_version": SCHEMA_VERSION, "source": "synthetic", "seed": seed, "config_hash": config_hash,
        "initial_loss": result.initial_loss, "final_loss": result.final_loss,
        "model": "DriveVLAWorld", "loss_components": list(report.components),
        "git_commit": _git_commit(), "optimizer": optimizer_config, "loss_config": loss_config,
        "fixture_identity": {"sample_content_hash": sample.content_hash}, "config": config,
        "package_versions": _package_versions(),
        "deterministic_settings": {"seed": seed, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"], "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark},
        "file_checksums": {name: _checksum(root / name) for name in files},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__, "device": str(device)}, "stages": traces}
    _atomic_json(root / "manifest.json", manifest)
    return result
