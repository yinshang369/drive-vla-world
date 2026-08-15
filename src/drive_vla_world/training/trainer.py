"""Deterministic reusable training loop with auditable experiment results."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import random
import hashlib
import json
from importlib import metadata
import subprocess
import sys
import time
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import torch

from .artifacts import ArtifactStore, ExperimentRun
from .checkpoints import save_checkpoint
from .losses import compute_losses


@dataclass(frozen=True)
class ExperimentResult:
    status: str
    requested_config: Mapping[str, Any]
    run_dir: str
    metrics: Mapping[str, Any]
    recommendation: str = ""


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _move(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor): return value.to(device)
    if hasattr(value, "__dataclass_fields__"):
        return type(value)(**{key: _move(getattr(value, key), device) for key in value.__dataclass_fields__})
    return value


class Trainer:
    def __init__(self, config: Mapping[str, Any], *, artifact_root: str | Path, model: torch.nn.Module | None = None, train_data: Iterable[Any] | None = None, val_data: Iterable[Any] | None = None, loss_fn: Callable[..., Any] = compute_losses, step: Callable[[], Any] | None = None) -> None:
        self.config, self.model, self.train_data, self.val_data = dict(config), model, train_data, val_data
        self.loss_fn, self.step, self.store = loss_fn, step, ArtifactStore(artifact_root)

    def _seed(self) -> int:
        seed = int(self.config.get("seed", 7)); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        uses_cuda = self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu") != "cpu"
        if uses_cuda:
            workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
            if torch.cuda.is_initialized() and workspace not in {":4096:8", ":16:8"}:
                raise RuntimeError("CUDA was initialized without CUBLAS_WORKSPACE_CONFIG; restart with CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization")
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=False)
            if torch.backends.cudnn.is_available(): torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        return seed

    def _environment(self, seed: int) -> dict[str, Any]:
        cuda = torch.cuda.is_available()
        def version(package: str) -> str:
            try:
                return metadata.version(package)
            except metadata.PackageNotFoundError:
                return "not-installed"
        versions = {package: version(package) for package in ("torch", "torchvision", "numpy", "pydantic", "pydantic-settings", "typer")}
        return {"git_commit": _git_commit(), "python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda, "gpu_name": torch.cuda.get_device_name(0) if cuda else None, "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory if cuda else 0, "seed": seed, "dataset_source": self.config.get("source", "unknown"), "package_versions": versions}

    def fit(self) -> ExperimentResult:
        run = self.store.create(self.config); seed = self._seed(); started = time.perf_counter()
        try:
            if self.step is not None:
                self.step(); metrics: dict[str, Any] = {"steps": 1}
            else:
                metrics = self._fit_model(run)
            metrics.update(self._environment(seed)); metrics["duration_seconds"] = time.perf_counter() - started
            run.write_json("metrics.json", metrics); run.write_json("trace.json", {"events": ["config", "train", "checkpoint", "result"]})
            split = self.config.get("split", self.config.get("fixture", "unspecified"))
            split_hash = hashlib.sha256(json.dumps(split, sort_keys=True, default=str).encode()).hexdigest()
            run.write_json("manifest.json", {"schema_version": 1, "config_hash": run.config_hash, "dataset_source": self.config.get("source", "unknown"), "split_or_fixture": split, "split_hash": split_hash, "environment": self._environment(seed)})
            result = ExperimentResult("completed", self.config, str(run.path), metrics)
        except torch.cuda.OutOfMemoryError as error:
            metrics = {"error": str(error), "oom": True, "requested_profile": self.config}
            recommendation = "Lower image resolution, BEV dimensions, or accumulation workload; the requested profile was preserved."
            run.write_json("metrics.json", metrics); result = ExperimentResult("failed", self.config, str(run.path), metrics, recommendation)
        except KeyboardInterrupt:
            result = ExperimentResult("interrupted", self.config, str(run.path), {}, "Safe interruption checkpoint was requested.")
        run.write_json("result.json", asdict(result)); return result

    def _fit_model(self, run: ExperimentRun) -> dict[str, Any]:
        if self.model is None or self.train_data is None: raise ValueError("model and train_data are required without a step callback")
        device = torch.device(self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu")); self.model.to(device)
        epochs, accumulation = int(self.config.get("epochs", 2)), int(self.config.get("gradient_accumulation_steps", 4))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=float(self.config.get("learning_rate", 1e-3)))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        amp = bool(self.config.get("amp", True)) and device.type == "cuda"
        scaler_factory = getattr(torch.amp, "GradScaler", None)
        scaler = scaler_factory(device.type, enabled=amp) if scaler_factory else torch.cuda.amp.GradScaler(enabled=amp)
        losses: list[float] = []; validation_losses: list[float] = []; components: dict[str, float] = {}; counts: dict[str, int] = {}
        max_steps = int(self.config.get("max_steps", 0))
        if max_steps < 0:
            raise ValueError("max_steps must be non-negative")
        total_steps = 0
        try:
            for epoch in range(epochs):
                freeze = epoch < int(self.config.get("freeze_backbone_epochs", 1))
                for name, parameter in self.model.named_parameters():
                    if "backbone" in name: parameter.requires_grad = not freeze
                self.model.train(); optimizer.zero_grad(set_to_none=True)
                batch_count = 0
                for index, batch in enumerate(self.train_data):
                    if max_steps and total_steps >= max_steps:
                        break
                    batch_count += 1
                    batch = _move(batch, device)
                    with torch.autocast(device_type=device.type, enabled=amp):
                        report = self.loss_fn(self.model(batch), batch, self.config.get("loss_weights")); loss = report.total / accumulation
                    scaler.scale(loss).backward()
                    if (index + 1) % accumulation == 0:
                        scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.config.get("gradient_clip_norm", 1.0))); scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                    losses.append(float(report.total.detach().cpu())); components = {key: float(value.detach().cpu()) for key, value in report.components.items()}; counts = dict(report.valid_counts)
                    total_steps += 1
                if not batch_count:
                    if total_steps == 0:
                        raise ValueError("train_data is empty")
                    break
                if batch_count % accumulation:
                    scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.config.get("gradient_clip_norm", 1.0))); scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if self.val_data is not None and (epoch + 1) % int(self.config.get("evaluation_interval", 1)) == 0:
                    self.model.eval(); values: list[float] = []
                    with torch.no_grad():
                        for batch in self.val_data:
                            batch = _move(batch, device)
                            with torch.autocast(device_type=device.type, enabled=amp):
                                values.append(float(self.loss_fn(self.model(batch), batch, self.config.get("loss_weights")).total.detach().cpu()))
                    if values:
                        validation_losses.append(sum(values) / len(values))
                if max_steps and total_steps >= max_steps:
                    break
        except KeyboardInterrupt:
            save_checkpoint(run.path / "interrupted.pt", self.model, self.config, epoch=epoch, optimizer=optimizer, scheduler=scheduler); raise
        save_checkpoint(run.path / "checkpoint.pt", self.model, self.config, epoch=epochs, optimizer=optimizer, scheduler=scheduler, extra={"loss_components": components, "valid_counts": counts})
        return {"steps": total_steps, "losses": losses, "validation_losses": validation_losses, "loss_components": components, "valid_counts": counts, "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0}
