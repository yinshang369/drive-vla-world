"""Experiment service: builds workbench responses from bounded artifacts."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from drive_vla_world.artifact_reader import (
    ArtifactNotFoundError,
    bounded_trace,
    experiment_path,
    read_json,
)
from drive_vla_world.settings import WorkbenchSettings

SOURCE_LABELS = {"synthetic": "Synthetic", "nuscenes_mini": "nuScenes-mini"}


def _source_label(payload: Mapping[str, Any]) -> str:
    source = str(payload.get("source", "unknown"))
    label = SOURCE_LABELS.get(source, source)
    if source == "nuscenes_mini" and payload.get("fixture") is True:
        return "fake-native fixture"
    return label


def _run_json(settings: WorkbenchSettings, experiment_id: str, name: str) -> Any:
    directory = experiment_path(settings, experiment_id)
    return read_json(directory / name, max_bytes=settings.max_json_bytes, label=name)


def list_experiments(settings: WorkbenchSettings) -> list[dict[str, Any]]:
    """Every experiment directory that carries a valid bounded config record."""
    root = settings.artifact_root
    if not root.is_dir():
        return []
    experiments = []
    for candidate in sorted(root.iterdir()):
        if not candidate.is_dir():
            continue
        try:
            config_wrapper = read_json(candidate / "config.json", max_bytes=settings.max_json_bytes, label="config.json")
        except (ArtifactNotFoundError, ValueError):
            continue
        config = config_wrapper.get("config", {}) if isinstance(config_wrapper, dict) else {}
        result = {}
        try:
            result = read_json(candidate / "result.json", max_bytes=settings.max_json_bytes, label="result.json")
        except (ArtifactNotFoundError, ValueError):
            pass
        experiments.append({
            "id": candidate.name,
            "source": config.get("source", "unknown"),
            "source_label": _source_label(config),
            "status": result.get("status", "unknown"),
            "created": candidate.name.split("-")[0] if "-" in candidate.name else "",
            "has_evaluation": (candidate / "evaluation.json").is_file(),
            "has_replay": (candidate / "replay" / "index.json").is_file(),
        })
    return experiments


def experiment_detail(settings: WorkbenchSettings, experiment_id: str) -> dict[str, Any]:
    directory = experiment_path(settings, experiment_id)
    config_wrapper = _run_json(settings, experiment_id, "config.json")
    config = config_wrapper.get("config", {}) if isinstance(config_wrapper, dict) else {}
    detail: dict[str, Any] = {
        "id": experiment_id,
        "source": config.get("source", "unknown"),
        "source_label": _source_label(config),
        "model_config": config.get("model_config", {}),
        "seed": config.get("seed"),
        "data_root": config.get("data_root"),
        "has_evaluation": (directory / "evaluation.json").is_file(),
        "has_replay": (directory / "replay" / "index.json").is_file(),
    }
    if config.get("fixture") is True:
        detail["fixture"] = True
    return detail


def experiment_metrics(settings: WorkbenchSettings, experiment_id: str) -> dict[str, Any]:
    return _run_json(settings, experiment_id, "evaluation.json")


def experiment_failures(settings: WorkbenchSettings, experiment_id: str) -> Any:
    return _run_json(settings, experiment_id, "failure_records.json")


def experiment_trace(settings: WorkbenchSettings, experiment_id: str) -> Any:
    trace = _run_json(settings, experiment_id, "trace.json")
    return bounded_trace(trace, max_events=settings.max_trace_events)


def replay_index(settings: WorkbenchSettings, experiment_id: str) -> dict[str, Any]:
    return _run_json(settings, experiment_id, "replay/index.json")


def replay_sample(settings: WorkbenchSettings, experiment_id: str, sample: str) -> dict[str, Any]:
    index = replay_index(settings, experiment_id)
    for entry in index.get("samples", []):
        if entry.get("sample_token") == sample:
            return {"source_label": index.get("source_label", "unknown"), **entry}
    raise ArtifactNotFoundError(f"replay sample {sample} is not indexed")


def ablation_comparisons(settings: WorkbenchSettings, limit: int = 64) -> list[dict[str, Any]]:
    """Every ``ablation_runs.json`` at the root or one level below it."""
    root = settings.artifact_root
    if not root.is_dir():
        return []
    results = []
    candidates = [root] + sorted(path for path in root.iterdir() if path.is_dir())[:limit]
    for base in candidates:
        runs = base / "ablation_runs.json"
        if not runs.is_file():
            continue
        try:
            records = read_json(runs, max_bytes=settings.max_json_bytes, label="ablation_runs.json")
        except (ArtifactNotFoundError, ValueError):
            continue
        if isinstance(records, list) and records:
            results.append({
                "id": base.name if base != root else "artifact-root",
                "records": records,
                "has_report": (base / "ablation_report.md").is_file(),
            })
    return results


def datasets_summary(settings: WorkbenchSettings) -> dict[str, Any]:
    """Group recorded experiments by enforced source label; never mixed."""
    counts: dict[str, int] = {}
    for experiment in list_experiments(settings):
        counts[experiment["source_label"]] = counts.get(experiment["source_label"], 0) + 1
    return {"data_root": str(settings.data_root) if settings.data_root else None, "labels": counts}


def artifact_root_path(settings: WorkbenchSettings) -> Path:
    return settings.artifact_root
