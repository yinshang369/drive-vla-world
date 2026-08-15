"""Command-line entry points for offline DriveVLA-World workflows."""

from dataclasses import asdict
from pathlib import Path
import json
import os
import hashlib
import typer

from drive_vla_world.training.smoke import run_smoke
from drive_vla_world.evaluation.ablations import load_ablation_config
from drive_vla_world.evaluation.report import build_ablation_report, build_report
from drive_vla_world.evaluation.evaluator import Evaluator
from drive_vla_world.data.synthetic import SyntheticDataset, synthetic_model_config
from drive_vla_world.models.network import DriveVLAWorld
from drive_vla_world.evaluation.ablations import apply_ablation
from drive_vla_world.config import GeometryConfig, ModelConfig
from drive_vla_world.data.collate import collate_model_batches
from drive_vla_world.data.errors import NuScenesIndexError
from drive_vla_world.data.nuscenes_dataset import NuScenesTemporalDataset
from drive_vla_world.data.nuscenes_index import build_index
from drive_vla_world.data.splits import split_scenes
from drive_vla_world.training.checkpoints import canonical_config_hash
from drive_vla_world.training.losses import compute_losses
from drive_vla_world.training.trainer import Trainer
import torch

app = typer.Typer()


@app.callback()
def main() -> None:
    """Offline DriveVLA-World commands."""


@app.command()
def smoke(output: Path = typer.Option(..., "--output"), steps: int = typer.Option(12, "--steps"), seed: int = typer.Option(7, "--seed")) -> None:
    """Run the deterministic synthetic smoke path."""
    result = run_smoke(output, steps, seed)
    typer.echo(f"synthetic smoke: initial_loss={result.initial_loss:.6f} final_loss={result.final_loss:.6f}")


@app.command()
def ablate(source: str = typer.Option("synthetic", "--source"), max_steps: int = typer.Option(2, "--max-steps"), output: Path = typer.Option(Path("eval_results"), "--output")) -> None:
    """Execute four bounded, behaviour-changing experiments."""
    if source not in {"synthetic", "nuscenes_mini"}: raise typer.BadParameter("source must be synthetic or nuscenes_mini")
    if max_steps <= 0: raise typer.BadParameter("max-steps must be positive")
    output.mkdir(parents=True, exist_ok=True); records=[]
    real_available = bool(os.environ.get("NUSCENES_ROOT"))
    if source == "nuscenes_mini" and real_available:
        records = _run_native_ablations(Path(os.environ["NUSCENES_ROOT"]), output, max_steps)
    else:
        for name in ("full", "no_temporal", "no_language", "no_world_loss"):
            requested_config=load_ablation_config(name)
            requested_config["data"] = dict(requested_config["data"], source=source)
            if source == "nuscenes_mini":
                records.append({"name":name,"source":source,"max_steps":max_steps,"config":requested_config,"config_hash":canonical_config_hash(requested_config),"status":"pending_real_data","caveats":["NUSCENES_ROOT is not configured; no metrics were produced"]})
                continue
            run_dir=output/name; run_smoke(run_dir, steps=max_steps, seed=7, ablation=name)
            manifest=json.loads((run_dir/"manifest.json").read_text(encoding="utf-8"))
            model=apply_ablation(DriveVLAWorld(synthetic_model_config(), pretrained_backbone=False, feature_channels=4), name)
            evaluation=Evaluator.from_checkpoint(model, run_dir/"checkpoint.pt", manifest["config"], source="synthetic", split_manifest=run_dir/"manifest.json").evaluate([SyntheticDataset(7, 1)[0]], output_dir=run_dir)
            records.append({"name":name,"source":source,"max_steps":max_steps,"config":manifest["config"],"config_hash":manifest["config_hash"],"checkpoint":str(run_dir/"checkpoint.pt"),"checkpoint_hash":evaluation["checkpoint_hash"],"split_manifest_hash":evaluation["split_manifest_hash"],"metrics":str(run_dir/"evaluation.json"),"training_steps":max_steps,"sample_count":evaluation["sample_count"],"status":"completed","caveats":["bounded synthetic integration evidence"]})
    (output/"ablation_runs.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
    (output/"ablation_report.md").write_text(build_ablation_report(records, environment={"NUSCENES_ROOT":real_available}),encoding="utf-8")
    typer.echo(f"recorded {len(records)} ablations for {source}")


def _native_model_config() -> ModelConfig:
    """Use a bounded profile while retaining the native six-camera/temporal path."""
    return ModelConfig(image_height=16, image_width=16, geometry=GeometryConfig((-2, 2, 1), (-2, 2, 1), 4))


def _run_native_ablations(root: Path, output: Path, max_steps: int) -> list[dict]:
    names = ("full", "no_temporal", "no_language", "no_world_loss")
    try:
        index = build_index(root, "v1.0-mini")
        ratios = (1.0, 0.0, 0.0) if len(index.scene_tokens) < 2 else (0.8, 0.2, 0.0)
        split_manifest = split_scenes(index, 17, ratios)
        split_path = output / "split_manifest.json"
        split_path.write_text(split_manifest.to_json(), encoding="utf-8")
        model_config = _native_model_config()
        train_dataset = NuScenesTemporalDataset(index, split_manifest, "train", model_config)
        eval_dataset = NuScenesTemporalDataset(index, split_manifest, "val", model_config)
        if not len(train_dataset):
            raise NuScenesIndexError("train split has no temporally complete samples")
        if not len(eval_dataset):
            eval_dataset = train_dataset
            eval_split = "train"
        else:
            eval_split = "val"
        train_batches = [collate_model_batches([train_dataset[index]]) for index in range(min(len(train_dataset), max_steps))]
        eval_batches = [collate_model_batches([eval_dataset[0]])]
    except NuScenesIndexError as error:
        return [
            {"name": name, "source": "nuscenes_mini", "max_steps": max_steps, "status": "failed_real_data", "reason": f"{type(error).__name__}: {error}", "caveats": ["native data validation failed; no fallback was used"]}
            for name in names
        ]

    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    records = []
    for name in names:
        requested = load_ablation_config(name)
        actual_config = {
            "name": name,
            "ablation": name,
            "source": "nuscenes_mini",
            "model": asdict(model_config),
            "data": {"version": "v1.0-mini", "train_split": "train", "evaluation_split": eval_split, "split_manifest_hash": split_hash},
            "loss_weights": requested["loss_weights"],
            "seed": 7,
            "epochs": max_steps,
            "max_steps": max_steps,
            "gradient_accumulation_steps": 1,
            "freeze_backbone_epochs": 0,
            "amp": False,
            "device": "cpu",
        }
        model = apply_ablation(DriveVLAWorld(model_config, pretrained_backbone=False, feature_channels=4), name)
        result = Trainer(actual_config, artifact_root=output/name, model=model, train_data=train_batches, loss_fn=compute_losses).fit()
        if result.status != "completed":
            raise RuntimeError(f"native ablation {name} training ended with {result.status}")
        run_dir = Path(result.run_dir)
        checkpoint = run_dir / "checkpoint.pt"
        evaluation_model = apply_ablation(DriveVLAWorld(model_config, pretrained_backbone=False, feature_channels=4), name)
        evaluation = Evaluator.from_checkpoint(evaluation_model, checkpoint, actual_config, source="nuscenes_mini", split_manifest=split_path, device="cpu").evaluate(eval_batches, output_dir=run_dir)
        records.append({
            "name": name,
            "source": "nuscenes_mini",
            "max_steps": max_steps,
            "config": actual_config,
            "config_hash": canonical_config_hash(actual_config),
            "checkpoint": str(checkpoint),
            "checkpoint_hash": evaluation["checkpoint_hash"],
            "split_manifest_hash": evaluation["split_manifest_hash"],
            "metrics": str(run_dir/"evaluation.json"),
            "training_steps": result.metrics["steps"],
            "sample_count": evaluation["sample_count"],
            "status": "completed",
            "caveats": [f"bounded native integration evidence; evaluated on {eval_split} split"],
        })
    return records


@app.command()
def evaluate(source: str = typer.Option("synthetic", "--source"), output: Path = typer.Option(Path("eval_results"), "--output")) -> None:
    """Reserve a source-labelled evaluation artifact; real data is never fabricated."""
    output.mkdir(parents=True, exist_ok=True)
    unavailable = source == "nuscenes_mini" and not os.environ.get("NUSCENES_ROOT")
    (output/"evaluation.json").write_text(json.dumps({"source":source,"status":"acceptance_incomplete" if unavailable else "requires_checkpoint_and_dataset"},indent=2),encoding="utf-8")
    typer.echo("acceptance incomplete" if unavailable else "evaluation requires checkpoint and dataset")


if __name__ == "__main__":
    app()
