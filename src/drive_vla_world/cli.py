"""Command-line entry points for offline DriveVLA-World workflows."""

from pathlib import Path
import json
import os
import typer

from drive_vla_world.training.smoke import run_smoke
from drive_vla_world.evaluation.ablations import load_ablation_config
from drive_vla_world.evaluation.report import build_report
from drive_vla_world.evaluation.evaluator import Evaluator
from drive_vla_world.data.synthetic import SyntheticDataset, synthetic_model_config
from drive_vla_world.models.network import DriveVLAWorld
from drive_vla_world.evaluation.ablations import apply_ablation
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
    """Execute four bounded, behaviour-changing synthetic experiments."""
    if source not in {"synthetic", "nuscenes_mini"}: raise typer.BadParameter("source must be synthetic or nuscenes_mini")
    output.mkdir(parents=True, exist_ok=True); records=[]; evaluations={}
    real_available = bool(os.environ.get("NUSCENES_ROOT"))
    for name in ("full", "no_temporal", "no_language", "no_world_loss"):
        requested_config=load_ablation_config(name)
        requested_config["data"] = dict(requested_config["data"], source=source)
        if source == "nuscenes_mini":
            record={"name":name,"source":source,"max_steps":max_steps,"config":requested_config,"status":"pending_real_data" if not real_available else "real_dataset_runner_unwired"}
        else:
            run_dir=output/name; run_smoke(run_dir, steps=max_steps, seed=7, ablation=name)
            manifest=json.loads((run_dir/"manifest.json").read_text(encoding="utf-8"))
            model=apply_ablation(DriveVLAWorld(synthetic_model_config(), pretrained_backbone=False, feature_channels=4), name)
            evaluation=Evaluator.from_checkpoint(model, run_dir/"checkpoint.pt", manifest["config"], source="synthetic", split_manifest=run_dir/"manifest.json").evaluate([SyntheticDataset(7, 1)[0]], output_dir=run_dir)
            evaluations[name]=evaluation
            record={"name":name,"source":source,"max_steps":max_steps,"config":manifest["config"],"checkpoint":str(run_dir/"checkpoint.pt"),"metrics":str(run_dir/"evaluation.json"),"status":"completed"}
        records.append(record)
    (output/"ablation_runs.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
    result={"synthetic": next(iter(evaluations.values()))} if source=="synthetic" else {"nuscenes_mini":None}
    (output/"ablation_report.md").write_text(build_report(result, environment={"NUSCENES_ROOT":real_available}),encoding="utf-8")
    typer.echo(f"recorded {len(records)} ablations for {source}")


@app.command()
def evaluate(source: str = typer.Option("synthetic", "--source"), output: Path = typer.Option(Path("eval_results"), "--output")) -> None:
    """Reserve a source-labelled evaluation artifact; real data is never fabricated."""
    output.mkdir(parents=True, exist_ok=True)
    unavailable = source == "nuscenes_mini" and not os.environ.get("NUSCENES_ROOT")
    (output/"evaluation.json").write_text(json.dumps({"source":source,"status":"acceptance_incomplete" if unavailable else "requires_checkpoint_and_dataset"},indent=2),encoding="utf-8")
    typer.echo("acceptance incomplete" if unavailable else "evaluation requires checkpoint and dataset")


if __name__ == "__main__":
    app()
