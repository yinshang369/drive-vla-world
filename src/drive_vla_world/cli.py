"""Command-line entry points for offline DriveVLA-World workflows."""

from pathlib import Path
import json
import os
import typer

from drive_vla_world.training.smoke import run_smoke
from drive_vla_world.evaluation.ablations import load_ablation_config
from drive_vla_world.evaluation.report import build_report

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
    """Record the four controlled ablation run definitions without inventing real metrics."""
    if source not in {"synthetic", "nuscenes_mini"}: raise typer.BadParameter("source must be synthetic or nuscenes_mini")
    output.mkdir(parents=True, exist_ok=True); records=[]
    real_available = bool(os.environ.get("NUSCENES_ROOT"))
    for name in ("full", "no_temporal", "no_language", "no_world_loss"):
        record={"name":name,"source":source,"max_steps":max_steps,"config":load_ablation_config(name),"status":"pending_real_data" if source=="nuscenes_mini" and not real_available else "recorded"}
        records.append(record)
    (output/"ablation_runs.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
    result={"synthetic":{"sample_count":0,"metrics":{}}} if source=="synthetic" else {"nuscenes_mini":None}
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
