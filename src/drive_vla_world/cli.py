"""Command-line entry points for offline DriveVLA-World workflows."""

from dataclasses import asdict, replace
from pathlib import Path
import json
import os
import hashlib
import typer
from typing import Optional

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
import yaml

app = typer.Typer()


@app.callback()
def main() -> None:
    """Offline DriveVLA-World commands."""


@app.command()
def smoke(output: Path = typer.Option(..., "--output"), steps: int = typer.Option(12, "--steps"), seed: int = typer.Option(7, "--seed")) -> None:
    """Run the deterministic synthetic smoke path."""
    result = run_smoke(output, steps, seed)
    typer.echo(f"synthetic smoke: initial_loss={result.initial_loss:.6f} final_loss={result.final_loss:.6f}")


def _read_yaml_config(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise typer.BadParameter("config must be an existing YAML file no larger than 1 MiB")
    try:
        value=yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError,yaml.YAMLError) as exc:
        raise typer.BadParameter(f"invalid YAML config: {exc}") from exc
    if not isinstance(value,dict): raise typer.BadParameter("config must contain a YAML mapping")
    return value


def _model_config_from_mapping(value: object) -> ModelConfig:
    if not isinstance(value,dict) or not value: return synthetic_model_config()
    fields=dict(value); geometry=fields.get("geometry")
    if isinstance(geometry,dict): fields["geometry"]=GeometryConfig(**geometry)
    return ModelConfig(**fields)


def _synthetic_training_data(seed: int, count: int) -> tuple[list,dict]:
    dataset=SyntheticDataset(seed,count); batches=[]; eligible=[]
    for index in range(count):
        sample=dataset[index]; scene=f"synthetic-scene-{index}"; token=f"synthetic-sample-{index}"
        sample=replace(sample,scene_tokens=(scene,),sample_tokens=(token,),content_hashes=(sample.content_hash,))
        batches.append(sample); eligible.append({"scene_token":scene,"sample_token":token,"content_hash":sample.content_hash})
    return batches,{"source":"synthetic","eligible_samples":eligible,"exclusions":{},"exclusion_counts":{}}


def _native_training_data(root: Path, config: ModelConfig, seed: int) -> tuple[list,dict]:
    index=build_index(root,"v1.0-mini"); ratios=(1.0,0.0,0.0) if len(index.scene_tokens)<2 else (0.8,0.2,0.0)
    split=split_scenes(index,seed,ratios); dataset=NuScenesTemporalDataset(index,split,"train",config)
    batches=[]; eligible=[]; exclusions=dict(dataset.exclusions); counts=dict(dataset.exclusion_counts)
    for position,token in enumerate(dataset._anchors):
        try: item=dataset[position]
        except (NuScenesIndexError,ValueError,OSError) as exc:
            reason=f"{type(exc).__name__}: {exc}"; exclusions[str(token)]=reason; counts[reason]=counts.get(reason,0)+1; continue
        batches.append(collate_model_batches([item])); eligible.append({"scene_token":item.scene_token,"sample_token":item.sample_token,"content_hash":item.content_hash})
    if not batches: raise NuScenesIndexError("train split has no fully readable eligible samples")
    return batches,{"source":"nuscenes_mini","version":"v1.0-mini","split":"train","seed":seed,"eligible_samples":eligible,"exclusions":exclusions,"exclusion_counts":counts}


@app.command("train")
def train_command(config: Path = typer.Option(...,"--config"), resume: Optional[Path] = typer.Option(None,"--resume")) -> None:
    """Train from a bounded YAML configuration and persist exact eligibility."""
    requested=_read_yaml_config(config); source=str(requested.get("source","synthetic"))
    if source not in {"synthetic","nuscenes_mini"}: raise typer.BadParameter("source must be synthetic or nuscenes_mini")
    output=Path(requested.get("output","runtime/experiments")); seed=int(requested.get("seed",7)); feature_channels=int(requested.get("feature_channels",4))
    if source=="synthetic":
        model_config=synthetic_model_config(); batches,eligible=_synthetic_training_data(seed,int(requested.get("dataset_count",1)))
    else:
        root_value=requested.get("nuscenes_root") or os.environ.get("NUSCENES_ROOT")
        if not root_value:
            output.mkdir(parents=True,exist_ok=True); payload={"source":source,"status":"acceptance_incomplete","reason":"NUSCENES_ROOT is not configured; no metrics were produced"}; (output/"training.json").write_text(json.dumps(payload,indent=2),encoding="utf-8"); typer.echo("acceptance incomplete"); return
        model_config=_native_model_config(); batches,eligible=_native_training_data(Path(root_value),model_config,seed)
    actual=dict(requested); actual.pop("output",None); actual.pop("nuscenes_root",None)
    actual.setdefault("device","cpu")
    actual.update({"source":source,"model_config":asdict(model_config),"feature_channels":feature_channels,"eligible_manifest":eligible})
    if source=="nuscenes_mini": actual["data_root"]=str(Path(root_value).resolve())
    model=DriveVLAWorld(model_config,pretrained_backbone=False,feature_channels=feature_channels)
    result=Trainer(actual,artifact_root=output,model=model,train_data=batches,loss_fn=compute_losses,resume_from=resume).fit()
    if result.status!="completed": raise typer.Exit(code=1)
    typer.echo(f"run_dir={result.run_dir}")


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
    eligible_manifest = {
        "source": "nuscenes_mini",
        "version": "v1.0-mini",
        "split": "train",
        "eligible_samples": [
            {"scene_token": batch.scene_tokens[0], "sample_token": batch.sample_tokens[0], "content_hash": batch.content_hashes[0]}
            for batch in train_batches
        ],
        "exclusions": train_dataset.exclusions,
        "exclusion_counts": train_dataset.exclusion_counts,
    }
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
            "eligible_manifest": eligible_manifest,
        }
        model = apply_ablation(DriveVLAWorld(model_config, pretrained_backbone=False, feature_channels=4), name)
        result = Trainer(actual_config, artifact_root=output/name, model=model, train_data=train_batches, loss_fn=compute_losses).fit()
        if result.status != "completed":
            raise RuntimeError(f"native ablation {name} training ended with {result.status}")
        run_dir = Path(result.run_dir)
        checkpoint = run_dir / "checkpoint.pt"
        evaluation_model = apply_ablation(DriveVLAWorld(model_config, pretrained_backbone=False, feature_channels=4), name)
        evaluation = Evaluator.from_checkpoint(evaluation_model, checkpoint, actual_config, source="nuscenes_mini", split_manifest=run_dir/"eligible_manifest.json", device="cpu").evaluate(eval_batches, output_dir=run_dir)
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
def evaluate(run: Path = typer.Option(..., "--run")) -> None:
    """Reload a complete run and execute source-labelled evaluation."""
    config_path=run/"config.json"; eligible_path=run/"eligible_manifest.json"; checkpoint=run/"checkpoint.pt"
    try:
        wrapper=json.loads(config_path.read_text(encoding="utf-8")); config=wrapper["config"]
        eligible=json.loads(eligible_path.read_text(encoding="utf-8")); source=config["source"]
    except (OSError,ValueError,KeyError,TypeError) as exc:
        raise typer.BadParameter(f"run is missing a valid config/eligible manifest: {exc}") from exc
    native_root=(os.environ.get("NUSCENES_ROOT") or config.get("data_root")) if source=="nuscenes_mini" else None
    if source=="nuscenes_mini" and (not native_root or not Path(native_root).is_dir()):
        payload={"source":"nuscenes_mini","status":"acceptance_incomplete","reason":"NUSCENES_ROOT is not configured; no metrics were produced"}
        (run/"evaluation.json").write_text(json.dumps(payload,indent=2),encoding="utf-8"); typer.echo("acceptance incomplete"); return
    model_config=_model_config_from_mapping(config.get("model_config")); feature_channels=int(config.get("feature_channels",4))
    if source=="synthetic":
        batches,_=_synthetic_training_data(int(config.get("seed",7)),max(1,len(eligible.get("eligible_samples",[]))))
    elif source=="nuscenes_mini":
        root=Path(native_root); all_batches,_=_native_training_data(root,model_config,int(config.get("seed",7)))
        allowed={item["sample_token"] for item in eligible.get("eligible_samples",[]) if isinstance(item,dict) and "sample_token" in item}
        batches=[batch for batch in all_batches if batch.sample_tokens and batch.sample_tokens[0] in allowed]
        if not batches: raise typer.BadParameter("eligible manifest has no samples available from the native root")
    else: raise typer.BadParameter("run source is unsupported")
    model=DriveVLAWorld(model_config,pretrained_backbone=False,feature_channels=feature_channels)
    evaluator=Evaluator.from_checkpoint(model,checkpoint,config,source=source,split_manifest=eligible_path,device=str(config.get("device","cpu")),warmup_steps=int(config.get("evaluation_warmup_steps",0)))
    report=evaluator.evaluate(batches,output_dir=run)
    summary=f"# Evaluation report\n\n- Source: `{source}`\n- Samples: {report['sample_count']}\n- Checkpoint: `{report['checkpoint_hash']}`\n- Eligible manifest: `{report['split_manifest_hash']}`\n- Timing: `{report['timing_protocol']['timer']}` on `{report['timing_protocol']['device']}`\n"
    (run/"evaluation_report.md").write_text(summary,encoding="utf-8")
    typer.echo(f"evaluated source={source} samples={report['sample_count']}")


if __name__ == "__main__":
    app()
