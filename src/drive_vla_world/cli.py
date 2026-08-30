"""Command-line entry points for offline DriveVLA-World workflows."""

from dataclasses import asdict, replace
from pathlib import Path
import json
import os
import hashlib
import typer
from typing import Mapping, Optional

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
from drive_vla_world.data.splits import SplitManifest, split_scenes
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


NATIVE_SPLIT_RATIOS = (0.8, 0.1, 0.1)
NATIVE_SPLIT_SEED = 17


def _native_split(index, seed: int):
    """Scene-isolated split with a fixed protocol seed; never sample-level."""
    return split_scenes(index, seed, NATIVE_SPLIT_RATIOS)


def _native_training_data(root: Path, config: ModelConfig, seed: int) -> tuple[list,dict]:
    index=build_index(root,"v1.0-mini")
    split=_native_split(index,seed)
    dataset=NuScenesTemporalDataset(index,split,"train",config)
    batches=[]; eligible=[]; exclusions=dict(dataset.exclusions); counts=dict(dataset.exclusion_counts)
    for position,token in enumerate(dataset._anchors):
        try: item=dataset[position]
        except (NuScenesIndexError,ValueError,OSError) as exc:
            reason=f"{type(exc).__name__}: {exc}"; exclusions[str(token)]=reason; counts[reason]=counts.get(reason,0)+1; continue
        batches.append(collate_model_batches([item])); eligible.append({"scene_token":item.scene_token,"sample_token":item.sample_token,"content_hash":item.content_hash})
    if not batches: raise NuScenesIndexError("train split has no fully readable eligible samples")
    manifest={
        "source":"nuscenes_mini",
        "version":"v1.0-mini",
        "split":"train",
        "seed":seed,
        "split_ratios":list(NATIVE_SPLIT_RATIOS),
        "instruction_provenance":"trajectory_heuristic",
        "split_manifest":split.to_dict(),
        "eligible_samples":eligible,
        "exclusions":exclusions,
        "exclusion_counts":counts,
    }
    return batches,manifest


# Documented OOM downgrade ladder for the 6 GB profile; each step shrinks
# image resolution, BEV extent (with fixed 0.5 m cells), and keeps depth bins.
OOM_LADDER = (
    {"image_size": [256, 448], "bev_shape": [100, 100]},
    {"image_size": [192, 320], "bev_shape": [80, 80]},
    {"image_size": [128, 224], "bev_shape": [64, 64]},
)


def _ladder_index(requested: Mapping) -> int:
    """Position of the requested profile on the ladder, or 0 when unlisted."""
    size = requested.get("image_size")
    for index, profile in enumerate(OOM_LADDER):
        if list(size or ()) == list(profile["image_size"]):
            return index
    return 0


def _resolved_device(requested: Mapping) -> str:
    value = requested.get("device")
    if value is not None:
        if not isinstance(value, str) or value not in {"cpu", "cuda"}:
            raise typer.BadParameter("device must be cpu or cuda")
        return value
    return "cuda" if torch.cuda.is_available() else "cpu"


def _train_attempt(requested: dict, model_config: ModelConfig, output: Path, resume: Optional[Path], attempt_note: Mapping) -> object:
    source = requested.get("source")
    seed = int(requested.get("seed", 17))
    if source == "nuscenes_mini":
        root_value = requested.get("nuscenes_root") or os.environ.get("NUSCENES_ROOT")
        if not root_value:
            raise typer.BadParameter("nuscenes_root or NUSCENES_ROOT is required for nuscenes_mini runs")
        batches, eligible = _native_training_data(Path(root_value), model_config, seed)
        eligible = dict(eligible)
        eligible.update(attempt_note)
    else:
        batches, eligible = _synthetic_training_data(seed, int(requested.get("dataset_count", 1)))
    actual = dict(requested)
    actual.pop("output", None)
    actual.pop("nuscenes_root", None)
    actual["seed"] = seed
    actual["device"] = _resolved_device(requested)
    actual.update({"source": source, "model_config": asdict(model_config), "feature_channels": int(requested.get("feature_channels", 4)), "eligible_manifest": eligible})
    actual.update(attempt_note)
    if source == "nuscenes_mini":
        actual["data_root"] = str(Path(requested.get("nuscenes_root") or os.environ.get("NUSCENES_ROOT")).resolve())
    model = DriveVLAWorld(model_config, pretrained_backbone=False, feature_channels=int(requested.get("feature_channels", 4)))
    return Trainer(actual, artifact_root=output, model=model, train_data=batches, loss_fn=compute_losses, resume_from=resume).fit()


@app.command("train")
def train_command(config: Path = typer.Option(..., "--config"), resume: Optional[Path] = typer.Option(None, "--resume")) -> None:
    """Train from a bounded YAML configuration and persist exact eligibility."""
    requested = _read_yaml_config(config)
    source = str(requested.get("source", "synthetic"))
    if source not in {"synthetic", "nuscenes_mini"}: raise typer.BadParameter("source must be synthetic or nuscenes_mini")
    output = Path(requested.get("output", "runtime/experiments"))
    if source == "nuscenes_mini" and not (requested.get("nuscenes_root") or os.environ.get("NUSCENES_ROOT")):
        output.mkdir(parents=True, exist_ok=True)
        payload = {"source": source, "status": "acceptance_incomplete", "reason": "NUSCENES_ROOT is not configured; no metrics were produced"}
        (output / "training.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        typer.echo("acceptance incomplete"); return
    # OOM ladder: attempt the requested profile first, then documented smaller
    # profiles in fixed order; every adjustment is persisted as evidence.
    attempts = []
    ladder = OOM_LADDER if source == "nuscenes_mini" else OOM_LADDER[:1]
    start = _ladder_index(requested)
    result = None
    run_dir = None
    for position in range(start, len(ladder)):
        step = ladder[position]
        attempt_note = {} if position == start else {"profile_downgrade": {"from_index": start, "to_index": position, "image_size": step["image_size"], "bev_shape": step["bev_shape"], "reason": "previous attempt reported cuda OOM"}}
        if source == "nuscenes_mini":
            model_config = _model_config_from_request({**requested, **({} if position == start else step)})
        else:
            model_config = synthetic_model_config()
        result = _train_attempt(requested, model_config, output, resume, attempt_note)
        run_dir = Path(result.run_dir)
        attempts.append({"attempt": len(attempts), "image_size": (model_config.image_height, model_config.image_width), "bev_shape": model_config.geometry.bev_shape, "depth_bins": model_config.geometry.depth_bins, "status": result.status, "run_dir": str(run_dir), "oom": bool(result.metrics.get("oom")) if result.status == "failed" else False})
        if result.status != "failed" or not attempts[-1]["oom"] or position == len(ladder) - 1:
            break
    if len(attempts) > 1 or attempts[0]["oom"]:
        (output / "oom_ladder.json").write_text(json.dumps({"source": source, "attempts": attempts}, indent=2), encoding="utf-8")
    if result.status != "completed": raise typer.Exit(code=1)
    typer.echo(f"run_dir={run_dir}")


@app.command()
def ablate(source: str = typer.Option("synthetic", "--source"), max_steps: int = typer.Option(2, "--max-steps"), output: Path = typer.Option(Path("eval_results"), "--output"), config: Optional[Path] = typer.Option(None, "--config")) -> None:
    """Execute four bounded, behaviour-changing experiments."""
    if source not in {"synthetic", "nuscenes_mini"}: raise typer.BadParameter("source must be synthetic or nuscenes_mini")
    if max_steps <= 0: raise typer.BadParameter("max-steps must be positive")
    requested = _read_yaml_config(config) if config is not None else {}
    output.mkdir(parents=True, exist_ok=True); records=[]
    real_available = bool(os.environ.get("NUSCENES_ROOT"))
    if source == "nuscenes_mini" and real_available:
        records = _run_native_ablations(Path(os.environ["NUSCENES_ROOT"]), output, max_steps, requested)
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


def _model_config_from_request(requested: Mapping) -> ModelConfig:
    """Build the model profile from YAML keys; absent keys fall back to the
    documented GTX 1660 Ti plan profile (256x448 / BEV 100x100 / 16 depth bins).

    YAML always controls resolution, BEV extent, depth buckets, device, AMP,
    and training steps for native runs; there is no hidden native default.
    """
    if not isinstance(requested, Mapping): raise typer.BadParameter("config mapping is required")
    def _pair(key: str, default: list[int]) -> list[int]:
        value=requested.get(key)
        if value is None: return list(default)
        if not isinstance(value,(list,tuple)) or len(value)!=2 or not all(isinstance(item,int) and item>0 for item in value):
            raise typer.BadParameter(f"{key} must be a pair of positive integers")
        return list(value)
    image_size=_pair("image_size",[256,448]); bev=_pair("bev_shape",[100,100])
    resolution=requested.get("bev_resolution",0.5)
    if not isinstance(resolution,(int,float)) or resolution<=0: raise typer.BadParameter("bev_resolution must be a positive number")
    depth_bound=requested.get("depth_bound",[0.0,80.0])
    if not isinstance(depth_bound,(list,tuple)) or len(depth_bound)!=2 or not all(isinstance(item,(int,float)) for item in depth_bound) or depth_bound[1]<=depth_bound[0]:
        raise typer.BadParameter("depth_bound must be increasing [near, far] metre bounds")
    geometry=GeometryConfig(
        x_bound=(-bev[1]*resolution/2,bev[1]*resolution/2,float(resolution)),
        y_bound=(-bev[0]*resolution/2,bev[0]*resolution/2,float(resolution)),
        depth_bins=int(requested.get("depth_bins",16)),
        depth_bound=(float(depth_bound[0]),float(depth_bound[1])),
    )
    historical_frames=int(requested.get("historical_frames",3))
    if historical_frames<2: raise typer.BadParameter("historical_frames must be at least 2")
    return ModelConfig(historical_frames=historical_frames,image_height=image_size[0],image_width=image_size[1],geometry=geometry)


def _run_native_ablations(root: Path, output: Path, max_steps: int, requested: Mapping) -> list[dict]:
    names = ("full", "no_temporal", "no_language", "no_world_loss")
    try:
        index = build_index(root, "v1.0-mini")
        seed = int(requested.get("seed", NATIVE_SPLIT_SEED))
        split_manifest = _native_split(index, seed)
        split_path = output / "split_manifest.json"
        split_path.write_text(split_manifest.to_json(), encoding="utf-8")
        model_config = _model_config_from_request(requested)
        train_dataset = NuScenesTemporalDataset(index, split_manifest, "train", model_config)
        eval_dataset = NuScenesTemporalDataset(index, split_manifest, "val", model_config)
        if not len(train_dataset):
            raise NuScenesIndexError("train split has no temporally complete samples")
        if not len(eval_dataset):
            # Scene isolation left no validation scene.  Final metrics must never
            # be computed on training samples, so the honest outcome is an
            # acceptance-incomplete record instead of a train-set fallback.
            return [
                {
                    "name": name,
                    "source": "nuscenes_mini",
                    "max_steps": max_steps,
                    "status": "acceptance_incomplete",
                    "reason": "scene isolation left no val split; evaluation on training samples is forbidden",
                    "split_manifest_hash": hashlib.sha256(split_path.read_bytes()).hexdigest(),
                    "caveats": ["no metrics were produced; provide more scenes or adjust nothing - the split protocol is fixed"],
                }
                for name in names
            ]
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
        "seed": seed,
        "split_ratios": list(NATIVE_SPLIT_RATIOS),
        "instruction_provenance": "trajectory_heuristic",
        "split_manifest": split_manifest.to_dict(),
        "eligible_samples": [
            {"scene_token": batch.scene_tokens[0], "sample_token": batch.sample_tokens[0], "content_hash": batch.content_hashes[0]}
            for batch in train_batches
        ],
        "exclusions": train_dataset.exclusions,
        "exclusion_counts": train_dataset.exclusion_counts,
    }
    records = []
    for name in names:
        requested_ablation = load_ablation_config(name)
        actual_config = {
            "name": name,
            "ablation": name,
            "source": "nuscenes_mini",
            "model": asdict(model_config),
            "data": {"version": "v1.0-mini", "train_split": "train", "evaluation_split": eval_split, "split_manifest_hash": split_hash},
            "loss_weights": requested_ablation["loss_weights"],
            "seed": seed,
            "epochs": max_steps,
            "max_steps": max_steps,
            "gradient_accumulation_steps": int(requested.get("gradient_accumulation_steps", 1)),
            "freeze_backbone_epochs": int(requested.get("freeze_backbone_epochs", 0)),
            "amp": bool(requested.get("amp", False)) and _resolved_device(requested) == "cuda",
            "device": _resolved_device(requested),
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
def evaluate(run: Path = typer.Option(..., "--run"), split: str = typer.Option("val", "--split"), replay_samples: int = typer.Option(4, "--replay-samples")) -> None:
    """Reload a complete run and execute source-labelled evaluation."""
    if split not in {"val", "test"}: raise typer.BadParameter("split must be val or test; final metrics never reuse training samples")
    if replay_samples < 0: raise typer.BadParameter("replay-samples must be non-negative")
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
        extra_provenance={"evaluation_split":"synthetic-fixture","instruction_provenance":"fixture_authored"}
    elif source=="nuscenes_mini":
        recorded=eligible.get("split_manifest")
        if not isinstance(recorded,dict): raise typer.BadParameter("run predates the scene-isolated split protocol; retrain before evaluating")
        index=build_index(Path(native_root),"v1.0-mini")
        manifest=SplitManifest.from_dict(recorded,index)
        train_scenes=set(manifest.train_scenes)
        dataset=NuScenesTemporalDataset(index,manifest,split,model_config)
        if not len(dataset):
            payload={"source":"nuscenes_mini","status":"acceptance_incomplete","reason":f"scene isolation left no {split} samples; evaluation on training samples is forbidden"}
            (run/"evaluation.json").write_text(json.dumps(payload,indent=2),encoding="utf-8"); typer.echo("acceptance incomplete"); return
        batches=[]; eval_scenes=set()
        for position in range(len(dataset)):
            item=dataset[position]
            if item.scene_token in train_scenes: raise typer.BadParameter(f"{split} sample {item.sample_token} leaks a training scene")
            eval_scenes.add(item.scene_token)
            batches.append(collate_model_batches([item]))
        extra_provenance={
            "evaluation_split":split,
            "instruction_provenance":"trajectory_heuristic",
            "scene_isolation":{"train_scenes":sorted(train_scenes),"evaluation_scenes":sorted(eval_scenes),"split_manifest_hash":manifest.content_hash},
        }
    else: raise typer.BadParameter("run source is unsupported")
    model=DriveVLAWorld(model_config,pretrained_backbone=False,feature_channels=feature_channels)
    evaluator=Evaluator.from_checkpoint(model,checkpoint,config,source=source,split_manifest=eligible_path,device=str(config.get("device","cpu")),warmup_steps=int(config.get("evaluation_warmup_steps",0)))
    report=evaluator.evaluate(batches,output_dir=run,extra_provenance=extra_provenance,replay_samples=replay_samples)
    summary=f"# Evaluation report\n\n- Source: `{source}`\n- Evaluation split: `{extra_provenance['evaluation_split']}`\n- Samples: {report['sample_count']}\n- Checkpoint: `{report['checkpoint_hash']}`\n- Eligible manifest: `{report['split_manifest_hash']}`\n- Timing: `{report['timing_protocol']['timer']}` on `{report['timing_protocol']['device']}`\n\n`instruction_consistency_rate` compares the input instruction with the behaviour implied by predicted waypoints; it is not an independent navigation success rate.\n"
    (run/"evaluation_report.md").write_text(summary,encoding="utf-8")
    typer.echo(f"evaluated source={source} split={extra_provenance['evaluation_split']} samples={report['sample_count']}")


if __name__ == "__main__":
    app()
