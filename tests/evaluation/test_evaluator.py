import torch
from drive_vla_world.training.checkpoints import save_checkpoint

from drive_vla_world.evaluation.evaluator import Evaluator


class ConstantModel(torch.nn.Module):
    def forward(self, batch):
        return {
            "occupancy_logits": torch.tensor([[[[[9.0]], [[-9.0]]]]]),
            "waypoints": torch.zeros(1, 1, 2),
        }


def test_evaluator_labels_every_metric_with_source_and_evidence(tmp_path):
    """Dropping provenance would make a score impossible to audit."""
    batch = {"occupancy_targets": torch.zeros(1, 1, 1, 1, dtype=torch.long), "waypoint_targets": torch.zeros(1, 1, 2), "scene_tokens": ("scene",), "sample_tokens": ("sample",)}
    report = Evaluator(ConstantModel(), source="synthetic", split_manifest_hash="split", checkpoint_hash="checkpoint").evaluate([batch], output_dir=tmp_path)
    metric = report["metrics"]["occupancy_miou"]
    assert metric["source"] == "synthetic" and metric["split_manifest_hash"] == "split"
    assert metric["checkpoint_hash"] == "checkpoint" and metric["sample_count"] == 1
    assert metric["validity_denominator"] > 0 and (tmp_path / "evaluation.json").exists()


def test_evaluator_ranks_failures_without_raw_batch_content(tmp_path):
    """Replacing identifiers with raw tensors would leak dataset content."""
    batch = {"waypoint_targets": torch.tensor([[[2.0, 0.0]]]), "scene_tokens": ("scene-token",), "sample_tokens": ("sample-token",)}
    report = Evaluator(ConstantModel(), source="synthetic", split_manifest_hash="s", checkpoint_hash="c").evaluate([batch], output_dir=tmp_path)
    failure = report["failures"][0]
    assert failure["scene_token"] == "scene-token" and failure["sample_token"] == "sample-token"
    assert "cameras" not in failure and failure["ade"] == 2.0


def test_evaluator_loads_validated_checkpoint_and_hashes_actual_files(tmp_path):
    """Accepting an unvalidated checkpoint or caller supplied provenance is unsafe."""
    model = torch.nn.Linear(1, 1)
    config = {"model": "linear"}
    checkpoint = save_checkpoint(tmp_path / "checkpoint.pt", model, config, epoch=1)
    split = tmp_path / "split.json"; split.write_text('{"samples":["a"]}')
    evaluator = Evaluator.from_checkpoint(torch.nn.Linear(1, 1), checkpoint, config, source="synthetic", split_manifest=split)
    assert len(evaluator.checkpoint_hash) == 64 and len(evaluator.split_manifest_hash) == 64


def test_failure_ranking_uses_each_sample_not_the_batch_average(tmp_path):
    """Reusing aggregate ADE would erase the distinction between failing samples."""
    class Model(torch.nn.Module):
        def forward(self, batch): return {"waypoints": torch.tensor([[[1.0, 0.0]], [[4.0, 0.0]]])}
    batch = {"waypoint_targets": torch.zeros(2, 1, 2), "scene_tokens": ("s1", "s2"), "sample_tokens": ("a", "b")}
    report = Evaluator(Model(), source="synthetic", split_manifest_hash="s", checkpoint_hash="c").evaluate([batch], output_dir=tmp_path)
    assert [item["sample_token"] for item in report["failures"]] == ["b", "a"]
    assert [item["ade"] for item in report["failures"]] == [4.0, 1.0]


def test_evaluator_records_reproducible_cpu_latency_protocol(tmp_path):
    batch = {"waypoint_targets": torch.zeros(1, 1, 2)}
    report = Evaluator(ConstantModel(), source="synthetic", split_manifest_hash="s", checkpoint_hash="c", device="cpu", warmup_steps=0).evaluate([batch], output_dir=tmp_path)
    assert report["timing_protocol"] == {
        "device": "cpu",
        "timer": "perf_counter",
        "warmup_steps": 0,
        "batch_sizes": [1],
        "measured_batches": 1,
    }


def test_cuda_timing_synchronizes_before_and_after_forward(monkeypatch):
    events = []
    evaluator = Evaluator(ConstantModel(), source="synthetic", split_manifest_hash="s", checkpoint_hash="c", device="cpu", warmup_steps=0)
    evaluator.device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device=None: events.append("sync"))
    evaluator._forward_with_timing(None)
    assert events == ["sync", "sync"]
