import torch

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
