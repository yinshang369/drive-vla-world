import torch

from drive_vla_world.domain import CameraBatch, ModelBatch, ModelOutput
from drive_vla_world.evaluation.metrics import compute_metrics


def test_perfect_occupancy_miou_is_exactly_one():
    output = {"occupancy_logits": torch.tensor([[[[[9.0]], [[-9.0]]]]]), "waypoints": torch.zeros(1, 2, 2)}
    batch = {"occupancy_targets": torch.zeros(1, 1, 1, 1, dtype=torch.long), "waypoint_targets": torch.zeros(1, 2, 2)}
    report = compute_metrics(output, batch)
    assert report.metrics["occupancy_miou"].value == 1.0


def test_absent_class_has_none_value_and_zero_denominator():
    output = {"occupancy_logits": torch.tensor([[[[[9.0]], [[-9.0]]]]])}
    batch = {"occupancy_targets": torch.zeros(1, 1, 1, 1, dtype=torch.long)}
    report = compute_metrics(output, batch)
    absent = report.metrics["occupancy_iou/class_1"]
    assert absent.value is None and absent.denominator == 0


def test_exact_ade_and_fde_are_reported():
    output = {"waypoints": torch.tensor([[[1.0, 0.0], [3.0, 0.0]]])}
    batch = {"waypoint_targets": torch.zeros(1, 2, 2)}
    report = compute_metrics(output, batch)
    assert report.metrics["ade"].value == 2.0
    assert report.metrics["fde"].value == 3.0


def test_object_style_metrics_use_explicit_batch_targets():
    cameras = CameraBatch(torch.zeros(1, 1, 6, 3, 2, 2), torch.eye(3).expand(1, 1, 6, 3, 3), torch.eye(4).expand(1, 1, 6, 4, 4), torch.zeros(1, 1))
    batch = ModelBatch(cameras, "go straight", torch.eye(4).view(1, 1, 4, 4), occupancy_targets=torch.zeros(1, 1, 1, 1, dtype=torch.long), waypoint_targets=torch.zeros(1, 1, 2), collision_targets=torch.zeros(1), instruction_adherence_targets=torch.ones(1))
    output = ModelOutput(torch.tensor([[[[[9.]], [[-9.]]]]]), torch.zeros(1, 1, 1, 2, 1, 1), torch.zeros(1, 1, 2), collision_predictions=torch.zeros(1))
    report = compute_metrics(output, batch)
    assert report.metrics["occupancy_miou"].value == 1.0
    assert report.metrics["collision_proxy_rate"].denominator == 1
    assert report.metrics["instruction_adherence_rate"].value == 1.0


def test_metrics_emit_current_and_each_future_horizon_key():
    output = {"occupancy_logits": torch.zeros(1, 3, 2, 1, 1)}
    batch = {"occupancy_targets": torch.zeros(1, 3, 1, 1, dtype=torch.long)}
    metrics = compute_metrics(output, batch).metrics
    assert "occupancy_iou/current/class_0" in metrics
    assert "occupancy_iou/future_1/class_0" in metrics
    assert "occupancy_iou/future_2/class_0" in metrics


def test_mapping_with_no_waypoint_horizon_returns_empty_fde_evidence():
    report = compute_metrics({"waypoints": torch.empty(1, 0, 2)}, {"waypoint_targets": torch.empty(1, 0, 2)})
    assert report.metrics["fde"].value is None
    assert report.metrics["fde"].denominator == 0


@torch.no_grad()
def test_metrics_move_cpu_object_targets_to_cuda_prediction_when_available():
    if not torch.cuda.is_available():
        return
    cameras = CameraBatch(torch.zeros(1, 1, 6, 3, 2, 2, device="cuda"), torch.eye(3, device="cuda").expand(1, 1, 6, 3, 3), torch.eye(4, device="cuda").expand(1, 1, 6, 4, 4), torch.zeros(1, 1, device="cuda"))
    batch = ModelBatch(cameras, "go straight", torch.eye(4, device="cuda").view(1, 1, 4, 4), occupancy_targets=torch.zeros(1, 1, 1, 1, dtype=torch.long), occupancy_mask=torch.ones(1, 1, 1, 1, dtype=torch.bool))
    output = ModelOutput(torch.zeros(1, 1, 2, 1, 1, device="cuda"), torch.zeros(1, 1, 1, 2, 1, 1, device="cuda"), torch.zeros(1, 1, 2, device="cuda"))
    assert compute_metrics(output, batch).metrics["occupancy_miou"].denominator > 0
