import torch

from drive_vla_world.config import GeometryConfig
from drive_vla_world.domain import CameraBatch, ModelBatch, ModelOutput
from drive_vla_world.evaluation.metrics import compute_metrics


def test_perfect_occupancy_miou_is_exactly_one():
    output = {"occupancy_logits": torch.tensor([[[[[9.0]], [[-9.0]]]]]), "waypoints": torch.zeros(1, 2, 2)}
    batch = {"occupancy_targets": torch.zeros(1, 1, 1, 1, dtype=torch.long), "waypoint_targets": torch.zeros(1, 2, 2)}
    report = compute_metrics(output, batch, geometry=GeometryConfig((-0.5, 0.5, 1.0), (-0.5, 0.5, 1.0)))
    assert report.metrics["occupancy_miou"].value == 1.0


def test_absent_class_has_none_value_and_zero_denominator():
    output = {"occupancy_logits": torch.tensor([[[[[9.0]], [[-9.0]]]]])}
    batch = {"occupancy_targets": torch.zeros(1, 1, 1, 1, dtype=torch.long)}
    report = compute_metrics(output, batch, geometry=GeometryConfig((-0.5, 0.5, 1.0), (-0.5, 0.5, 1.0)))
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
    batch = ModelBatch(cameras, ("go straight",), torch.eye(4).view(1, 1, 4, 4), occupancy_targets=torch.zeros(1, 1, 1, 1, dtype=torch.long), waypoint_targets=torch.zeros(1, 1, 2), collision_targets=torch.zeros(1), instruction_adherence_targets=torch.ones(1))
    output = ModelOutput(torch.tensor([[[[[9.]], [[-9.]]]]]), torch.zeros(1, 1, 1, 2, 1, 1), torch.zeros(1, 1, 2), collision_predictions=torch.zeros(1))
    report = compute_metrics(output, batch, geometry=GeometryConfig((-0.5, 0.5, 1.0), (-0.5, 0.5, 1.0)))
    assert report.metrics["occupancy_miou"].value == 1.0
    assert report.metrics["collision_proxy_rate"].denominator == 1
    assert report.metrics["instruction_consistency_rate"].value == 1.0


def test_metrics_emit_current_and_each_future_horizon_key():
    output = {"occupancy_logits": torch.zeros(1, 3, 2, 1, 1)}
    batch = {"occupancy_targets": torch.zeros(1, 3, 1, 1, dtype=torch.long)}
    metrics = compute_metrics(output, batch).metrics
    assert "occupancy_iou/current/class_0" in metrics
    assert "occupancy_iou/future_1/class_0" in metrics
    assert "occupancy_iou/future_2/class_0" in metrics
    assert "occupancy_miou/current" in metrics
    assert "occupancy_miou/future_1" in metrics
    assert "occupancy_miou/future_2" in metrics
    assert "occupancy_miou/future" in metrics


def test_mapping_with_no_waypoint_horizon_returns_empty_fde_evidence():
    report = compute_metrics({"waypoints": torch.empty(1, 0, 2)}, {"waypoint_targets": torch.empty(1, 0, 2)})
    assert report.metrics["fde"].value is None
    assert report.metrics["fde"].denominator == 0


def test_instruction_consistency_uses_label_generation_sign_convention_per_sample() -> None:
    waypoints = torch.tensor([[[1.0, 1.0]], [[1.0, -1.0]]])
    report = compute_metrics(
        {"waypoints": waypoints},
        {"instruction": ("turn left", "turn right"), "ego_speed": torch.tensor([4.0, 4.0])},
    )
    assert report.metrics["instruction_consistency_rate"].value == 1.0
    assert report.metrics["instruction_consistency_rate"].denominator == 2


def test_collision_proxy_converts_metres_with_asymmetric_nonunit_bev() -> None:
    geometry = GeometryConfig(x_bound=(-4.0, 8.0, 2.0), y_bound=(-3.0, 3.0, 1.0), depth_bins=2)
    occupancy = torch.zeros(1, 1, 6, 6, dtype=torch.long)
    occupancy[0, 0, 2, 3] = 2  # x=2.1 -> col 3, y=-0.1 -> row 2
    logits = torch.nn.functional.one_hot(occupancy, 4).permute(0, 1, 4, 2, 3).float() * 9
    waypoints = torch.tensor([[[2.1, -0.1]]])
    report = compute_metrics(
        {"occupancy_logits": logits, "waypoints": waypoints},
        {"occupancy_targets": occupancy, "waypoint_targets": waypoints, "instruction": ("go straight",)},
        geometry=geometry,
    )
    assert report.metrics["collision_proxy_rate"].value == 1.0


@torch.no_grad()
def test_metrics_move_cpu_object_targets_to_cuda_prediction_when_available():
    if not torch.cuda.is_available():
        return
    cameras = CameraBatch(torch.zeros(1, 1, 6, 3, 2, 2, device="cuda"), torch.eye(3, device="cuda").expand(1, 1, 6, 3, 3), torch.eye(4, device="cuda").expand(1, 1, 6, 4, 4), torch.zeros(1, 1, device="cuda"))
    batch = ModelBatch(cameras, ("go straight",), torch.eye(4, device="cuda").view(1, 1, 4, 4), occupancy_targets=torch.zeros(1, 1, 1, 1, dtype=torch.long), occupancy_mask=torch.ones(1, 1, 1, 1, dtype=torch.bool))
    output = ModelOutput(torch.zeros(1, 1, 2, 1, 1, device="cuda"), torch.zeros(1, 1, 1, 2, 1, 1, device="cuda"), torch.zeros(1, 1, 2, device="cuda"))
    assert compute_metrics(output, batch).metrics["occupancy_miou"].denominator > 0


def _logits_for(labels: torch.Tensor) -> torch.Tensor:
    logits = torch.full((labels.shape[0], labels.shape[1], 4, *labels.shape[2:]), -9.0)
    return logits.scatter_(2, labels.unsqueeze(2), 9.0)


def test_semantic_ids_and_behavioral_metrics_worsen_under_adversarial_predictions():
    """Copied labels or swapped semantic IDs would let degraded predictions score perfectly."""
    target = torch.ones(1, 3, 7, 7, dtype=torch.long)
    target[:, :, 3, 5] = 2
    target[:, :, 4, 4] = 3
    perfect_waypoints = torch.tensor([[[1.0, 0.2], [2.0, 0.6], [3.0, 1.2]]])
    degraded_labels = target.clone()
    degraded_labels[:, :, 4, 4] = 1
    degraded_waypoints = torch.tensor([[[1.0, -0.2], [2.0, -0.6], [2.0, 0.0]]])
    batch = {
        "occupancy_targets": target,
        "occupancy_mask": torch.ones_like(target, dtype=torch.bool),
        "waypoint_targets": perfect_waypoints,
        "waypoint_mask": torch.ones(1, 3, dtype=torch.bool),
        "instruction": ("turn left",),
        "ego_speed": torch.tensor([[4.0]]),
    }
    good = compute_metrics(
        {"occupancy_logits": _logits_for(target), "waypoints": perfect_waypoints}, batch,
        geometry=GeometryConfig((-3.5, 3.5, 1.0), (-3.5, 3.5, 1.0)),
    ).metrics
    bad = compute_metrics(
        {"occupancy_logits": _logits_for(degraded_labels), "waypoints": degraded_waypoints}, batch,
        geometry=GeometryConfig((-3.5, 3.5, 1.0), (-3.5, 3.5, 1.0)),
    ).metrics
    for key in (
        "dynamic_iou/pedestrian",
        "occupancy_miou/current",
        "occupancy_miou/future",
        "instruction_consistency_rate",
    ):
        assert good[key].value > bad[key].value
    assert good["collision_proxy_rate/target"].value < bad["collision_proxy_rate/target"].value
    assert good["ade"].value < bad["ade"].value
    assert good["fde"].value < bad["fde"].value
