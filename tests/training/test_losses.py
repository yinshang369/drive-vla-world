import torch

from drive_vla_world.domain import CameraBatch, ModelBatch, ModelOutput
from drive_vla_world.training.losses import compute_losses


def _output():
    return {
        "occupancy_logits": torch.tensor([[[[[8.0]], [[-8.0]]], [[[8.0]], [[-8.0]]]]], requires_grad=True),
        "depth_logits": torch.tensor([[[[[[8.0]], [[-8.0]]]]]], requires_grad=True),
        "waypoints": torch.zeros(1, 2, 2, requires_grad=True),
    }


def test_future_occupancy_loss_uses_horizon_decay_and_reports_counts():
    output = _output()
    batch = {
        "occupancy_targets": torch.tensor([[[[0]], [[1]]]]),
        "depth_targets": torch.tensor([[[[[0]]]]]),
        "waypoint_targets": torch.zeros(1, 2, 2),
    }
    report = compute_losses(output, batch, {"occupancy": 1.0, "future_decay": 0.5})
    assert report.valid_counts["occupancy"] == 2
    assert report.components["occupancy_future"] > report.components["occupancy_current"]
    report.total.backward()
    assert torch.isfinite(output["occupancy_logits"].grad).all()


def test_invalid_depth_labels_are_ignored_not_treated_as_a_class():
    output = _output()
    batch = {"depth_targets": torch.tensor([[[[[-1]]]]])}
    report = compute_losses(output, batch, {})
    assert report.valid_counts["depth"] == 0
    assert report.components["depth"].item() == 0.0


def test_object_style_batch_moves_masks_before_indexing_and_ignores_255_occupancy():
    cameras = CameraBatch(torch.zeros(1, 1, 6, 3, 2, 2), torch.eye(3).expand(1, 1, 6, 3, 3), torch.eye(4).expand(1, 1, 6, 4, 4), torch.zeros(1, 1))
    batch = ModelBatch(cameras, ("go straight",), torch.eye(4).view(1, 1, 4, 4), occupancy_targets=torch.full((1, 1, 1, 1), 255), occupancy_mask=torch.ones(1, 1, 1, 1, dtype=torch.bool))
    report = compute_losses(ModelOutput(_output()["occupancy_logits"][:, :1], _output()["depth_logits"], _output()["waypoints"]), batch)
    assert report.valid_counts["occupancy"] == 0


@torch.no_grad()
def test_losses_support_cuda_object_style_when_available():
    if not torch.cuda.is_available():
        return
    cameras = CameraBatch(torch.zeros(1, 1, 6, 3, 2, 2, device="cuda"), torch.eye(3, device="cuda").expand(1, 1, 6, 3, 3), torch.eye(4, device="cuda").expand(1, 1, 6, 4, 4), torch.zeros(1, 1, device="cuda"))
    batch = ModelBatch(cameras, ("go straight",), torch.eye(4, device="cuda").view(1, 1, 4, 4), occupancy_targets=torch.zeros(1, 1, 1, 1, dtype=torch.long), occupancy_mask=torch.ones(1, 1, 1, 1, dtype=torch.bool))
    output = ModelOutput(torch.zeros(1, 1, 2, 1, 1, device="cuda"), torch.zeros(1, 1, 1, 2, 1, 1, device="cuda"), torch.zeros(1, 1, 2, device="cuda"))
    assert compute_losses(output, batch).valid_counts["occupancy"] == 1
