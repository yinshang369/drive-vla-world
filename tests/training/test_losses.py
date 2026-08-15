import torch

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
