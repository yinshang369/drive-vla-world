import torch

from drive_vla_world.domain import CameraBatch, ModelBatch
from drive_vla_world.models.network import DriveVLAWorld, warp_bevs_to_current


def _batch(instruction: str) -> ModelBatch:
    images = torch.randn(1, 3, 6, 3, 64, 112)
    intrinsics = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 3, 6, 1, 1)
    camera_to_ego = torch.eye(4).view(1, 1, 1, 4, 4).repeat(1, 3, 6, 1, 1)
    return ModelBatch(
        cameras=CameraBatch(images, intrinsics, camera_to_ego, torch.tensor([[0.0, 1.0, 2.0]])),
        instruction=(instruction,),
        ego_to_world=torch.eye(4).view(1, 1, 4, 4).repeat(1, 3, 1, 1),
        ego_speed=torch.tensor([[4.0]]),
    )


def test_drive_vla_world_returns_domain_output_shapes() -> None:
    """Changing a prediction horizon, class count, or depth axis breaks this contract."""
    model = DriveVLAWorld(pretrained_backbone=False).eval()
    with torch.no_grad():
        output = model(_batch("go straight"))
    assert output.occupancy_logits.shape == (1, 4, 4, 100, 100)
    assert output.depth_logits.shape == (1, 3, 6, 16, 2, 4)
    assert output.waypoints.shape == (1, 6, 2)
    assert all(torch.isfinite(value).all() for value in (output.occupancy_logits, output.depth_logits, output.waypoints))


def test_left_and_right_instructions_produce_different_waypoints() -> None:
    """Ignoring language conditioning would make distinct fixed instructions identical."""
    torch.manual_seed(7)
    model = DriveVLAWorld(pretrained_backbone=False).eval()
    batch = _batch("turn left")
    with torch.no_grad():
        left = model(batch).waypoints
        right = model(batch.with_instruction(("turn right",))).waypoints
    assert not torch.allclose(left, right)


def test_pose_warp_aligns_historical_bevs_with_final_ego_frame() -> None:
    """Using identity transforms leaves a fixed world point at three columns."""
    bevs = torch.zeros(1, 3, 1, 100, 100)
    bevs[0, 0, 0, 50, 50] = 1.0
    bevs[0, 1, 0, 50, 48] = 1.0
    bevs[0, 2, 0, 50, 46] = 1.0
    ego_to_world = torch.eye(4).view(1, 1, 4, 4).repeat(1, 3, 1, 1)
    ego_to_world[0, :, 0, 3] = torch.tensor([0.0, 1.0, 2.0])
    aligned = warp_bevs_to_current(bevs, ego_to_world)
    assert torch.equal(aligned.flatten(start_dim=-2).argmax(dim=-1), torch.tensor([[[5046], [5046], [5046]]]))
