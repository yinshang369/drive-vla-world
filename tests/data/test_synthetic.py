import torch
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

from drive_vla_world.data import synthetic
from drive_vla_world.data.synthetic import SyntheticDataset, synthetic_model_config, synthetic_scene_spec
from drive_vla_world.models.lift_splat import LiftSplatEncoder


def test_synthetic_scene_is_seed_deterministic() -> None:
    """Changing scene synthesis must change this reproducible content identity."""
    assert SyntheticDataset(7, 2)[0].content_hash == SyntheticDataset(7, 2)[0].content_hash


def test_synthetic_scene_exercises_full_model_batch_contract() -> None:
    """Removing a camera, future label, sparse mask, or VLA target breaks smoke coverage."""
    sample = SyntheticDataset(7, 1)[0]
    assert sample.cameras.images.shape[:3] == (1, 3, 6)
    assert sample.instruction == ("turn left",)
    assert sample.occupancy_targets.shape[1] == 4
    assert sample.waypoint_targets.shape == (1, 6, 2)
    assert sample.depth_mask.dtype is torch.bool
    assert sample.depth_mask.any() and not sample.depth_mask.all()
    assert synthetic_model_config().geometry.depth_centres == (1.0, 3.0)
    assert sample.depth_targets[sample.depth_mask].unique().tolist() == [0]
    assert sample.collision_targets.tolist() == [0.0]
    assert sample.instruction_adherence_targets.tolist() == [1.0]
    assert sample.instruction_provenance == ("fixture_authored",)


def test_checked_in_scene_spec_is_validated_and_drives_dataset_dimensions() -> None:
    """Changing the fixture must update the only semantic source for smoke geometry."""
    scene = synthetic_scene_spec()
    sample = SyntheticDataset(7, 1)[0]
    assert scene["source"] == "synthetic"
    assert sample.cameras.images.shape[1:3] == (scene["frames"], scene["cameras"])
    assert sample.occupancy_targets.shape[-2:] == (scene["bev_cells"], scene["bev_cells"])


def test_checked_in_fixture_matches_packaged_canonical_scene_spec() -> None:
    """Publishing a different test fixture would make installed smoke semantics drift."""
    fixture = Path(__file__).parents[1] / "fixtures" / "synthetic_scene.json"
    packaged = files("drive_vla_world.data").joinpath("synthetic_scene.json")
    assert fixture.read_bytes() == packaged.read_bytes()


def test_scene_spec_drives_every_small_production_model_dimension() -> None:
    """Hard-coding smoke dimensions outside the canonical spec breaks package reproducibility."""
    from drive_vla_world.data.synthetic import synthetic_model_config
    scene, config = synthetic_scene_spec(), synthetic_model_config()
    assert config.historical_frames == scene["frames"]
    assert config.image_height == config.image_width == scene["image_size"]
    assert config.geometry.bev_shape == (scene["bev_cells"], scene["bev_cells"])
    assert config.geometry.depth_bins == scene["depth_bins"]
    assert (config.occupancy_horizons, config.occupancy_classes) == (scene["occupancy_horizons"], scene["occupancy_classes"])
    assert config.camera_count == scene["cameras"]
    assert config.waypoint_count == scene["waypoints"]
    assert len(scene["moving_objects"]) == 2


def test_projected_vehicle_evidence_lifts_to_its_current_bev_cell() -> None:
    """Drawing image evidence independently of the BEV object would move this mass."""
    sample = SyntheticDataset(7, 1)[0]
    scene = synthetic_scene_spec()
    current = int(scene["frames"]) - 1
    camera = 0
    features = sample.cameras.images[:, current, camera : camera + 1, 0:1]
    depth_logits = torch.full(
        (1, 1, int(scene["depth_bins"]), int(scene["image_size"]), int(scene["image_size"])),
        -40.0,
    )
    depth_logits[:, :, 0] = 40.0
    encoder = LiftSplatEncoder(synthetic_model_config().geometry)
    bev = encoder(
        features,
        depth_logits,
        sample.cameras.intrinsics[:, current, camera : camera + 1],
        sample.cameras.camera_to_ego[:, current, camera : camera + 1],
        input_size=(int(scene["image_size"]), int(scene["image_size"])),
    )
    assert bev[0, 0, 6, 6].item() > 0.9


def test_content_hash_covers_calibration_timestamps_labels_and_masks() -> None:
    """Hashing only rendered images and occupancy misses replay-defining inputs."""
    sample = SyntheticDataset(7, 1)[0]
    baseline = synthetic.compute_sample_content_hash(sample)
    changed_intrinsics = sample.cameras.intrinsics.clone()
    changed_intrinsics[..., 0, 0] += 0.25
    changed_cameras = type(sample.cameras)(
        sample.cameras.images,
        changed_intrinsics,
        sample.cameras.camera_to_ego,
        sample.cameras.timestamps,
    )
    assert synthetic.compute_sample_content_hash(replace(sample, cameras=changed_cameras, content_hash=None)) != baseline
    changed_depth_mask = sample.depth_mask.clone()
    changed_depth_mask[..., 0, 0] = ~changed_depth_mask[..., 0, 0]
    assert synthetic.compute_sample_content_hash(replace(sample, depth_mask=changed_depth_mask, content_hash=None)) != baseline
    assert synthetic.compute_sample_content_hash(replace(sample, instruction=("turn right",), content_hash=None)) != baseline
