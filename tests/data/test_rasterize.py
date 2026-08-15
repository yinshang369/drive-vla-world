import torch

from drive_vla_world.config import GeometryConfig
from drive_vla_world.data.rasterize import rasterize_map_and_boxes, semantic_one_hot
from drive_vla_world.semantics import SemanticID


def test_boundary_box_is_clipped_without_negative_index_wraparound() -> None:
    """Using negative raster indices would paint the opposite map boundary."""
    labels = rasterize_map_and_boxes(
        map_polygons=[],
        boxes_by_horizon=[[("vehicle", (-4.9, 0.0, 1.0, 1.0, 0.0))]],
        geometry=GeometryConfig(x_bound=(-5.0, 5.0, 1.0), y_bound=(-5.0, 5.0, 1.0)),
    )
    assert labels.shape == (4, 10, 10)
    assert (labels[0, :, -1] == SemanticID.VEHICLE).sum().item() == 0
    assert (labels[0] == SemanticID.VEHICLE).sum().item() > 0


def test_dynamic_box_overrides_drivable_map() -> None:
    """Changing precedence to paint static polygons last would hide vehicles."""
    labels = rasterize_map_and_boxes(
        map_polygons=[[("drivable", [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)])]],
        boxes_by_horizon=[[("vehicle", (0.0, 0.0, 2.0, 2.0, 0.0))]],
        geometry=GeometryConfig(x_bound=(-5.0, 5.0, 1.0), y_bound=(-5.0, 5.0, 1.0)),
    )
    assert labels[0, 5, 5].item() == SemanticID.VEHICLE


def test_semantic_one_hot_is_explicitly_separate_from_categorical_contract() -> None:
    labels = torch.tensor([[[SemanticID.BACKGROUND, SemanticID.VEHICLE]]])
    encoded = semantic_one_hot(labels)
    assert encoded.shape == (1, 4, 1, 2)
    assert encoded[0, SemanticID.VEHICLE, 0, 1].item() == 1
