import torch

from drive_vla_world.config import GeometryConfig
from drive_vla_world.data.rasterize import rasterize_map_and_boxes
from drive_vla_world.semantics import SemanticID


def test_boundary_box_is_clipped_without_negative_index_wraparound() -> None:
    """Using negative raster indices would paint the opposite map boundary."""
    labels = rasterize_map_and_boxes(
        map_polygons=[],
        boxes_by_horizon=[[("vehicle", (-4.9, 0.0, 1.0, 1.0, 0.0))]],
        geometry=GeometryConfig(x_bound=(-5.0, 5.0, 1.0), y_bound=(-5.0, 5.0, 1.0)),
    )
    assert labels.shape == (4, 4, 10, 10)
    assert labels[0, SemanticID.VEHICLE, :, -1].sum().item() == 0
    assert labels[0, SemanticID.VEHICLE].sum().item() > 0


def test_dynamic_box_overrides_drivable_map() -> None:
    """Changing precedence to paint static polygons last would hide vehicles."""
    labels = rasterize_map_and_boxes(
        map_polygons=[[("drivable", [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)])]],
        boxes_by_horizon=[[("vehicle", (0.0, 0.0, 2.0, 2.0, 0.0))]],
        geometry=GeometryConfig(x_bound=(-5.0, 5.0, 1.0), y_bound=(-5.0, 5.0, 1.0)),
    )
    assert labels[0, SemanticID.VEHICLE, 5, 5].item() == 1
    assert labels[0, SemanticID.DRIVABLE, 5, 5].item() == 0
