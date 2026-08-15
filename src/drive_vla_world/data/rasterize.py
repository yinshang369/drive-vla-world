"""Deterministic ego-frame BEV raster supervision."""

import math
from collections.abc import Sequence
from typing import Any, Union

import torch
from torch import Tensor

from drive_vla_world.config import GeometryConfig
from drive_vla_world.semantics import SEMANTIC_IDS, SemanticID


def _semantic_id(value: Union[str, int, SemanticID]) -> int:
    if isinstance(value, str):
        try:
            return SEMANTIC_IDS[value]
        except KeyError as error:
            raise ValueError(f"unknown semantic class: {value}") from error
    if int(value) not in set(SEMANTIC_IDS.values()):
        raise ValueError(f"unknown semantic class: {value}")
    return int(value)


def _polygon_mask(vertices: Sequence[Sequence[float]], geometry: GeometryConfig) -> Tensor:
    if len(vertices) < 3:
        raise ValueError("polygons require at least three vertices")
    points = torch.tensor(vertices, dtype=torch.float32)
    if points.shape != (len(vertices), 2) or not torch.isfinite(points).all():
        raise ValueError("polygon vertices must be finite [x, y] pairs")
    height, width = geometry.bev_shape
    xs = geometry.x_bound[0] + (torch.arange(width, dtype=torch.float32) + 0.5) * geometry.x_bound[2]
    ys = geometry.y_bound[0] + (torch.arange(height, dtype=torch.float32) + 0.5) * geometry.y_bound[2]
    x, y = torch.meshgrid(xs, ys, indexing="xy")
    inside = torch.zeros((height, width), dtype=torch.bool)
    previous = points[-1]
    for vertex in points:
        crosses = (vertex[1] > y) != (previous[1] > y)
        x_cross = (previous[0] - vertex[0]) * (y - vertex[1]) / (previous[1] - vertex[1] + 1e-12) + vertex[0]
        inside ^= crosses & (x < x_cross)
        previous = vertex
    return inside


def _box_polygon(box: Any) -> tuple[int, list[tuple[float, float]]]:
    if isinstance(box, dict):
        label = box.get("label", box.get("class", box.get("semantic")))
        center = box.get("center")
        size = box.get("size")
        yaw = box.get("yaw", 0.0)
        if center is None or size is None:
            raise ValueError("box dictionaries require center and size")
        x, y = center[:2]
        length, width = size[:2]
    elif isinstance(box, tuple) and len(box) == 2:
        label, values = box
        if len(values) != 5:
            raise ValueError("box tuples must contain x, y, length, width, yaw")
        x, y, length, width, yaw = values
    else:
        raise ValueError("boxes must be (class, (x, y, length, width, yaw))")
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in (x, y, length, width, yaw)) or length <= 0 or width <= 0:
        raise ValueError("box geometry must be finite with positive size")
    cosine, sine = math.cos(yaw), math.sin(yaw)
    corners = []
    for dx, dy in ((-length / 2, -width / 2), (length / 2, -width / 2), (length / 2, width / 2), (-length / 2, width / 2)):
        corners.append((x + cosine * dx - sine * dy, y + sine * dx + cosine * dy))
    return _semantic_id(label), corners


def rasterize_map_and_boxes(
    map_polygons: Sequence[Any], boxes_by_horizon: Sequence[Sequence[Any]], geometry: GeometryConfig = GeometryConfig()
) -> Tensor:
    """Return four one-hot semantic BEV horizons with dynamic precedence.

    ``map_polygons`` accepts either ``(class, vertices)`` entries or a single
    extra nesting level.  Static drivable geometry is copied to each horizon;
    supplied dynamic boxes overwrite it. Missing future horizons are empty.
    """
    if not isinstance(geometry, GeometryConfig):
        raise ValueError("geometry must be a GeometryConfig")
    height, width = geometry.bev_shape
    classes = len(SemanticID)
    labels = torch.zeros((4, height, width), dtype=torch.long)
    static = torch.zeros((height, width), dtype=torch.long)
    entries = map_polygons
    if len(entries) == 1 and isinstance(entries[0], Sequence) and not isinstance(entries[0], (str, bytes)) and len(entries[0]) and isinstance(entries[0][0], tuple):
        entries = entries[0]
    for entry in entries:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError("map polygons must be (class, vertices)")
        semantic, vertices = _semantic_id(entry[0]), entry[1]
        static[_polygon_mask(vertices, geometry)] = semantic
    for horizon in range(4):
        categorical = static.clone()
        if horizon < len(boxes_by_horizon):
            for box in boxes_by_horizon[horizon]:
                semantic, polygon = _box_polygon(box)
                if semantic in (int(SemanticID.VEHICLE), int(SemanticID.PEDESTRIAN)):
                    categorical[_polygon_mask(polygon, geometry)] = semantic
        labels[horizon] = categorical
    return labels


def rasterize_boxes(boxes: Sequence[Any], geometry: GeometryConfig = GeometryConfig()) -> Tensor:
    """Convenience raster for one dynamic horizon, retained for test callers."""
    return rasterize_map_and_boxes([], [boxes], geometry)[0]


def semantic_one_hot(labels: Tensor, classes: int = len(SemanticID)) -> Tensor:
    """Convert categorical ``[..., H, W]`` semantic IDs to channel labels."""
    if not isinstance(labels, Tensor) or labels.ndim < 2 or labels.dtype != torch.long:
        raise ValueError("labels must be a long tensor with shape [..., H, W]")
    if not isinstance(classes, int) or classes <= 0 or torch.any(labels < 0) or torch.any(labels >= classes):
        raise ValueError("labels must contain semantic IDs in range")
    return torch.nn.functional.one_hot(labels, num_classes=classes).movedim(-1, -3)
