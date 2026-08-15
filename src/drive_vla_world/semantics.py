"""Canonical semantic occupancy identifiers shared by data and evaluation."""

from enum import IntEnum


class SemanticID(IntEnum):
    BACKGROUND = 0
    DRIVABLE = 1
    VEHICLE = 2
    PEDESTRIAN = 3


SEMANTIC_IDS = {
    "background": int(SemanticID.BACKGROUND),
    "drivable": int(SemanticID.DRIVABLE),
    "vehicle": int(SemanticID.VEHICLE),
    "pedestrian": int(SemanticID.PEDESTRIAN),
}
