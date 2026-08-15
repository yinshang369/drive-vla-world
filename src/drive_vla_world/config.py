"""Immutable configuration for the compact DriveVLA-World profile."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class GeometryConfig:
    """BEV extent and camera-depth discretization."""

    x_bound: tuple[float, float, float] = (-25.0, 25.0, 0.5)
    y_bound: tuple[float, float, float] = (-25.0, 25.0, 0.5)
    depth_bins: int = 16
    depth_bound: tuple[float, float] = (0.0, 80.0)

    def __post_init__(self) -> None:
        self._validate_bound("x_bound", self.x_bound)
        self._validate_bound("y_bound", self.y_bound)
        if self.depth_bins <= 0:
            raise ValueError("depth_bins must be positive")
        if (
            len(self.depth_bound) != 2
            or not all(math.isfinite(value) for value in self.depth_bound)
            or self.depth_bound[1] <= self.depth_bound[0]
        ):
            raise ValueError("depth_bound must be finite increasing metre bounds")

    @staticmethod
    def _validate_bound(name: str, bound: tuple[float, float, float]) -> None:
        if len(bound) != 3 or bound[2] <= 0 or bound[1] <= bound[0]:
            raise ValueError(f"{name} must be (minimum, maximum, positive resolution)")

    @property
    def bev_shape(self) -> tuple[int, int]:
        """Return ``(height, width)`` for the y/x BEV raster."""
        height = (self.y_bound[1] - self.y_bound[0]) / self.y_bound[2]
        width = (self.x_bound[1] - self.x_bound[0]) / self.x_bound[2]
        if not height.is_integer() or not width.is_integer():
            raise ValueError("BEV bounds must divide exactly into cells")
        return (int(height), int(width))

    @property
    def depth_edges(self) -> tuple[float, ...]:
        """Inclusive physical depth-bin edges in metres."""
        minimum, maximum = self.depth_bound
        step = (maximum - minimum) / self.depth_bins
        return tuple(minimum + index * step for index in range(self.depth_bins + 1))

    @property
    def depth_centres(self) -> tuple[float, ...]:
        """Physical categorical-depth representatives in metres."""
        edges = self.depth_edges
        return tuple((lower + upper) / 2.0 for lower, upper in zip(edges, edges[1:]))


@dataclass(frozen=True)
class ModelConfig:
    """Default input and prediction dimensions."""

    historical_frames: int = 3
    camera_count: int = 6
    image_height: int = 256
    image_width: int = 448
    occupancy_horizons: int = 4
    occupancy_classes: int = 4
    waypoint_count: int = 6
    geometry: GeometryConfig = GeometryConfig()

    def __post_init__(self) -> None:
        for name in (
            "historical_frames",
            "camera_count",
            "image_height",
            "image_width",
            "occupancy_horizons",
            "occupancy_classes",
            "waypoint_count",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class RuntimeConfig:
    """Conservative defaults for a GTX 1660 Ti 6 GB development profile."""

    device_profile: str = "gtx-1660-ti-6gb"
    batch_size: int = 1
    amp: bool = True
    gradient_accumulation_steps: int = 4

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
