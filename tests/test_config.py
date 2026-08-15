from drive_vla_world.config import GeometryConfig


def test_default_geometry_is_100_cells() -> None:
    assert GeometryConfig().bev_shape == (100, 100)
