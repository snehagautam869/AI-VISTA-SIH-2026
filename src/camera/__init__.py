"""
AI-VISTA: Camera Package
Exposes VirtualCamera and projection helpers for FSOC coarse alignment.
"""

from src.camera.virtual_camera import VirtualCamera
from src.camera.projection import (
    calculate_pixels_per_degree,
    compute_boresight_center,
    compute_fov_corners,
    extract_camera_sensor_view,
    world_to_sensor_coordinates,
    is_target_inside_fov,
)

__all__ = [
    "VirtualCamera",
    "calculate_pixels_per_degree",
    "compute_boresight_center",
    "compute_fov_corners",
    "extract_camera_sensor_view",
    "world_to_sensor_coordinates",
    "is_target_inside_fov",
]
