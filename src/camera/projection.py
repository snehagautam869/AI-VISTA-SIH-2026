"""
AI-VISTA: Camera Projection & Coordinate Geometry
Problem Statement: SIH26169 (Smart India Hackathon 2026)

Mathematical helper functions for projecting a portion of the 2000 x 2000
virtual world into the 640 x 480 camera sensor view based on:
  - Output Resolution: 640 x 480 pixels
  - Angular FOV: 4.0° horizontal x 3.0° vertical
  - Gimbal Pan (azimuth) and Tilt (elevation)

SIMULATION MODEL ARCHITECTURE NOTE:
This system implements the 2D coarse-alignment optical receiver model:
  - Fixed 640 x 480 sensor pixel resolution.
  - Linear FOV-to-pixels-per-degree mapping (640 px / 4° = 160 px/deg).
  - Assumes planar line-of-sight without depth/range dimensions.
  - No 3D perspective distortion (orthographic window extraction).
  - Platform translation (WASD) moves the terminal base position (x, y).
  - Gimbal rotation (QE pan, ZX tilt) steers the optical boresight angles.
"""

from typing import Tuple, Optional
import math
import cv2
import numpy as np


def calculate_pixels_per_degree(
    output_width: int = 640,
    output_height: int = 480,
    horizontal_fov: float = 4.0,
    vertical_fov: float = 3.0,
) -> Tuple[float, float]:
    """
    Calculate the spatial sampling density (pixels per degree) for both axes.

    For SIH baseline:
      640 px / 4.0 deg = 160 px/deg
      480 px / 3.0 deg = 160 px/deg
    """
    ppd_x = output_width / max(1e-5, horizontal_fov)
    ppd_y = output_height / max(1e-5, vertical_fov)
    return ppd_x, ppd_y


def compute_boresight_center(
    camera_pos: Tuple[float, float],
    pan_deg: float,
    tilt_deg: float,
    pixels_per_deg: Tuple[float, float],
) -> Tuple[float, float]:
    """
    Compute the world coordinate (cx, cy) where the camera boresight points.

    Args:
        camera_pos: Base (x, y) platform position in world coordinates.
        pan_deg: Gimbal azimuth angle in degrees (positive = pan right).
        tilt_deg: Gimbal elevation angle in degrees (positive = tilt up).
        pixels_per_deg: (ppd_x, ppd_y) scale factors.

    Returns:
        Tuple[float, float]: Boresight center in world coordinates.
    """
    x_base, y_base = camera_pos
    ppd_x, ppd_y = pixels_per_deg

    # Pan shifts line of sight horizontally (+pan = right)
    cx = x_base + pan_deg * ppd_x

    # Tilt shifts line of sight vertically (+tilt = up in space, so -y in image coords)
    cy = y_base - tilt_deg * ppd_y

    return cx, cy


def compute_fov_corners(
    boresight: Tuple[float, float],
    fov_size: Tuple[float, float],
    rotation_deg: float = 0.0,
) -> np.ndarray:
    """
    Compute the 4 polygon vertices of the camera FOV in world coordinates.

    Args:
        boresight: (cx, cy) boresight center in world pixels.
        fov_size: (width, height) of FOV footprint in world pixels (e.g. 640, 480).
        rotation_deg: In-plane rotation/roll angle in degrees.

    Returns:
        np.ndarray: Array of shape (4, 2) with (x, y) coordinates of corners:
                    [Top-Left, Top-Right, Bottom-Right, Bottom-Left].
    """
    cx, cy = boresight
    w, h = fov_size
    half_w = w / 2.0
    half_h = h / 2.0

    # Corners relative to boresight center
    local_corners = np.array([
        [-half_w, -half_h],
        [+half_w, -half_h],
        [+half_w, +half_h],
        [-half_w, +half_h],
    ], dtype=np.float32)

    if abs(rotation_deg) > 1e-4:
        rad = math.radians(rotation_deg)
        cos_r = math.cos(rad)
        sin_r = math.sin(rad)
        rot_matrix = np.array([
            [cos_r, -sin_r],
            [sin_r,  cos_r],
        ], dtype=np.float32)
        rotated_corners = local_corners @ rot_matrix.T
    else:
        rotated_corners = local_corners

    world_corners = rotated_corners + np.array([cx, cy], dtype=np.float32)
    return world_corners


def extract_camera_sensor_view(
    world_canvas: np.ndarray,
    boresight: Tuple[float, float],
    output_size: Tuple[int, int] = (640, 480),
    rotation_deg: float = 0.0,
) -> np.ndarray:
    """
    Extract the 640 x 480 camera view from the 2000 x 2000 virtual world.
    Uses sub-pixel affine transformation so the crop is seamless and robust
    even if the camera view partially overlaps world boundaries.

    Args:
        world_canvas: Full 2000 x 2000 x 3 image of the simulation world.
        boresight: (cx, cy) optical center in world coordinates.
        output_size: (width, height) of the camera sensor (default: 640 x 480).
        rotation_deg: Camera roll / in-plane rotation in degrees.

    Returns:
        np.ndarray: Sensor image of shape (output_height, output_width, 3).
    """
    out_w, out_h = output_size
    cx, cy = boresight

    # Source center is the boresight in the world
    # Target center is the center of the camera output sensor (out_w / 2, out_h / 2)
    center = (float(cx), float(cy))
    scale = 1.0  # 1:1 scale (640x480 world area -> 640x480 sensor)

    # Compute OpenCV affine rotation matrix centered at boresight
    M = cv2.getRotationMatrix2D(center, rotation_deg, scale)

    # Shift center from (cx, cy) to (out_w / 2, out_h / 2)
    M[0, 2] += (out_w / 2.0) - cx
    M[1, 2] += (out_h / 2.0) - cy

    # Warp world canvas into camera sensor image.
    # Pixels outside world boundaries are filled with black (0, 0, 0)
    camera_view = cv2.warpAffine(
        world_canvas,
        M,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    return camera_view


def world_to_sensor_coordinates(
    target_world_pos: Tuple[float, float],
    boresight: Tuple[float, float],
    output_size: Tuple[int, int] = (640, 480),
    rotation_deg: float = 0.0,
) -> Tuple[float, float]:
    """
    Transform a world coordinate (Xw, Yw) into camera sensor pixel coordinates (u, v).

    Sensor coordinates:
      (0, 0) = top-left of the 640 x 480 camera view.
      (320, 240) = optical boresight center.
    """
    xw, yw = target_world_pos
    cx, cy = boresight
    out_w, out_h = output_size

    dx = xw - cx
    dy = yw - cy

    if abs(rotation_deg) > 1e-4:
        rad = math.radians(-rotation_deg)  # Inverse rotation for coordinates
        cos_r = math.cos(rad)
        sin_r = math.sin(rad)
        rx = dx * cos_r - dy * sin_r
        ry = dx * sin_r + dy * cos_r
    else:
        rx = dx
        ry = dy

    u = rx + (out_w / 2.0)
    v = ry + (out_h / 2.0)

    return float(u), float(v)


def is_target_inside_fov(
    target_world_pos: Tuple[float, float],
    boresight: Tuple[float, float],
    output_size: Tuple[int, int] = (640, 480),
    margin: float = 0.0,
) -> bool:
    """
    Check if the target position is currently visible inside the camera's FOV.
    """
    u, v = world_to_sensor_coordinates(target_world_pos, boresight, output_size)
    out_w, out_h = output_size
    return (-margin <= u < out_w + margin) and (-margin <= v < out_h + margin)
