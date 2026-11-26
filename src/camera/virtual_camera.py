"""
AI-VISTA: Virtual Camera Module
Problem Statement: SIH26169 (Smart India Hackathon 2026)

Implements the movable virtual camera and optical FOV system.
Captures a 640 x 480 view from the 2000 x 2000 virtual environment with:
  - Output Resolution: 640 x 480 pixels
  - Angular FOV: 4.0° horizontal x 3.0° vertical
  - Gimbal Pan (azimuth) and Tilt (elevation)
  - Maximum Pan/Tilt speed constraint: 5.0 deg/s (enforced via dt)
  - Gimbal Pan/Tilt angular limits: +/-45.0 degrees

SIMULATION MODEL ARCHITECTURE NOTE:
This camera represents the 2D coarse-alignment optical receiver model:
  - Uses a fixed 640 x 480 sensor pixel grid.
  - Linear FOV-to-pixels-per-degree mapping (e.g., 640 px / 4.0° = 160 px/deg).
  - No depth/range dimension (planar line-of-sight approximation).
  - No 3D perspective distortion (orthographic window extraction).
  - Terminal base movement (WASD) translates platform position across the world.
  - Gimbal actuation (QE for pan, ZX for tilt) steers optical boresight angles.
"""

from typing import Tuple, Optional
import numpy as np

from src.camera.projection import (
    calculate_pixels_per_degree,
    compute_boresight_center,
    compute_fov_corners,
    extract_camera_sensor_view,
    world_to_sensor_coordinates,
    is_target_inside_fov,
)


class VirtualCamera:
    """
    Simulates the optical receiver terminal camera on a movable pan/tilt gimbal.
    """

    def __init__(
        self,
        world_size: Tuple[int, int] = (2000, 2000),
        initial_position: Tuple[float, float] = (1000.0, 1000.0),
        output_resolution: Tuple[int, int] = (640, 480),
        horizontal_fov: float = 4.0,
        vertical_fov: float = 3.0,
        pan: float = 0.0,
        tilt: float = 0.0,
        rotation: float = 0.0,
        move_speed: float = 25.0,
        pan_tilt_speed: float = 0.5,
        max_pan_tilt_rate: float = 5.0,
        pan_limits: Tuple[float, float] = (-45.0, 45.0),
        tilt_limits: Tuple[float, float] = (-45.0, 45.0),
    ):
        """
        Initialize the Virtual Camera with SIH baseline parameters.

        Args:
            world_size: (width, height) of the virtual world in pixels (default: 2000x2000).
            initial_position: (x, y) base position in world coordinates (default: 1000, 1000).
            output_resolution: (width, height) of sensor frame in pixels (default: 640x480).
            horizontal_fov: Angular horizontal field of view in degrees (default: 4.0°).
            vertical_fov: Angular vertical field of view in degrees (default: 3.0°).
            pan: Initial gimbal azimuth angle in degrees (default: 0.0°).
            tilt: Initial gimbal elevation angle in degrees (default: 0.0°).
            rotation: In-plane sensor roll/rotation angle in degrees (default: 0.0°).
            move_speed: Translational step speed in pixels (default: 25.0).
            pan_tilt_speed: Angular step speed in degrees (default: 0.5°).
            max_pan_tilt_rate: Physical rate limit in degrees/sec (SIH target: 5.0°/s).
            pan_limits: (min_pan, max_pan) allowed gimbal azimuth angles in degrees (default: +/-45°).
            tilt_limits: (min_tilt, max_tilt) allowed gimbal elevation angles in degrees (default: +/-45°).
        """
        self.world_w, self.world_h = world_size
        self.out_w, self.out_h = output_resolution
        self.h_fov = float(horizontal_fov)
        self.v_fov = float(vertical_fov)

        # Base platform position (x, y) - moved via WASD
        self.x = float(initial_position[0])
        self.y = float(initial_position[1])

        # Angular travel limits
        self.min_pan, self.max_pan = float(pan_limits[0]), float(pan_limits[1])
        self.min_tilt, self.max_tilt = float(tilt_limits[0]), float(tilt_limits[1])

        # Gimbal angles - clamped to limits
        self.pan = max(self.min_pan, min(self.max_pan, float(pan)))
        self.tilt = max(self.min_tilt, min(self.max_tilt, float(tilt)))
        self.rotation = float(rotation)

        # Speed configurations & physical constraints
        self.move_speed = float(move_speed)
        self.pan_tilt_speed = float(pan_tilt_speed)
        self.max_pan_tilt_rate = float(max_pan_tilt_rate)

        # Precompute spatial density (pixels per degree)
        self._update_geometry()

    def _update_geometry(self) -> None:
        """Update pixels-per-degree and FOV footprint dimensions."""
        self.ppd_x, self.ppd_y = calculate_pixels_per_degree(
            output_width=self.out_w,
            output_height=self.out_h,
            horizontal_fov=self.h_fov,
            vertical_fov=self.v_fov,
        )
        self.fov_w = self.out_w
        self.fov_h = self.out_h

    def move(self, dx: float, dy: float) -> None:
        """
        Move the terminal base position by (dx, dy) pixels (WASD controls).
        Clamps to remain inside world bounds.
        """
        self.x = max(0.0, min(float(self.world_w), self.x + dx))
        self.y = max(0.0, min(float(self.world_h), self.y + dy))

    def set_position(self, x: float, y: float) -> None:
        """Set absolute base position in world coordinates."""
        self.x = max(0.0, min(float(self.world_w), float(x)))
        self.y = max(0.0, min(float(self.world_h), float(y)))

    def change_pan(self, d_pan: float, dt: Optional[float] = None) -> None:
        """
        Adjust gimbal pan (azimuth) angle with rate limiting and physical limits.
        Positive = pan right, Negative = pan left (QE controls).

        Args:
            d_pan: Desired angular increment in degrees.
            dt: Optional elapsed time in seconds to enforce max_pan_tilt_rate.
        """
        delta = float(d_pan)
        if dt is not None and dt > 0:
            max_delta = self.max_pan_tilt_rate * dt
            delta = max(-max_delta, min(max_delta, delta))

        new_pan = self.pan + delta
        self.pan = max(self.min_pan, min(self.max_pan, new_pan))

    def change_tilt(self, d_tilt: float, dt: Optional[float] = None) -> None:
        """
        Adjust gimbal tilt (elevation) angle with rate limiting and physical limits.
        Positive = tilt up, Negative = tilt down (ZX controls).

        Args:
            d_tilt: Desired angular increment in degrees.
            dt: Optional elapsed time in seconds to enforce max_pan_tilt_rate.
        """
        delta = float(d_tilt)
        if dt is not None and dt > 0:
            max_delta = self.max_pan_tilt_rate * dt
            delta = max(-max_delta, min(max_delta, delta))

        new_tilt = self.tilt + delta
        self.tilt = max(self.min_tilt, min(self.max_tilt, new_tilt))

    def set_pan(self, pan: float) -> None:
        """Set absolute pan angle, clamped to configured limits."""
        self.pan = max(self.min_pan, min(self.max_pan, float(pan)))

    def set_tilt(self, tilt: float) -> None:
        """Set absolute tilt angle, clamped to configured limits."""
        self.tilt = max(self.min_tilt, min(self.max_tilt, float(tilt)))

    def change_rotation(self, d_rot: float) -> None:
        """Adjust in-plane sensor roll/rotation angle in degrees."""
        self.rotation = (self.rotation + float(d_rot)) % 360.0


    def get_boresight(self) -> Tuple[float, float]:
        """
        Get the current optical boresight (center of the FOV) in world coordinates.
        Combines base position + pan/tilt angular offsets.
        """
        return compute_boresight_center(
            camera_pos=(self.x, self.y),
            pan_deg=self.pan,
            tilt_deg=self.tilt,
            pixels_per_deg=(self.ppd_x, self.ppd_y),
        )

    def get_fov_corners(self) -> np.ndarray:
        """
        Get the 4 corner points of the camera FOV rectangle in world coordinates.
        Returns array of shape (4, 2).
        """
        boresight = self.get_boresight()
        return compute_fov_corners(
            boresight=boresight,
            fov_size=(self.fov_w, self.fov_h),
            rotation_deg=self.rotation,
        )

    def get_camera_view(self, world_canvas: np.ndarray) -> np.ndarray:
        """
        Extract the 640 x 480 sensor frame from the 2000 x 2000 world canvas.

        Args:
            world_canvas: 2000 x 2000 x 3 image of the complete simulation world.

        Returns:
            np.ndarray: 640 x 480 x 3 sensor frame.
        """
        boresight = self.get_boresight()
        return extract_camera_sensor_view(
            world_canvas=world_canvas,
            boresight=boresight,
            output_size=(self.out_w, self.out_h),
            rotation_deg=self.rotation,
        )

    def is_target_in_fov(self, target_world_pos: Tuple[float, float]) -> bool:
        """Check whether the beacon target is inside the current camera FOV."""
        boresight = self.get_boresight()
        return is_target_inside_fov(
            target_world_pos=target_world_pos,
            boresight=boresight,
            output_size=(self.out_w, self.out_h),
        )

    def target_sensor_coordinates(self, target_world_pos: Tuple[float, float]) -> Tuple[float, float]:
        """
        Compute the beacon's coordinates (u, v) on the 640 x 480 camera sensor.
        (320, 240) represents the center/boresight.
        """
        boresight = self.get_boresight()
        return world_to_sensor_coordinates(
            target_world_pos=target_world_pos,
            boresight=boresight,
            output_size=(self.out_w, self.out_h),
            rotation_deg=self.rotation,
        )

    def reset_angles(self) -> None:
        """Reset pan, tilt, and rotation angles back to zero."""
        self.pan = 0.0
        self.tilt = 0.0
        self.rotation = 0.0

    def __repr__(self) -> str:
        bs_x, bs_y = self.get_boresight()
        return (
            f"VirtualCamera(pos=({self.x:.1f}, {self.y:.1f}), "
            f"boresight=({bs_x:.1f}, {bs_y:.1f}), "
            f"pan={self.pan:.2f}°, tilt={self.tilt:.2f}°, "
            f"FOV={self.h_fov}°x{self.v_fov}°, res={self.out_w}x{self.out_h})"
        )
