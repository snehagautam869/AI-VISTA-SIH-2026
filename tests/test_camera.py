"""
Unit tests for AI-VISTA Step 3: Virtual Camera & Field-of-View System.
"""

import sys
import math
from pathlib import Path
import numpy as np

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.simulation.environment import VirtualEnvironment
from src.simulation.target import BeaconTarget
from src.camera.virtual_camera import VirtualCamera
from src.camera.projection import (
    calculate_pixels_per_degree,
    compute_boresight_center,
    compute_fov_corners,
    extract_camera_sensor_view,
    world_to_sensor_coordinates,
    is_target_inside_fov,
)


def test_pixels_per_degree():
    ppd_x, ppd_y = calculate_pixels_per_degree(640, 480, 4.0, 3.0)
    assert math.isclose(ppd_x, 160.0, abs_tol=1e-3)
    assert math.isclose(ppd_y, 160.0, abs_tol=1e-3)


def test_virtual_camera_defaults():
    cam = VirtualCamera()
    assert cam.out_w == 640
    assert cam.out_h == 480
    assert cam.h_fov == 4.0
    assert cam.v_fov == 3.0
    assert cam.x == 1000.0
    assert cam.y == 1000.0
    assert cam.pan == 0.0
    assert cam.tilt == 0.0


def test_camera_movement_and_clamping():
    cam = VirtualCamera(world_size=(2000, 2000), initial_position=(1000.0, 1000.0))
    cam.move(50.0, -100.0)
    assert cam.x == 1050.0
    assert cam.y == 900.0

    # Test clamping
    cam.move(2000.0, -2000.0)
    assert cam.x == 2000.0
    assert cam.y == 0.0


def test_camera_pan_tilt_boresight():
    cam = VirtualCamera(initial_position=(1000.0, 1000.0), horizontal_fov=4.0, vertical_fov=3.0)
    # At pan=0, tilt=0, boresight is at camera position
    bs_x, bs_y = cam.get_boresight()
    assert math.isclose(bs_x, 1000.0, abs_tol=1e-2)
    assert math.isclose(bs_y, 1000.0, abs_tol=1e-2)

    # Pan +1.0 deg (right) -> +160 pixels
    cam.change_pan(1.0)
    bs_x, bs_y = cam.get_boresight()
    assert math.isclose(bs_x, 1160.0, abs_tol=1e-2)
    assert math.isclose(bs_y, 1000.0, abs_tol=1e-2)

    # Tilt +1.0 deg (up) -> -160 pixels in screen coordinates
    cam.change_tilt(1.0)
    bs_x, bs_y = cam.get_boresight()
    assert math.isclose(bs_x, 1160.0, abs_tol=1e-2)
    assert math.isclose(bs_y, 840.0, abs_tol=1e-2)


def test_fov_corners():
    cam = VirtualCamera(initial_position=(1000.0, 1000.0))
    corners = cam.get_fov_corners()
    assert corners.shape == (4, 2)
    # Top-Left should be (1000 - 320, 1000 - 240) = (680, 760)
    assert math.isclose(corners[0][0], 680.0, abs_tol=1e-2)
    assert math.isclose(corners[0][1], 760.0, abs_tol=1e-2)
    # Bottom-Right should be (1000 + 320, 1000 + 240) = (1320, 1240)
    assert math.isclose(corners[2][0], 1320.0, abs_tol=1e-2)
    assert math.isclose(corners[2][1], 1240.0, abs_tol=1e-2)


def test_target_visibility_and_coordinates():
    cam = VirtualCamera(initial_position=(1000.0, 1000.0))

    # Point at center of FOV
    assert cam.is_target_in_fov((1000.0, 1000.0))
    u, v = cam.target_sensor_coordinates((1000.0, 1000.0))
    assert math.isclose(u, 320.0, abs_tol=1e-2)
    assert math.isclose(v, 240.0, abs_tol=1e-2)

    # Point near top-left edge of FOV (681, 761)
    assert cam.is_target_in_fov((681.0, 761.0))

    # Point far outside FOV (100, 100)
    assert not cam.is_target_in_fov((100.0, 100.0))


def test_camera_sensor_view_extraction():
    env = VirtualEnvironment(width=2000, height=2000)
    canvas = env.create_canvas()

    cam = VirtualCamera(initial_position=(1000.0, 1000.0))
    sensor_view = cam.get_camera_view(canvas)

    assert sensor_view.shape == (480, 640, 3)
    assert sensor_view.dtype == np.uint8


def test_pan_tilt_rate_limiting():
    cam = VirtualCamera(max_pan_tilt_rate=5.0)  # 5 deg/s
    dt = 0.1  # 100 ms -> max allowed increment = 5.0 * 0.1 = 0.5 deg

    # Requesting 10.0 deg with dt=0.1 should be clamped to 0.5 deg
    cam.change_pan(10.0, dt=dt)
    assert math.isclose(cam.pan, 0.5, abs_tol=1e-3)

    # Requesting -10.0 deg with dt=0.1 should be clamped to -0.5 deg (from 0.5 -> 0.0)
    cam.change_tilt(-10.0, dt=dt)
    assert math.isclose(cam.tilt, -0.5, abs_tol=1e-3)


def test_pan_tilt_limits():
    cam = VirtualCamera(pan_limits=(-45.0, 45.0), tilt_limits=(-45.0, 45.0))

    # Test positive pan limit clamping
    cam.set_pan(60.0)
    assert cam.pan == 45.0

    # Test negative pan limit clamping
    cam.set_pan(-60.0)
    assert cam.pan == -45.0

    # Test incremental pan clamping
    cam.set_pan(44.0)
    cam.change_pan(5.0)
    assert cam.pan == 45.0

    # Test tilt limits
    cam.set_tilt(50.0)
    assert cam.tilt == 45.0
    cam.set_tilt(-50.0)
    assert cam.tilt == -45.0


if __name__ == "__main__":
    test_pixels_per_degree()
    print("PASS: test_pixels_per_degree")
    test_virtual_camera_defaults()
    print("PASS: test_virtual_camera_defaults")
    test_camera_movement_and_clamping()
    print("PASS: test_camera_movement_and_clamping")
    test_camera_pan_tilt_boresight()
    print("PASS: test_camera_pan_tilt_boresight")
    test_fov_corners()
    print("PASS: test_fov_corners")
    test_target_visibility_and_coordinates()
    print("PASS: test_target_visibility_and_coordinates")
    test_camera_sensor_view_extraction()
    print("PASS: test_camera_sensor_view_extraction")
    test_pan_tilt_rate_limiting()
    print("PASS: test_pan_tilt_rate_limiting")
    test_pan_tilt_limits()
    print("PASS: test_pan_tilt_limits")
    print("\nAll camera unit tests passed successfully!")

