"""
Unit tests for AI-VISTA Step 4: Geometric Validation Module.
"""

import sys
import math
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.simulation.environment import VirtualEnvironment
from src.simulation.target import BeaconTarget
from src.camera.virtual_camera import VirtualCamera
from src.simulation.renderer import EnvironmentRenderer
from src.validation.geometric_validation import GeometricValidator, run_geometric_validation


def test_centered_beacon_zero_error():
    validator = GeometricValidator(output_resolution=(640, 480))
    cam = VirtualCamera(initial_position=(1000.0, 1000.0), pan=0.0, tilt=0.0)
    beacon = (1000.0, 1000.0)

    res = validator.compute_analytical_error(cam, beacon)
    assert res["inside_fov"] is True
    assert math.isclose(res["error_x"], 0.0, abs_tol=1e-3)
    assert math.isclose(res["error_y"], 0.0, abs_tol=1e-3)
    assert math.isclose(res["euclidean_error"], 0.0, abs_tol=1e-3)
    assert res["predicted_sensor"] == (320.0, 240.0)


def test_translated_camera_error():
    validator = GeometricValidator()
    # Move camera right by 50px, up by 30px
    cam = VirtualCamera(initial_position=(1050.0, 970.0), pan=0.0, tilt=0.0)
    beacon = (1000.0, 1000.0)

    res = validator.compute_analytical_error(cam, beacon)
    assert res["inside_fov"] is True
    assert math.isclose(res["error_x"], -50.0, abs_tol=1e-3)
    assert math.isclose(res["error_y"], 30.0, abs_tol=1e-3)
    assert math.isclose(res["euclidean_error"], 58.3095, abs_tol=1e-2)
    assert res["predicted_sensor"] == (270.0, 270.0)


def test_panned_camera_error():
    validator = GeometricValidator()
    # Pan right by 0.5 deg -> 0.5 * 160 = 80 px shift
    cam = VirtualCamera(initial_position=(1000.0, 1000.0), pan=0.5, tilt=0.0)
    beacon = (1000.0, 1000.0)

    res = validator.compute_analytical_error(cam, beacon)
    assert res["inside_fov"] is True
    assert math.isclose(res["error_x"], -80.0, abs_tol=1e-3)
    assert math.isclose(res["error_y"], 0.0, abs_tol=1e-3)
    assert math.isclose(res["euclidean_error"], 80.0, abs_tol=1e-3)
    assert res["predicted_sensor"] == (240.0, 240.0)


def test_tilted_camera_error():
    validator = GeometricValidator()
    # Tilt up by 0.3 deg -> 0.3 * 160 = 48 px shift in y
    cam = VirtualCamera(initial_position=(1000.0, 1000.0), pan=0.0, tilt=0.3)
    beacon = (1000.0, 1000.0)

    res = validator.compute_analytical_error(cam, beacon)
    assert res["inside_fov"] is True
    assert math.isclose(res["error_x"], 0.0, abs_tol=1e-3)
    assert math.isclose(res["error_y"], 48.0, abs_tol=1e-3)
    assert math.isclose(res["euclidean_error"], 48.0, abs_tol=1e-3)
    assert res["predicted_sensor"] == (320.0, 288.0)


def test_outside_fov_detection():
    validator = GeometricValidator()
    cam = VirtualCamera(initial_position=(1500.0, 1500.0), pan=0.0, tilt=0.0)
    beacon = (1000.0, 1000.0)

    res = validator.compute_analytical_error(cam, beacon)
    assert res["inside_fov"] is False
    assert res["predicted_sensor"] == (-180.0, -260.0)


def test_analytical_vs_rendered_discrepancy():
    validator = GeometricValidator(discrepancy_tolerance_px=1.0)
    env = VirtualEnvironment(2000, 2000)
    renderer = EnvironmentRenderer(env)

    cam = VirtualCamera(initial_position=(1050.0, 970.0), pan=0.0, tilt=0.0)
    beacon = (1000.0, 1000.0)

    res = validator.validate_state("B", "Translation test", cam, beacon, env, renderer)
    assert res["agreement_pass"] is True
    assert res["discrepancy_px"] is not None
    assert res["discrepancy_px"] <= 1.0


if __name__ == "__main__":
    test_centered_beacon_zero_error()
    print("PASS: test_centered_beacon_zero_error")
    test_translated_camera_error()
    print("PASS: test_translated_camera_error")
    test_panned_camera_error()
    print("PASS: test_panned_camera_error")
    test_tilted_camera_error()
    print("PASS: test_tilted_camera_error")
    test_outside_fov_detection()
    print("PASS: test_outside_fov_detection")
    test_analytical_vs_rendered_discrepancy()
    print("PASS: test_analytical_vs_rendered_discrepancy")
    print("\nAll validation unit tests passed successfully!")
