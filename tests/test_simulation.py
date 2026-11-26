"""
Unit tests for AI-VISTA Step 2: Virtual Environment & Beacon Simulation.
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import math
import numpy as np

from src.simulation.environment import VirtualEnvironment
from src.simulation.target import BeaconTarget
from src.simulation.motion import (
    StraightLineMotion,
    CircularMotion,
    Figure8Motion,
    RandomMotion,
    create_motion_model,
)
from src.simulation.renderer import EnvironmentRenderer


def test_virtual_environment():
    env = VirtualEnvironment(width=2000, height=2000)
    w, h = env.get_dimensions()
    assert w == 2000
    assert h == 2000
    assert env.is_within_bounds(1000, 1000)
    assert not env.is_within_bounds(-5, 500)
    assert not env.is_within_bounds(2005, 500)

    canvas = env.create_canvas()
    assert canvas.shape == (2000, 2000, 3)
    assert canvas.dtype == np.uint8


def test_beacon_target_initialization():
    target = BeaconTarget(initial_position=(500, 600), size=10, shape="square")
    assert target.get_position() == (500.0, 600.0)
    assert target.size == 10
    assert target.shape == "square"

    xmin, ymin, xmax, ymax = target.get_bounding_box()
    assert (xmax - xmin) == 10
    assert (ymax - ymin) == 10
    assert (xmin + xmax) / 2.0 == 500.0
    assert (ymin + ymax) / 2.0 == 600.0


def test_straight_line_motion():
    motion = StraightLineMotion(speed=100.0, angle_degrees=0.0, world_size=(2000, 2000))
    x, y = motion.update(current_pos=(500.0, 500.0), dt=0.1)
    assert math.isclose(x, 510.0, abs_tol=0.1)
    assert math.isclose(y, 500.0, abs_tol=0.1)


def test_circular_motion():
    center = (1000.0, 1000.0)
    radius = 200.0
    motion = CircularMotion(center=center, radius=radius, angular_speed=1.0)
    motion.reset()
    x, y = motion.update(current_pos=center, dt=math.pi / 2.0)
    # At t = pi/2 rad, cos(t) = 0, sin(t) = 1 -> (1000, 1200)
    assert math.isclose(x, 1000.0, abs_tol=1.0)
    assert math.isclose(y, 1200.0, abs_tol=1.0)


def test_figure8_motion():
    center = (1000.0, 1000.0)
    motion = Figure8Motion(center=center, amplitude_x=300.0, amplitude_y=200.0, frequency=0.5)
    motion.reset()
    # Initial position at t=0 should be center
    x0, y0 = motion.update(current_pos=center, dt=0.0)
    assert math.isclose(x0, 1000.0, abs_tol=0.1)
    assert math.isclose(y0, 1000.0, abs_tol=0.1)

    # After step, beacon should move smoothly
    x1, y1 = motion.update(current_pos=(x0, y0), dt=0.1)
    assert (x1, y1) != (x0, y0)


def test_random_motion():
    motion = RandomMotion(world_size=(2000, 2000), seed=42)
    pos = (1000.0, 1000.0)
    for _ in range(50):
        pos = motion.update(current_pos=pos, dt=1.0 / 30.0)
        assert 0 <= pos[0] <= 2000
        assert 0 <= pos[1] <= 2000


def test_environment_renderer():
    env = VirtualEnvironment(width=2000, height=2000)
    target = BeaconTarget(initial_position=(1000, 1000), size=10)
    renderer = EnvironmentRenderer(environment=env, display_size=(800, 800))
    frame = renderer.render_frame(target=target, motion_mode="circular", frame_idx=1, fps=30.0)
    assert frame.shape == (2000, 2000, 3)
    assert frame.dtype == np.uint8

    # Check beacon spot is non-zero (drawn with white color)
    xmin, ymin, xmax, ymax = target.get_bounding_box()
    spot_region = frame[ymin:ymax, xmin:xmax]
    assert np.all(spot_region == 255)


if __name__ == "__main__":
    test_virtual_environment()
    print("PASS: test_virtual_environment")
    test_beacon_target_initialization()
    print("PASS: test_beacon_target_initialization")
    test_straight_line_motion()
    print("PASS: test_straight_line_motion")
    test_circular_motion()
    print("PASS: test_circular_motion")
    test_figure8_motion()
    print("PASS: test_figure8_motion")
    test_random_motion()
    print("PASS: test_random_motion")
    test_environment_renderer()
    print("PASS: test_environment_renderer")
    print("\nAll unit tests passed successfully!")
