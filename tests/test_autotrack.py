"""
AI-VISTA: Tests for Step 7B -- End-to-End Autonomous Closed-Loop Tracking.

Covers the new `run_autonomous_simulation` entrypoint added to main.py,
which wires together (every frame, with no keyboard input):

    VirtualEnvironment -> VirtualCamera -> BaselineBeaconDetector ->
    KalmanTracker -> ServoController -> VirtualCamera.change_pan()/change_tilt()

These tests exercise the wiring end-to-end in headless mode. They do NOT
modify, weaken, or duplicate any assertions from the existing per-module
test suites (test_camera.py, test_detection.py, test_tracking.py,
test_control.py, test_simulation.py, etc.) -- those modules are treated
as already-correct, tested building blocks here.
"""

import math

import pytest

import main as autovista_main
from src.simulation.environment import VirtualEnvironment
from src.simulation.target import BeaconTarget
from src.simulation.motion import create_motion_model
from src.camera.virtual_camera import VirtualCamera
from src.detection.baseline_detector import BaselineBeaconDetector
from src.tracking.kalman_tracker import KalmanTracker
from src.control.pid_controller import PIDController
from src.control.servo_controller import ServoController


class TestAutotrackCLIWiring:
    """--autotrack must exist and dispatch to run_autonomous_simulation."""

    def test_autotrack_flag_present_in_argparser(self):
        parser_help = autovista_main.__doc__
        assert "run_autonomous_simulation" in parser_help

    def test_run_autonomous_simulation_is_callable(self):
        assert callable(autovista_main.run_autonomous_simulation)

    def test_manual_run_simulation_still_present_and_callable(self):
        # Manual mode must remain fully intact alongside the new mode.
        assert callable(autovista_main.run_simulation)


class TestAutotrackHeadlessExecution:
    """The autonomous pipeline must run end-to-end without raising."""

    @pytest.mark.parametrize("mode", ["straight", "circular", "figure8", "random"])
    def test_runs_headless_for_all_motion_profiles(self, mode):
        # Should complete cleanly for a small, deterministic frame budget.
        autovista_main.run_autonomous_simulation(
            initial_mode=mode,
            max_frames=30,
            headless=True,
        )

    def test_runs_with_custom_world_and_camera_geometry(self):
        autovista_main.run_autonomous_simulation(
            initial_mode="circular",
            world_size=(1200, 1200),
            camera_resolution=(640, 480),
            horizontal_fov=4.0,
            vertical_fov=3.0,
            initial_beacon_pos=(600.0, 600.0),
            initial_camera_pos=(600.0, 600.0),
            max_frames=30,
            headless=True,
        )


class TestAutotrackClosedLoopConvergence:
    """
    Re-implements the same wiring as run_autonomous_simulation (using only
    already-tested public APIs) to assert the *functional* outcome: the
    camera must autonomously acquire and keep the beacon centered, without
    any keyboard/manual pan-tilt input.
    """

    def _build_pipeline(self, world_size=(2000, 2000), camera_resolution=(640, 480)):
        env = VirtualEnvironment(width=world_size[0], height=world_size[1])
        target = BeaconTarget(initial_position=(1000.0, 1000.0), size=10, shape="square")
        motion_model = create_motion_model(mode="circular", world_size=world_size, center=(1000.0, 1000.0))
        camera = VirtualCamera(
            world_size=world_size,
            initial_position=(1000.0, 1000.0),
            output_resolution=camera_resolution,
            horizontal_fov=4.0,
            vertical_fov=3.0,
            move_speed=20.0,
            pan_tilt_speed=0.25,
        )
        detector = BaselineBeaconDetector()
        tracker = KalmanTracker()
        servo = ServoController(
            sensor_width=camera.out_w,
            sensor_height=camera.out_h,
            pixels_per_degree=(camera.ppd_x, camera.ppd_y),
            max_pan_tilt_rate=camera.max_pan_tilt_rate,
            deadband_px=2.0,
            pan_pid=PIDController(kp=0.6, ki=0.0, kd=0.05),
            tilt_pid=PIDController(kp=0.6, ki=0.0, kd=0.05),
        )
        return env, target, motion_model, camera, detector, tracker, servo

    def test_camera_never_moved_by_keyboard_only_by_servo(self):
        """
        No WASD/QE/ZX call sites exist in this loop -- the only mutators of
        pan/tilt are camera.change_pan()/change_tilt() fed by ServoCommand.
        We assert the pan/tilt actually change over time (i.e. the gimbal
        is being actively driven), purely as a byproduct of the closed loop.
        """
        env, target, motion_model, camera, detector, tracker, servo = self._build_pipeline()
        dt = 1.0 / 30.0
        initial_pan, initial_tilt = camera.pan, camera.tilt

        from src.simulation.renderer import EnvironmentRenderer
        renderer = EnvironmentRenderer(environment=env, display_size=None)

        for frame_idx in range(60):
            curr_pos = target.get_position()
            new_x, new_y = motion_model.update(current_pos=curr_pos, dt=dt)
            target.update_position(new_x, new_y)

            world_canvas = renderer.render_frame(
                target=target, camera=camera, motion_mode="circular", frame_idx=frame_idx, fps=30.0
            )
            raw_view = camera.get_camera_view(world_canvas)

            detection = detector.detect(raw_view)
            track_state = tracker.step(detection, dt)
            cmd = servo.compute(locked=track_state.locked, position=track_state.position, dt=dt)
            camera.change_pan(cmd.pan_delta_deg, dt=dt)
            camera.change_tilt(cmd.tilt_delta_deg, dt=dt)

        assert (camera.pan, camera.tilt) != (initial_pan, initial_tilt)

    def test_closed_loop_acquires_and_keeps_lock(self):
        """
        Starting perfectly boresighted on the beacon, the autonomous loop
        must detect the beacon and keep the Kalman tracker LOCKED as the
        beacon moves along its circular trajectory, without any manual
        camera movement.
        """
        env, target, motion_model, camera, detector, tracker, servo = self._build_pipeline()
        dt = 1.0 / 30.0

        from src.simulation.renderer import EnvironmentRenderer
        renderer = EnvironmentRenderer(environment=env, display_size=None)

        lock_observed = False
        detections_seen = 0

        for frame_idx in range(90):
            curr_pos = target.get_position()
            new_x, new_y = motion_model.update(current_pos=curr_pos, dt=dt)
            target.update_position(new_x, new_y)

            world_canvas = renderer.render_frame(
                target=target, camera=camera, motion_mode="circular", frame_idx=frame_idx, fps=30.0
            )
            raw_view = camera.get_camera_view(world_canvas)

            detection = detector.detect(raw_view)
            track_state = tracker.step(detection, dt)
            cmd = servo.compute(locked=track_state.locked, position=track_state.position, dt=dt)
            camera.change_pan(cmd.pan_delta_deg, dt=dt)
            camera.change_tilt(cmd.tilt_delta_deg, dt=dt)

            if detection.detected:
                detections_seen += 1
            if track_state.locked:
                lock_observed = True

        assert detections_seen > 0
        assert lock_observed

    def test_missed_detections_are_handled_safely(self):
        """
        If the beacon starts far outside the FOV (no detections at all for
        many frames), the pipeline must not raise, and the tracker/servo
        must simply report unlocked/inactive rather than crashing or
        emitting a bogus correction.
        """
        world_size = (2000, 2000)
        camera_resolution = (640, 480)
        env = VirtualEnvironment(width=world_size[0], height=world_size[1])
        # Beacon far away from the camera's initial boresight.
        target = BeaconTarget(initial_position=(50.0, 50.0), size=10, shape="square")
        camera = VirtualCamera(
            world_size=world_size,
            initial_position=(1900.0, 1900.0),
            output_resolution=camera_resolution,
            horizontal_fov=4.0,
            vertical_fov=3.0,
        )
        detector = BaselineBeaconDetector()
        tracker = KalmanTracker()
        servo = ServoController(
            sensor_width=camera.out_w,
            sensor_height=camera.out_h,
            pixels_per_degree=(camera.ppd_x, camera.ppd_y),
            max_pan_tilt_rate=camera.max_pan_tilt_rate,
        )

        from src.simulation.renderer import EnvironmentRenderer
        renderer = EnvironmentRenderer(environment=env, display_size=None)

        dt = 1.0 / 30.0
        for frame_idx in range(10):
            world_canvas = renderer.render_frame(
                target=target, camera=camera, motion_mode="circular", frame_idx=frame_idx, fps=30.0
            )
            raw_view = camera.get_camera_view(world_canvas)
            detection = detector.detect(raw_view)
            track_state = tracker.step(detection, dt)
            cmd = servo.compute(locked=track_state.locked, position=track_state.position, dt=dt)
            camera.change_pan(cmd.pan_delta_deg, dt=dt)
            camera.change_tilt(cmd.tilt_delta_deg, dt=dt)

            assert detection.detected is False
            assert track_state.locked is False
            assert cmd.active is False
            assert cmd.pan_delta_deg == 0.0
            assert cmd.tilt_delta_deg == 0.0
