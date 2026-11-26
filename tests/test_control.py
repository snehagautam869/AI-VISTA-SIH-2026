"""
AI-VISTA: Tests for Step 7A -- Closed-Loop Automatic Camera Control.

Covers:
  - PIDController: proportional/integral/derivative behavior, output
    clamping, dt<=0 safety, reset(), determinism.
  - ServoController: pixel-error-to-pan/tilt sign convention (derived
    from src/camera/projection.py), deadband, rate limiting,
    unlocked/lost-track safety, determinism, and a closed-loop
    convergence simulation.
  - Architectural isolation: the control package must not import any
    world/ground-truth/camera/simulation modules.
"""

import inspect

import pytest

from src.control.pid_controller import PIDController
from src.control.servo_controller import ServoController, ServoCommand
import src.control.pid_controller as pid_module
import src.control.servo_controller as servo_module


SENSOR_W, SENSOR_H = 640, 480
PPD = (160.0, 160.0)  # SIH baseline: 640/4.0 = 160, 480/3.0 = 160


def make_servo(**kwargs):
    defaults = dict(
        sensor_width=SENSOR_W,
        sensor_height=SENSOR_H,
        pixels_per_degree=PPD,
        max_pan_tilt_rate=5.0,
        deadband_px=0.0,
        pan_pid=PIDController(kp=1.0),
        tilt_pid=PIDController(kp=1.0),
    )
    defaults.update(kwargs)
    return ServoController(**defaults)


# ---------------------------------------------------------------------
# PIDController
# ---------------------------------------------------------------------

class TestPIDController:

    def test_zero_error_zero_output(self):
        pid = PIDController(kp=1.0, ki=0.5, kd=0.5)
        assert pid.update(0.0, 0.1) == pytest.approx(0.0)

    def test_proportional_response_scales_with_error_and_kp(self):
        pid_a = PIDController(kp=2.0)
        assert pid_a.update(3.0, 0.1) == pytest.approx(6.0)

        pid_b = PIDController(kp=2.0)
        assert pid_b.update(6.0, 0.1) == pytest.approx(12.0)

    def test_integral_accumulates_over_repeated_updates(self):
        pid = PIDController(kp=0.0, ki=1.0, kd=0.0)
        out1 = pid.update(2.0, 1.0)
        out2 = pid.update(2.0, 1.0)
        out3 = pid.update(2.0, 1.0)
        assert out1 == pytest.approx(2.0)
        assert out2 == pytest.approx(4.0)
        assert out3 == pytest.approx(6.0)

    def test_derivative_reacts_to_change_in_error(self):
        pid = PIDController(kp=0.0, ki=0.0, kd=1.0)
        first = pid.update(0.0, 1.0)
        second = pid.update(5.0, 1.0)
        assert first == pytest.approx(0.0)  # no prior error -> derivative 0
        assert second == pytest.approx(5.0)  # (5 - 0) / 1.0

    def test_output_clamping(self):
        pid = PIDController(kp=10.0, output_limits=(-1.0, 1.0))
        assert pid.update(5.0, 0.1) == pytest.approx(1.0)
        assert pid.update(-5.0, 0.1) == pytest.approx(-1.0)

    def test_dt_le_zero_is_safe_and_skips_integral_derivative(self):
        pid = PIDController(kp=1.0, ki=1.0, kd=1.0)
        # dt <= 0 must not raise, and must not accumulate integral or
        # compute a derivative -- only the proportional term applies.
        out_zero_dt = pid.update(4.0, 0.0)
        assert out_zero_dt == pytest.approx(4.0)  # kp * error only

        out_negative_dt = pid.update(4.0, -1.0)
        assert out_negative_dt == pytest.approx(4.0)

        # Confirm integral truly did not accumulate: a subsequent
        # valid-dt call with zero error should show no residual
        # integral contribution.
        assert pid.update(0.0, 1.0) == pytest.approx(0.0)

    def test_reset_clears_integral_and_derivative_history(self):
        pid = PIDController(kp=0.0, ki=1.0, kd=1.0)
        pid.update(3.0, 1.0)
        pid.update(3.0, 1.0)
        pid.reset()

        fresh = PIDController(kp=0.0, ki=1.0, kd=1.0)
        assert pid.update(3.0, 1.0) == pytest.approx(fresh.update(3.0, 1.0))

    def test_deterministic_output(self):
        pid_a = PIDController(kp=1.5, ki=0.2, kd=0.1)
        pid_b = PIDController(kp=1.5, ki=0.2, kd=0.1)
        errors = [1.0, -2.0, 3.5, 0.0, -1.0]
        outputs_a = [pid_a.update(e, 0.1) for e in errors]
        outputs_b = [pid_b.update(e, 0.1) for e in errors]
        assert outputs_a == pytest.approx(outputs_b)


# ---------------------------------------------------------------------
# ServoController -- sign convention & basic behavior
# ---------------------------------------------------------------------

class TestServoControllerSignConvention:

    def test_zero_image_error_yields_zero_command(self):
        servo = make_servo()
        cmd = servo.compute(locked=True, position=(320.0, 240.0), dt=0.1)
        assert cmd.active is True
        assert cmd.pan_delta_deg == pytest.approx(0.0)
        assert cmd.tilt_delta_deg == pytest.approx(0.0)

    def test_beacon_right_of_center_increases_pan(self):
        servo = make_servo()
        cmd = servo.compute(locked=True, position=(420.0, 240.0), dt=0.1)
        assert cmd.pan_delta_deg > 0.0

    def test_beacon_left_of_center_decreases_pan(self):
        servo = make_servo()
        cmd = servo.compute(locked=True, position=(220.0, 240.0), dt=0.1)
        assert cmd.pan_delta_deg < 0.0

    def test_pan_direction_is_opposite_for_left_vs_right(self):
        servo_r = make_servo()
        servo_l = make_servo()
        cmd_r = servo_r.compute(locked=True, position=(420.0, 240.0), dt=0.1)
        cmd_l = servo_l.compute(locked=True, position=(220.0, 240.0), dt=0.1)
        assert cmd_r.pan_delta_deg > 0.0
        assert cmd_l.pan_delta_deg < 0.0
        assert cmd_r.pan_delta_deg == pytest.approx(-cmd_l.pan_delta_deg)

    def test_beacon_below_center_decreases_tilt(self):
        # Derived from projection.py: cy = y_base - tilt*ppd_y, and
        # v = (yw - cy) + h/2. Beacon below center => yw > cy => cy
        # must INCREASE => tilt must DECREASE (since +tilt decreases cy).
        servo = make_servo()
        cmd = servo.compute(locked=True, position=(320.0, 340.0), dt=0.1)
        assert cmd.tilt_delta_deg < 0.0

    def test_beacon_above_center_increases_tilt(self):
        servo = make_servo()
        cmd = servo.compute(locked=True, position=(320.0, 140.0), dt=0.1)
        assert cmd.tilt_delta_deg > 0.0

    def test_tilt_direction_is_opposite_for_above_vs_below(self):
        servo_below = make_servo()
        servo_above = make_servo()
        cmd_below = servo_below.compute(locked=True, position=(320.0, 340.0), dt=0.1)
        cmd_above = servo_above.compute(locked=True, position=(320.0, 140.0), dt=0.1)
        assert cmd_below.tilt_delta_deg < 0.0
        assert cmd_above.tilt_delta_deg > 0.0
        assert cmd_below.tilt_delta_deg == pytest.approx(-cmd_above.tilt_delta_deg)


class TestServoControllerBehavior:

    def test_proportional_response_scales_with_pixel_error(self):
        servo_small = make_servo(pan_pid=PIDController(kp=0.5), tilt_pid=PIDController(kp=0.5))
        servo_large = make_servo(pan_pid=PIDController(kp=0.5), tilt_pid=PIDController(kp=0.5))

        cmd_small = servo_small.compute(locked=True, position=(340.0, 240.0), dt=1.0)
        cmd_large = servo_large.compute(locked=True, position=(360.0, 240.0), dt=1.0)

        # Larger pixel error -> larger (unclamped) pan correction.
        assert cmd_large.pan_delta_deg > cmd_small.pan_delta_deg > 0.0

    def test_output_clamping_via_max_correction_deg(self):
        servo = make_servo(
            pan_pid=PIDController(kp=100.0),
            tilt_pid=PIDController(kp=100.0),
            max_correction_deg=0.2,
            max_pan_tilt_rate=1000.0,  # rate limit large enough not to interfere
        )
        cmd = servo.compute(locked=True, position=(500.0, 240.0), dt=1.0)
        assert cmd.pan_delta_deg == pytest.approx(0.2)

    def test_max_pan_tilt_rate_limiting(self):
        # Huge gain forces the raw PID output far beyond what the
        # physical gimbal rate allows for this dt.
        servo = make_servo(
            pan_pid=PIDController(kp=1000.0),
            tilt_pid=PIDController(kp=1000.0),
            max_pan_tilt_rate=5.0,
        )
        dt = 0.1
        cmd = servo.compute(locked=True, position=(640.0, 240.0), dt=dt)
        expected_max_step = 5.0 * dt  # = 0.5 deg
        assert cmd.pan_delta_deg == pytest.approx(expected_max_step)

    def test_deadband_suppresses_small_errors(self):
        servo = make_servo(deadband_px=10.0)
        cmd = servo.compute(locked=True, position=(325.0, 245.0), dt=0.1)  # 5px, 5px error
        assert cmd.in_deadband is True
        assert cmd.pan_delta_deg == pytest.approx(0.0)
        assert cmd.tilt_delta_deg == pytest.approx(0.0)

    def test_deadband_allows_errors_outside_the_band(self):
        servo = make_servo(deadband_px=10.0)
        cmd = servo.compute(locked=True, position=(350.0, 240.0), dt=0.1)  # 30px error
        assert cmd.in_deadband is False
        assert cmd.pan_delta_deg > 0.0

    def test_unlocked_tracker_produces_safe_zero_command(self):
        servo = make_servo()
        cmd = servo.compute(locked=False, position=(500.0, 100.0), dt=0.1)
        assert cmd.active is False
        assert cmd.pan_delta_deg == pytest.approx(0.0)
        assert cmd.tilt_delta_deg == pytest.approx(0.0)

    def test_lost_track_none_position_produces_safe_zero_command(self):
        servo = make_servo()
        cmd = servo.compute(locked=True, position=None, dt=0.1)
        assert cmd.active is False
        assert cmd.pan_delta_deg == pytest.approx(0.0)
        assert cmd.tilt_delta_deg == pytest.approx(0.0)

    def test_unlock_resets_pid_integral_state(self):
        servo = make_servo(
            pan_pid=PIDController(kp=0.0, ki=1.0),
            tilt_pid=PIDController(kp=0.0, ki=1.0),
        )
        # Build up integral windup while locked.
        servo.compute(locked=True, position=(420.0, 240.0), dt=1.0)
        servo.compute(locked=True, position=(420.0, 240.0), dt=1.0)

        # Losing the lock must reset the integral so it doesn't leak
        # into the next acquisition.
        servo.compute(locked=False, position=None, dt=1.0)

        cmd_after_reacquire = servo.compute(locked=True, position=(420.0, 240.0), dt=1.0)
        fresh_servo = make_servo(
            pan_pid=PIDController(kp=0.0, ki=1.0),
            tilt_pid=PIDController(kp=0.0, ki=1.0),
        )
        cmd_fresh = fresh_servo.compute(locked=True, position=(420.0, 240.0), dt=1.0)
        assert cmd_after_reacquire.pan_delta_deg == pytest.approx(cmd_fresh.pan_delta_deg)

    def test_reset_method_clears_axis_controllers(self):
        servo = make_servo(
            pan_pid=PIDController(kp=0.0, ki=1.0),
            tilt_pid=PIDController(kp=0.0, ki=1.0),
        )
        servo.compute(locked=True, position=(420.0, 240.0), dt=1.0)
        servo.reset()

        fresh_servo = make_servo(
            pan_pid=PIDController(kp=0.0, ki=1.0),
            tilt_pid=PIDController(kp=0.0, ki=1.0),
        )
        cmd_after_reset = servo.compute(locked=True, position=(420.0, 240.0), dt=1.0)
        cmd_fresh = fresh_servo.compute(locked=True, position=(420.0, 240.0), dt=1.0)
        assert cmd_after_reset.pan_delta_deg == pytest.approx(cmd_fresh.pan_delta_deg)

    def test_deterministic_output(self):
        servo_a = make_servo(pan_pid=PIDController(kp=0.7, ki=0.1), tilt_pid=PIDController(kp=0.7, ki=0.1))
        servo_b = make_servo(pan_pid=PIDController(kp=0.7, ki=0.1), tilt_pid=PIDController(kp=0.7, ki=0.1))

        positions = [(400.0, 260.0), (380.0, 250.0), (350.0, 245.0), (330.0, 241.0)]
        results_a = [servo_a.compute(True, p, 0.1) for p in positions]
        results_b = [servo_b.compute(True, p, 0.1) for p in positions]

        for ra, rb in zip(results_a, results_b):
            assert ra.pan_delta_deg == pytest.approx(rb.pan_delta_deg)
            assert ra.tilt_delta_deg == pytest.approx(rb.tilt_delta_deg)

    def test_invalid_sensor_dimensions_raise(self):
        with pytest.raises(ValueError):
            ServoController(sensor_width=0, sensor_height=480, pixels_per_degree=PPD)

    def test_invalid_pixels_per_degree_raise(self):
        with pytest.raises(ValueError):
            ServoController(sensor_width=640, sensor_height=480, pixels_per_degree=(0.0, 160.0))


# ---------------------------------------------------------------------
# Closed-loop convergence simulation
# ---------------------------------------------------------------------

class TestClosedLoopConvergence:

    def test_repeated_commands_drive_error_toward_zero(self):
        """
        Simulate the feedback loop without VirtualCamera: each frame,
        the servo issues a pan correction; per the sign convention
        derived from projection.py, applying `pan_delta_deg` reduces
        the world gap between boresight and beacon by
        `pan_delta_deg * ppd_x` pixels. Verify the tracked sensor
        error shrinks toward zero over repeated iterations.
        """
        servo = make_servo(
            pan_pid=PIDController(kp=0.3),
            tilt_pid=PIDController(kp=0.3),
            max_pan_tilt_rate=50.0,  # generous rate limit for this test
        )
        ppd_x, ppd_y = PPD
        dt = 0.05

        # Beacon starts 150px right and 80px below sensor center.
        offset_x, offset_y = 150.0, 80.0
        initial_error = (offset_x ** 2 + offset_y ** 2) ** 0.5

        for _ in range(60):
            position = (SENSOR_W / 2.0 + offset_x, SENSOR_H / 2.0 + offset_y)
            cmd = servo.compute(locked=True, position=position, dt=dt)

            # Feedback: pan_delta increases cx by pan_delta*ppd_x,
            # closing the (xw - cx) gap by that amount; tilt_delta
            # increases cy by (-tilt_delta)*ppd_y... equivalently the
            # (yw - cy) gap shrinks by -tilt_delta*ppd_y.
            offset_x -= cmd.pan_delta_deg * ppd_x
            offset_y -= (-cmd.tilt_delta_deg) * ppd_y

        final_error = (offset_x ** 2 + offset_y ** 2) ** 0.5
        assert final_error < initial_error * 0.1
        assert final_error < 15.0  # converged to within a small pixel radius


# ---------------------------------------------------------------------
# Architectural isolation: no world / ground-truth / camera coupling
# ---------------------------------------------------------------------

class TestArchitecturalIsolation:

    # Forbidden *import targets* -- checked against actual `import`/
    # `from ... import` statement lines only, not docstrings/comments,
    # since the docstrings intentionally *discuss* these modules while
    # deriving the sign convention without ever importing them.
    FORBIDDEN_IMPORT_TOKENS = [
        "src.simulation",
        "src.camera",
        "src.detection",
        "src.tracking",
        "src.evaluation",
        "src.validation",
        "src.disturbances",
    ]

    @staticmethod
    def _import_lines(source: str):
        return [
            line.strip()
            for line in source.splitlines()
            if line.strip().startswith("import ") or line.strip().startswith("from ")
        ]

    def test_pid_module_has_no_forbidden_imports(self):
        import_lines = self._import_lines(inspect.getsource(pid_module))
        for line in import_lines:
            for token in self.FORBIDDEN_IMPORT_TOKENS:
                assert token not in line

    def test_servo_module_has_no_forbidden_imports(self):
        import_lines = self._import_lines(inspect.getsource(servo_module))
        for line in import_lines:
            for token in self.FORBIDDEN_IMPORT_TOKENS:
                assert token not in line
        # The only intra-project import allowed is the sibling
        # PIDController -- confirming the module's real dependency
        # footprint, not just the absence of forbidden ones.
        assert any("pid_controller" in line for line in import_lines)

    def test_servo_controller_has_no_ground_truth_attributes(self):
        servo = make_servo()
        forbidden_attr_names = {"world", "target", "beacon", "ground_truth", "camera"}
        actual_attrs = {a.lower() for a in vars(servo).keys()}
        assert forbidden_attr_names.isdisjoint(actual_attrs)
