"""
Unit Tests for AI-VISTA Step 6A: Continuous Tracking / State Estimation.
Verifies the constant-velocity KalmanTracker and TrackState dataclass.

Tests:
  1. Tracker initialization (unlocked, no position)
  2. First detection acquisition
  3. Prediction (constant-velocity extrapolation)
  4. Measurement update (correction toward detection)
  5. Moving target tracking (converges to true trajectory)
  6. Missed detection handling (predict-only, lock retained)
  7. Lock loss after consecutive misses
  8. Re-acquisition after lock loss
  9. Numerical stability over many frames
  10. No world / camera / ground-truth access (architecture isolation)
  11. Reasonable velocity estimation for constant-velocity motion
  12. step() convenience method equivalence to predict()+update()
  13. General API behavior (return types, independent instances)

All tests use deterministic, hand-crafted DetectionResult inputs --
no unseeded randomness anywhere in this file.
"""

import sys
import math
import inspect
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.detection_result import DetectionResult
from src.tracking.track_state import TrackState
from src.tracking.kalman_tracker import KalmanTracker


def make_detection(x, y, confidence=0.9):
    """Helper: build a deterministic 'detected' DetectionResult."""
    return DetectionResult(
        detected=True,
        center_x=float(x),
        center_y=float(y),
        bbox=(int(x) - 5, int(y) - 5, int(x) + 5, int(y) + 5),
        confidence=confidence,
    )


def make_miss():
    """Helper: build a deterministic 'not detected' DetectionResult."""
    return DetectionResult(detected=False, confidence=0.0)


# ---------------------------------------------------------------------
# 1. Tracker initialization
# ---------------------------------------------------------------------
def test_tracker_initial_state_unlocked():
    tracker = KalmanTracker()
    state = tracker.get_state()

    assert isinstance(state, TrackState)
    assert state.locked is False
    assert state.position is None
    assert state.velocity == (0.0, 0.0)
    assert state.consecutive_misses == 0
    assert state.frames_tracked == 0
    assert tracker.locked is False
    assert tracker.position is None


# ---------------------------------------------------------------------
# 2. First detection acquisition
# ---------------------------------------------------------------------
def test_first_detection_acquires_lock():
    tracker = KalmanTracker()
    detection = make_detection(100.0, 200.0)

    state = tracker.update(detection)

    assert state.locked is True
    assert tracker.locked is True
    assert state.position == (100.0, 200.0)
    assert state.velocity == (0.0, 0.0)  # unknown at acquisition
    assert state.frames_tracked == 1
    assert state.consecutive_misses == 0


# ---------------------------------------------------------------------
# 3. Prediction (constant-velocity extrapolation)
# ---------------------------------------------------------------------
def test_predict_moves_position_using_velocity():
    tracker = KalmanTracker(process_noise_std=1.0, measurement_noise_std=1.0)

    # Feed two detections 1 second apart to establish a clear velocity.
    tracker.update(make_detection(0.0, 0.0))
    tracker.predict(1.0)
    state = tracker.update(make_detection(10.0, 0.0))

    assert state.velocity[0] > 0.0  # moving in +x

    # Now predict forward with no measurement: position should extrapolate
    # further in the direction of the estimated velocity.
    pre_predict_x = tracker.position[0]
    predicted_state = tracker.predict(1.0)

    assert predicted_state.x > pre_predict_x


# ---------------------------------------------------------------------
# 4. Measurement update (correction toward detection)
# ---------------------------------------------------------------------
def test_update_corrects_prediction_towards_measurement():
    tracker = KalmanTracker(process_noise_std=1.0, measurement_noise_std=1.0)
    tracker.update(make_detection(50.0, 50.0))

    # Predict with no motion assumed yet (velocity ~0), so the predicted
    # position stays near (50, 50).
    tracker.predict(1.0)
    pos_before_update = tracker.position

    # New measurement arrives further away -- update should pull the
    # estimate toward it (not jump exactly there, since it's a filter).
    state = tracker.update(make_detection(70.0, 50.0))

    assert state.x > pos_before_update[0]
    assert state.x < 70.0 + 1e-6  # shouldn't overshoot past the measurement


# ---------------------------------------------------------------------
# 5. Moving target tracking (converges to true trajectory)
# ---------------------------------------------------------------------
def test_moving_target_tracking_converges():
    """Simulate a target moving at a constant 20 px/s in x, 5 px/s in y."""
    tracker = KalmanTracker(process_noise_std=2.0, measurement_noise_std=2.0)

    dt = 0.1
    vx_true, vy_true = 20.0, 5.0
    x0, y0 = 0.0, 0.0

    true_positions = []
    for i in range(30):
        t = (i + 1) * dt
        true_positions.append((x0 + vx_true * t, y0 + vy_true * t))

    final_state = None
    for (tx, ty) in true_positions:
        det = make_detection(tx, ty)
        final_state = tracker.step(det, dt)

    assert final_state.locked is True
    last_true_x, last_true_y = true_positions[-1]

    # After many consistent measurements the filter should be tracking
    # closely (well within a few pixels).
    assert abs(final_state.x - last_true_x) < 5.0
    assert abs(final_state.y - last_true_y) < 5.0


# ---------------------------------------------------------------------
# 6. Missed detection handling (predict-only, lock retained)
# ---------------------------------------------------------------------
def test_missed_detection_predicts_without_measurement():
    tracker = KalmanTracker(max_consecutive_misses=5)
    tracker.update(make_detection(10.0, 10.0))
    tracker.predict(1.0)
    tracker.update(make_detection(20.0, 10.0))  # establishes +x velocity

    pos_before_miss = tracker.position

    # A single missed detection should NOT drop the lock, and the position
    # should still be updated via prediction alone.
    tracker.predict(1.0)
    state = tracker.update(make_miss())

    assert state.locked is True
    assert state.consecutive_misses == 1
    assert state.x > pos_before_miss[0]  # extrapolated forward


# ---------------------------------------------------------------------
# 7. Lock loss after consecutive misses
# ---------------------------------------------------------------------
def test_lock_lost_after_consecutive_misses():
    tracker = KalmanTracker(max_consecutive_misses=3)
    tracker.update(make_detection(0.0, 0.0))

    state = None
    for _ in range(3):
        tracker.predict(1.0)
        state = tracker.update(make_miss())
        assert state.locked is True  # still within tolerance

    # One more miss exceeds max_consecutive_misses -> lock should drop.
    tracker.predict(1.0)
    state = tracker.update(make_miss())

    assert state.locked is False
    assert tracker.locked is False
    assert tracker.position is None


# ---------------------------------------------------------------------
# 8. Re-acquisition after lock loss
# ---------------------------------------------------------------------
def test_reacquisition_after_lock_loss():
    tracker = KalmanTracker(max_consecutive_misses=2)
    tracker.update(make_detection(0.0, 0.0))

    # Force lock loss.
    for _ in range(3):
        tracker.predict(1.0)
        tracker.update(make_miss())
    assert tracker.locked is False

    # A fresh detection should re-acquire the target from scratch.
    state = tracker.update(make_detection(500.0, 400.0))

    assert state.locked is True
    assert state.position == (500.0, 400.0)
    assert state.velocity == (0.0, 0.0)  # velocity resets on re-acquisition
    assert state.frames_tracked == 1


# ---------------------------------------------------------------------
# 9. Numerical stability over many frames
# ---------------------------------------------------------------------
def test_numerical_stability_over_many_frames():
    tracker = KalmanTracker(process_noise_std=3.0, measurement_noise_std=2.0)
    dt = 0.05

    for i in range(2000):
        t = i * dt
        # Deterministic gentle oscillation + drift -- exercises the filter
        # across many predict/update cycles without ever using randomness.
        x = 100.0 + 30.0 * t + 10.0 * math.sin(t)
        y = 200.0 - 5.0 * t + 4.0 * math.cos(t)

        # Every 17th frame is a deliberate, deterministic miss to also
        # exercise the miss-handling path during the stability run.
        if i % 17 == 0:
            det = make_miss()
        else:
            det = make_detection(x, y)

        state = tracker.step(det, dt)

        assert math.isfinite(state.vx)
        assert math.isfinite(state.vy)
        if state.position is not None:
            assert math.isfinite(state.x)
            assert math.isfinite(state.y)

    # After a long, mostly-consistent run the tracker should still be
    # locked and producing finite, sane values.
    final_state = tracker.get_state()
    assert final_state.locked is True
    assert math.isfinite(final_state.x)
    assert math.isfinite(final_state.y)


# ---------------------------------------------------------------------
# 10. No world / camera / ground-truth access (architecture isolation)
# ---------------------------------------------------------------------
def test_no_world_or_camera_ground_truth_access():
    """
    Static check: the tracking module source must never reference
    forbidden ground-truth / camera / world concepts, and must not import
    any of the simulation or camera packages.
    """
    forbidden_terms = [
        "VirtualEnvironment",
        "VirtualCamera",
        "BeaconTarget",
        "target_world_pos",
        "camera_position",
        "world_size",
        "src.simulation",
        "src.camera",
    ]

    for module in (
        __import__("src.tracking.kalman_tracker", fromlist=["*"]),
        __import__("src.tracking.track_state", fromlist=["*"]),
    ):
        source = inspect.getsource(module)
        for term in forbidden_terms:
            assert term not in source, f"Forbidden term '{term}' found in {module.__name__}"

    # The tracker's only project-internal dependency should be the
    # detection package (for DetectionResult) and its own tracking package.
    import src.tracking.kalman_tracker as kt

    module_names = {getattr(m, "__name__", "") for m in vars(kt).values() if inspect.ismodule(m)}
    for name in module_names:
        if name.startswith("src."):
            assert name.startswith("src.detection") or name.startswith("src.tracking"), (
                f"Unexpected internal dependency: {name}"
            )


# ---------------------------------------------------------------------
# 11. Reasonable velocity estimation for constant-velocity motion
# ---------------------------------------------------------------------
def test_velocity_estimate_reasonable_for_constant_velocity_motion():
    tracker = KalmanTracker(process_noise_std=1.0, measurement_noise_std=1.0)
    dt = 0.1
    vx_true, vy_true = 15.0, -8.0

    x, y = 0.0, 0.0
    state = None
    for _ in range(40):
        x += vx_true * dt
        y += vy_true * dt
        state = tracker.step(make_detection(x, y), dt)

    assert state is not None
    # Velocity estimate should converge close to the true constant velocity.
    assert abs(state.vx - vx_true) < 2.0
    assert abs(state.vy - vy_true) < 2.0


# ---------------------------------------------------------------------
# 12. step() convenience method equivalence to predict()+update()
# ---------------------------------------------------------------------
def test_step_convenience_method_equivalent_to_predict_then_update():
    tracker_a = KalmanTracker(process_noise_std=2.0, measurement_noise_std=2.0)
    tracker_b = KalmanTracker(process_noise_std=2.0, measurement_noise_std=2.0)

    detections = [make_detection(0.0, 0.0), make_detection(5.0, 3.0), make_detection(11.0, 5.0)]
    dt = 0.2

    for det in detections:
        tracker_a.predict(dt)
        tracker_a.update(det)

        tracker_b.step(det, dt)

    state_a = tracker_a.get_state()
    state_b = tracker_b.get_state()

    assert state_a.locked == state_b.locked
    assert math.isclose(state_a.x, state_b.x, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(state_a.y, state_b.y, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(state_a.vx, state_b.vx, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(state_a.vy, state_b.vy, rel_tol=1e-9, abs_tol=1e-9)


# ---------------------------------------------------------------------
# 13. General API behavior (return types, independent instances)
# ---------------------------------------------------------------------
def test_api_return_types_and_instance_independence():
    tracker = KalmanTracker()

    predict_result = tracker.predict(0.1)
    assert isinstance(predict_result, TrackState)

    update_result = tracker.update(make_detection(1.0, 1.0))
    assert isinstance(update_result, TrackState)

    step_result = tracker.step(make_detection(2.0, 2.0), 0.1)
    assert isinstance(step_result, TrackState)

    # get_state() must return an independent snapshot: mutating it must not
    # affect the tracker's internal state.
    snapshot = tracker.get_state()
    snapshot.x = -9999.0
    assert tracker.position[0] != -9999.0

    # Two independently constructed trackers must not share state.
    other = KalmanTracker()
    assert other.locked is False
    assert other.position is None
    assert tracker.locked is True
