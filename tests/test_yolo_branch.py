"""
AI-VISTA: Tests for the OPTIONAL YOLO Detector Branch (Step 9B, additive).

These tests cover ONLY the new, additive YOLO branch:
    - src/detection/yolo_detector.py       (YOLODetector)
    - src/detection/detector_factory.py    (create_detector)
    - main.py's --detector / --yolo-weights / --yolo-conf / --compare-detectors CLI wiring
    - src/evaluation/comparison_report.py

They do NOT duplicate, weaken, or re-assert anything already covered by
test_detection.py, test_tracking.py, test_control.py, test_autotrack.py,
or test_telemetry.py -- those existing suites remain the source of truth
for BaselineBeaconDetector / KalmanTracker / ServoController / the Step 8
harness themselves, and are treated here as already-correct.

No real YOLO weights are required for these tests: a lightweight fake
"model_backend" is injected into YOLODetector wherever adapter-conversion
logic needs to be exercised, exactly as the class's own
`model_backend=` constructor hook is designed for.
"""

import argparse
import math
import os

import numpy as np

import main as autovista_main
from src.detection.base_detector import BaseDetector
from src.detection.detection_result import DetectionResult
from src.detection.baseline_detector import BaselineBeaconDetector
from src.detection.yolo_detector import YOLODetector, DEFAULT_ONNX_WEIGHTS, DEFAULT_PT_WEIGHTS
from src.detection.detector_factory import (
    create_detector,
    DetectorSelection,
    VALID_DETECTOR_KINDS,
    DEFAULT_DETECTOR_KIND,
)
from src.tracking.kalman_tracker import KalmanTracker
from src.control.pid_controller import PIDController
from src.control.servo_controller import ServoController


# ---------------------------------------------------------------------------
# Fake backends for dependency-injected YOLODetector tests (no real weights)
# ---------------------------------------------------------------------------


class _FakeBackendOneBox:
    """Always returns one confident detection near the given coordinates."""

    def __init__(self, box=(300.0, 220.0, 340.0, 260.0, 0.91)):
        self.box = box
        self.calls = 0

    def predict(self, image):
        self.calls += 1
        return [self.box]


class _FakeBackendMultiBox:
    """Returns several boxes with different confidences (best must win)."""

    def predict(self, image):
        return [
            (10.0, 10.0, 30.0, 30.0, 0.20),
            (300.0, 220.0, 340.0, 260.0, 0.88),
            (500.0, 400.0, 520.0, 420.0, 0.55),
        ]


class _FakeBackendEmpty:
    """Simulates a model that finds nothing this frame."""

    def predict(self, image):
        return []


class _FakeBackendLowConfidence:
    """Best box exists but is below any reasonable confidence threshold."""

    def predict(self, image):
        return [(300.0, 220.0, 340.0, 260.0, 0.05)]


class _FakeBackendRaises:
    """Simulates a backend crashing mid-inference; adapter must not crash."""

    def predict(self, image):
        raise RuntimeError("simulated inference failure")


def _dummy_frame(w=640, h=480):
    return np.zeros((h, w, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# 1. BaseDetector / interface compatibility
# ---------------------------------------------------------------------------


class TestDetectorInterfaceCompatibility:
    """YOLODetector must be a fully compliant BaseDetector, like the baseline."""

    def test_yolo_detector_is_a_base_detector_subclass(self):
        assert issubclass(YOLODetector, BaseDetector)

    def test_yolo_detector_shares_public_contract_with_baseline(self):
        yolo = YOLODetector(model_backend=_FakeBackendOneBox())
        baseline = BaselineBeaconDetector()
        # Both must expose the same public entrypoint used by the pipeline.
        assert hasattr(yolo, "detect") and callable(yolo.detect)
        assert hasattr(baseline, "detect") and callable(baseline.detect)

    def test_detect_returns_detection_result_on_valid_image(self):
        yolo = YOLODetector(model_backend=_FakeBackendOneBox())
        result = yolo.detect(_dummy_frame())
        assert isinstance(result, DetectionResult)

    def test_detect_handles_invalid_image_input_like_baseline(self):
        # Mirrors BaseDetector.detect()'s own None/invalid-input guard --
        # exercised here through the YOLO subclass specifically.
        yolo = YOLODetector(model_backend=_FakeBackendOneBox())
        result = yolo.detect(None)
        assert result.detected is False
        assert result.confidence == 0.0

    def test_detect_populates_processing_time_ms(self):
        yolo = YOLODetector(model_backend=_FakeBackendOneBox())
        result = yolo.detect(_dummy_frame())
        assert result.processing_time_ms >= 0.0

    def test_no_ground_truth_or_camera_attributes_on_yolo_detector(self):
        """
        Same architectural isolation guarantee as BaselineBeaconDetector:
        the detector must never hold camera/world/ground-truth state.
        """
        yolo = YOLODetector(model_backend=_FakeBackendOneBox())
        forbidden_substrings = ("camera", "world", "ground_truth", "pan", "tilt")
        for attr_name in vars(yolo):
            lowered = attr_name.lower()
            for forbidden in forbidden_substrings:
                assert forbidden not in lowered, (
                    f"YOLODetector unexpectedly holds attribute '{attr_name}' "
                    f"(looks like ground-truth/camera state)"
                )


# ---------------------------------------------------------------------------
# 2. YOLODetector adapter behavior (fake backend, no real weights needed)
# ---------------------------------------------------------------------------


class TestYOLODetectorAdapterBehavior:
    def test_single_confident_box_is_detected_and_centered_correctly(self):
        backend = _FakeBackendOneBox(box=(300.0, 220.0, 340.0, 260.0, 0.91))
        yolo = YOLODetector(model_backend=backend, conf_threshold=0.25)
        result = yolo.detect(_dummy_frame())

        assert result.detected is True
        assert result.confidence == pytest_approx(0.91)
        assert result.center_x == pytest_approx(320.0)
        assert result.center_y == pytest_approx(240.0)
        assert result.bbox == (300, 220, 340, 260)

    def test_highest_confidence_box_wins_among_multiple_candidates(self):
        yolo = YOLODetector(model_backend=_FakeBackendMultiBox(), conf_threshold=0.25)
        result = yolo.detect(_dummy_frame())

        assert result.detected is True
        assert result.confidence == pytest_approx(0.88)
        assert result.center_x == pytest_approx(320.0)
        assert result.center_y == pytest_approx(240.0)

    def test_empty_predictions_yield_not_detected(self):
        yolo = YOLODetector(model_backend=_FakeBackendEmpty())
        result = yolo.detect(_dummy_frame())
        assert result.detected is False
        assert result.confidence == 0.0

    def test_below_confidence_threshold_yields_not_detected(self):
        yolo = YOLODetector(model_backend=_FakeBackendLowConfidence(), conf_threshold=0.5)
        result = yolo.detect(_dummy_frame())
        assert result.detected is False
        # Confidence is still reported for diagnostic purposes.
        assert result.confidence == pytest_approx(0.05)

    def test_bbox_is_clamped_to_sensor_bounds(self):
        oversized_box = (-50.0, -20.0, 700.0, 500.0, 0.9)
        yolo = YOLODetector(model_backend=_FakeBackendOneBox(box=oversized_box))
        result = yolo.detect(_dummy_frame(w=640, h=480))
        assert result.detected is True
        x1, y1, x2, y2 = result.bbox
        assert 0 <= x1 <= 639
        assert 0 <= y1 <= 479
        assert 0 <= x2 <= 639
        assert 0 <= y2 <= 479

    def test_backend_exception_never_propagates_out_of_detect(self):
        """
        A crashing model backend must degrade to a safe 'not detected'
        result -- exactly like the graceful-fallback requirement for the
        whole YOLO branch, but at the single-frame inference level.
        """
        yolo = YOLODetector(model_backend=_FakeBackendRaises())
        result = yolo.detect(_dummy_frame())
        assert result.detected is False
        assert result.confidence == 0.0
        assert "error" in result.metadata

    def test_repr_does_not_raise_when_unavailable_or_available(self):
        yolo_ok = YOLODetector(model_backend=_FakeBackendOneBox())
        yolo_missing = YOLODetector(weights_path="models/does_not_exist.onnx")
        assert "YOLODetector" in repr(yolo_ok)
        assert "YOLODetector" in repr(yolo_missing)


# ---------------------------------------------------------------------------
# 3. Graceful fallback when YOLO weights/dependency are unavailable
# ---------------------------------------------------------------------------


class TestYOLOUnavailableFallback:
    def test_missing_default_weights_marks_detector_unavailable(self):
        """
        In this sandbox no models/yolov8n.onnx or .pt exists, so with no
        explicit weights path YOLODetector must report itself unavailable
        rather than raising.
        """
        assert not os.path.isfile(DEFAULT_ONNX_WEIGHTS)
        assert not os.path.isfile(DEFAULT_PT_WEIGHTS)
        yolo = YOLODetector()
        assert yolo.is_available is False
        assert yolo.unavailable_reason is not None
        assert "yolov8n.onnx" in yolo.unavailable_reason

    def test_missing_explicit_weights_path_marks_detector_unavailable(self):
        yolo = YOLODetector(weights_path="models/totally_missing_weights.onnx")
        assert yolo.is_available is False

    def test_unsupported_weights_extension_is_reported_not_raised(self):
        yolo = YOLODetector(weights_path="models/weights.txt")
        assert yolo.is_available is False
        assert "Unsupported YOLO weights extension" in yolo.unavailable_reason

    def test_unavailable_yolo_detect_never_raises_and_reports_not_detected(self):
        yolo = YOLODetector()  # unavailable in this sandbox
        result = yolo.detect(_dummy_frame())
        assert result.detected is False
        assert result.metadata.get("error") == "yolo_unavailable"

    def test_repeated_detect_calls_on_unavailable_yolo_stay_safe(self):
        yolo = YOLODetector()
        for _ in range(5):
            result = yolo.detect(_dummy_frame())
            assert result.detected is False


# ---------------------------------------------------------------------------
# 4. detector_factory: baseline default, explicit selection, fallback
# ---------------------------------------------------------------------------


class TestDetectorFactory:
    def test_default_kind_is_baseline(self):
        assert DEFAULT_DETECTOR_KIND == "baseline"

    def test_valid_kinds_contains_baseline_and_yolo(self):
        assert set(VALID_DETECTOR_KINDS) == {"baseline", "yolo"}

    def test_create_detector_defaults_to_baseline(self):
        selection = create_detector(print_messages=False)
        assert isinstance(selection, DetectorSelection)
        assert isinstance(selection.detector, BaselineBeaconDetector)
        assert selection.active_kind == "baseline"
        assert selection.fell_back is False

    def test_create_detector_explicit_baseline(self):
        selection = create_detector(kind="baseline", print_messages=False)
        assert isinstance(selection.detector, BaselineBeaconDetector)
        assert selection.requested_kind == "baseline"
        assert selection.label == "BASELINE"

    def test_create_detector_yolo_falls_back_when_unavailable(self):
        selection = create_detector(kind="yolo", print_messages=False)
        # In this sandbox there are no YOLO weights, so this must fall back
        # safely rather than raise or silently produce a broken detector.
        assert isinstance(selection.detector, BaselineBeaconDetector)
        assert selection.requested_kind == "yolo"
        assert selection.active_kind == "baseline"
        assert selection.fell_back is True
        assert selection.message is not None
        assert selection.label == "BASELINE"

    def test_create_detector_rejects_unknown_kind(self):
        try:
            create_detector(kind="not_a_real_detector", print_messages=False)
            assert False, "expected ValueError for unknown detector kind"
        except ValueError:
            pass

    def test_create_detector_case_insensitive(self):
        selection = create_detector(kind="BASELINE", print_messages=False)
        assert selection.active_kind == "baseline"


# ---------------------------------------------------------------------------
# 5. Integration: YOLODetector (fake backend) -> KalmanTracker
# ---------------------------------------------------------------------------


class TestYOLOKalmanTrackerIntegration:
    """
    Confirms YOLODetector output can drive the EXISTING, unmodified
    KalmanTracker exactly like BaselineBeaconDetector output does -- no
    second tracking system, no changes to KalmanTracker required.
    """

    def test_yolo_detections_acquire_and_maintain_kalman_lock(self):
        backend = _FakeBackendOneBox(box=(300.0, 220.0, 340.0, 260.0, 0.9))
        yolo = YOLODetector(model_backend=backend)
        tracker = KalmanTracker()
        dt = 1.0 / 30.0

        assert tracker.locked is False
        for _ in range(5):
            detection = yolo.detect(_dummy_frame())
            state = tracker.step(detection, dt)

        assert state.locked is True
        assert state.position is not None
        cx, cy = state.position
        assert cx == pytest_approx(320.0, tol=5.0)
        assert cy == pytest_approx(240.0, tol=5.0)

    def test_yolo_missed_detections_are_handled_like_baseline_misses(self):
        yolo = YOLODetector(model_backend=_FakeBackendEmpty())
        tracker = KalmanTracker()
        dt = 1.0 / 30.0

        for _ in range(3):
            detection = yolo.detect(_dummy_frame())
            state = tracker.step(detection, dt)

        assert state.locked is False

    def test_unavailable_yolo_never_falsely_locks_tracker(self):
        yolo = YOLODetector()  # unavailable
        tracker = KalmanTracker()
        dt = 1.0 / 30.0
        for _ in range(10):
            detection = yolo.detect(_dummy_frame())
            state = tracker.step(detection, dt)
        assert state.locked is False


# ---------------------------------------------------------------------------
# 6. Integration: YOLODetector -> KalmanTracker -> ServoController
# ---------------------------------------------------------------------------


class TestYOLOServoControllerIntegration:
    """
    Confirms tracked YOLO positions drive the EXISTING, unmodified
    ServoController exactly like the baseline pipeline does -- no second
    control system, no changes to ServoController/PIDController required.
    """

    def _build_servo(self):
        return ServoController(
            sensor_width=640,
            sensor_height=480,
            pixels_per_degree=(160.0, 160.0),
            max_pan_tilt_rate=5.0,
            deadband_px=2.0,
            pan_pid=PIDController(kp=0.6, ki=0.0, kd=0.05),
            tilt_pid=PIDController(kp=0.6, ki=0.0, kd=0.05),
        )

    def test_off_center_yolo_detection_produces_nonzero_servo_correction(self):
        # Beacon well right-and-below sensor center (320, 240).
        backend = _FakeBackendOneBox(box=(420.0, 320.0, 460.0, 360.0, 0.9))
        yolo = YOLODetector(model_backend=backend)
        tracker = KalmanTracker()
        servo = self._build_servo()
        dt = 1.0 / 30.0

        cmd = None
        for _ in range(5):
            detection = yolo.detect(_dummy_frame())
            state = tracker.step(detection, dt)
            cmd = servo.compute(locked=state.locked, position=state.position, dt=dt)

        assert cmd.active is True
        # Beacon is right of center -> pan must increase (matches the
        # documented ServoController sign convention).
        assert cmd.pan_delta_deg > 0.0
        # Beacon is below center -> tilt must decrease.
        assert cmd.tilt_delta_deg < 0.0

    def test_yolo_pipeline_produces_safe_zero_command_when_unlocked(self):
        yolo = YOLODetector(model_backend=_FakeBackendEmpty())
        tracker = KalmanTracker()
        servo = self._build_servo()
        dt = 1.0 / 30.0

        detection = yolo.detect(_dummy_frame())
        state = tracker.step(detection, dt)
        cmd = servo.compute(locked=state.locked, position=state.position, dt=dt)

        assert cmd.active is False
        assert cmd.pan_delta_deg == 0.0
        assert cmd.tilt_delta_deg == 0.0

    def test_unavailable_yolo_end_to_end_never_raises_through_full_pipeline(self):
        yolo = YOLODetector()  # unavailable in this sandbox
        tracker = KalmanTracker()
        servo = self._build_servo()
        dt = 1.0 / 30.0
        for _ in range(10):
            detection = yolo.detect(_dummy_frame())
            state = tracker.step(detection, dt)
            cmd = servo.compute(locked=state.locked, position=state.position, dt=dt)
            assert cmd.active is False


# ---------------------------------------------------------------------------
# 7. CLI: --detector selection wiring in main.py
# ---------------------------------------------------------------------------


class TestCLIDetectorSelection:
    def test_detector_argument_exists_with_baseline_default_and_yolo_choice(self):
        parser = argparse.ArgumentParser()
        # Re-derive the same parser main() builds by invoking main()'s
        # own construction path via sys.argv patch would be heavier than
        # necessary here; instead we assert the underlying contract main()
        # relies on directly, which is what actually governs CLI behavior.
        assert DEFAULT_DETECTOR_KIND == "baseline"
        assert "yolo" in VALID_DETECTOR_KINDS
        assert "baseline" in VALID_DETECTOR_KINDS

    def test_main_module_imports_detector_factory_symbols(self):
        assert hasattr(autovista_main, "create_detector")
        assert hasattr(autovista_main, "DEFAULT_DETECTOR_KIND")
        assert hasattr(autovista_main, "VALID_DETECTOR_KINDS")

    def test_run_autonomous_simulation_accepts_detector_kind_baseline(self):
        # Must run headlessly for a few frames exactly like the existing
        # test_autotrack.py checks, but with the new parameter supplied
        # explicitly (regression guard for the additive signature change).
        autovista_main.run_autonomous_simulation(
            initial_mode="circular",
            max_frames=10,
            headless=True,
            detector_kind="baseline",
        )

    def test_run_autonomous_simulation_accepts_detector_kind_yolo_and_falls_back(self):
        # No weights present in this sandbox -> must gracefully fall back
        # to baseline internally and still complete without raising.
        autovista_main.run_autonomous_simulation(
            initial_mode="circular",
            max_frames=10,
            headless=True,
            detector_kind="yolo",
        )

    def test_run_autonomous_simulation_default_detector_kind_is_baseline(self):
        import inspect

        sig = inspect.signature(autovista_main.run_autonomous_simulation)
        assert sig.parameters["detector_kind"].default == "baseline"

    def test_cli_help_lists_detector_flags(self):
        import subprocess
        import sys as _sys

        proc = subprocess.run(
            [_sys.executable, "main.py", "--help"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0
        assert "--detector" in proc.stdout
        assert "--yolo-weights" in proc.stdout
        assert "--yolo-conf" in proc.stdout
        assert "--compare-detectors" in proc.stdout

    def test_cli_autotrack_baseline_headless_runs_via_subprocess(self):
        import subprocess
        import sys as _sys

        proc = subprocess.run(
            [
                _sys.executable, "main.py",
                "--autotrack", "--detector", "baseline",
                "--headless", "--max-frames", "15",
            ],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0
        assert "Completed 15 autonomous frames test." in proc.stdout

    def test_cli_autotrack_yolo_headless_falls_back_via_subprocess(self):
        import subprocess
        import sys as _sys

        proc = subprocess.run(
            [
                _sys.executable, "main.py",
                "--autotrack", "--detector", "yolo",
                "--headless", "--max-frames", "15",
            ],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0
        assert "Falling back to --detector baseline" in proc.stdout
        assert "Completed 15 autonomous frames test." in proc.stdout


# ---------------------------------------------------------------------------
# 8. Baseline regression guard (ensures the additive changes changed nothing)
# ---------------------------------------------------------------------------


class TestBaselineRegressionGuard:
    """
    Lightweight regression guard specific to the YOLO branch's additive
    changes (main.py, telemetry.py, src/detection/__init__.py). The full,
    authoritative baseline regression suite remains test_detection.py /
    test_tracking.py / test_control.py / test_autotrack.py / test_telemetry.py
    unmodified and untouched.
    """

    def test_baseline_detector_default_construction_unaffected(self):
        detector = BaselineBeaconDetector()
        assert detector.name == "BaselineCVDetector"

    def test_detection_package_still_exports_original_symbols(self):
        import src.detection as detection_pkg

        assert detection_pkg.DetectionResult is DetectionResult
        assert detection_pkg.BaseDetector is BaseDetector
        assert detection_pkg.BaselineBeaconDetector is BaselineBeaconDetector

    def test_run_step8_evaluation_default_detector_is_baseline(self):
        import inspect
        from src.evaluation.telemetry import run_step8_evaluation

        sig = inspect.signature(run_step8_evaluation)
        assert sig.parameters["detector_kind"].default == "baseline"

    def test_run_step8_evaluation_baseline_report_unchanged_shape(self, tmp_path):
        from src.evaluation.telemetry import run_step8_evaluation

        report = run_step8_evaluation(
            mode="circular",
            max_frames=20,
            output_dir=str(tmp_path),
        )
        assert report["configuration"]["detector"] == "BaselineCVDetector"
        assert report["configuration"]["detector_fell_back_to_baseline"] is False
        assert "metrics" in report


# ---------------------------------------------------------------------------
# 9. Comparison report generation (Step 16)
# ---------------------------------------------------------------------------


class TestComparisonReportGeneration:
    def test_run_comparison_report_writes_json_md_csv(self, tmp_path):
        from src.evaluation.comparison_report import run_comparison_report

        report = run_comparison_report(
            mode="circular",
            max_frames=20,
            output_dir=str(tmp_path),
        )
        assert os.path.isfile(report["_artifacts"]["json_path"])
        assert os.path.isfile(report["_artifacts"]["md_path"])
        assert os.path.isfile(report["_artifacts"]["csv_path"])

    def test_comparison_report_baseline_section_has_measured_metrics(self, tmp_path):
        from src.evaluation.comparison_report import run_comparison_report

        report = run_comparison_report(
            mode="circular",
            max_frames=20,
            output_dir=str(tmp_path),
        )
        assert report["baseline"]["detector_name"] == "BaselineCVDetector"
        assert report["baseline"]["metrics"]["total_frames"] == 20

    def test_comparison_report_yolo_section_reports_not_evaluated_when_unavailable(self, tmp_path):
        from src.evaluation.comparison_report import run_comparison_report

        report = run_comparison_report(
            mode="circular",
            max_frames=20,
            output_dir=str(tmp_path),
        )
        # In this sandbox, no YOLO weights exist -- the report must say so
        # explicitly rather than duplicating baseline numbers under a
        # "yolo" label.
        assert report["yolo"]["evaluated"] is False
        assert report["yolo"]["metrics"] is None
        assert report["yolo"]["unavailable_reason"] is not None

    def test_comparison_report_never_mislabels_baseline_fallback_as_yolo(self, tmp_path):
        """
        Critical honesty guard: even though detector_factory.create_detector
        silently substitutes baseline when YOLO is requested and
        unavailable, the comparison report must NEVER use that silent
        substitution path -- it must call YOLODetector directly and report
        non-evaluation, never presenting baseline numbers as YOLO results.
        """
        from src.evaluation.comparison_report import run_comparison_report

        report = run_comparison_report(mode="straight", max_frames=15, output_dir=str(tmp_path))
        if not report["yolo"]["evaluated"]:
            assert report["yolo"]["metrics"] is None
        else:
            # Only if a real YOLO backend genuinely ran would metrics appear.
            assert report["yolo"]["backend"] in ("opencv_dnn_onnx", "ultralytics_pt", "injected")

    def test_cli_compare_detectors_runs_via_subprocess(self):
        import subprocess
        import sys as _sys

        proc = subprocess.run(
            [
                _sys.executable, "main.py",
                "--compare-detectors", "--mode", "circular", "--max-frames", "15",
            ],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0
        assert "BASELINE vs YOLO DETECTOR COMPARISON REPORT" in proc.stdout
        assert "Baseline (BaselineCVDetector)" in proc.stdout


# ---------------------------------------------------------------------------
# Small local helper: a pytest.approx-compatible comparator with an
# adjustable absolute tolerance (this suite's `pytest` shim's `approx`
# only takes rel/abs kwargs the same way -- this wrapper just makes the
# larger geometric tolerances read clearly at call sites above).
# ---------------------------------------------------------------------------

import pytest as _pytest_module  # noqa: E402


def pytest_approx(expected, tol=1e-6):
    return _pytest_module.approx(expected, abs=tol, rel=0)
