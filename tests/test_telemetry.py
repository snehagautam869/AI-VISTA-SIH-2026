"""
AI-VISTA: Tests for Step 8 -- Performance Telemetry & Evaluation.

Covers the new, additive `src/evaluation/telemetry.py` and
`src/evaluation/performance_metrics.py` modules.

These tests do NOT modify, weaken, or duplicate any assertions from the
existing per-module test suites (test_autotrack.py, test_tracking.py,
test_control.py, test_detection.py, test_evaluation.py, etc.) -- those
modules and the Step 7B pipeline they cover are treated as already-correct,
untouched building blocks here.
"""

import csv
import json
import math
import os

import pytest

from src.evaluation.performance_metrics import (
    FrameRecord,
    PerformanceMetrics,
    compute_metrics,
    build_report,
    write_json_report,
    write_csv_log,
    pixel_error,
    rmse,
    mean,
    SIH_REFERENCE_THRESHOLDS,
)
from src.evaluation.telemetry import (
    TelemetryRecorder,
    run_telemetry_evaluation,
    run_step8_evaluation,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_record(
    frame_number,
    sim_time_s,
    dt=1.0 / 30.0,
    wall_time_ms=1.0,
    detected=False,
    locked=False,
    tracked=None,
    gt=None,
):
    tx, ty = tracked if tracked is not None else (None, None)
    gx, gy = gt if gt is not None else (None, None)
    return FrameRecord(
        frame_number=frame_number,
        sim_time_s=sim_time_s,
        dt=dt,
        wall_time_ms=wall_time_ms,
        detected=detected,
        locked=locked,
        tracked_x=tx,
        tracked_y=ty,
        gt_x=gx,
        gt_y=gy,
        pixel_error=pixel_error(tracked if locked else None, gt),
    )


# ---------------------------------------------------------------------------
# Pure math: pixel error / RMSE / mean
# ---------------------------------------------------------------------------


class TestPixelErrorMath:
    def test_pixel_error_known_3_4_5_triangle(self):
        # sqrt((3)^2 + (4)^2) == 5
        assert pixel_error((10.0, 10.0), (13.0, 14.0)) == pytest.approx(5.0)

    def test_pixel_error_zero_when_identical(self):
        assert pixel_error((100.0, 200.0), (100.0, 200.0)) == pytest.approx(0.0)

    def test_pixel_error_none_when_tracked_missing(self):
        assert pixel_error(None, (1.0, 2.0)) is None

    def test_pixel_error_none_when_ground_truth_missing(self):
        assert pixel_error((1.0, 2.0), None) is None

    def test_pixel_error_none_when_both_missing(self):
        assert pixel_error(None, None) is None


class TestRMSE:
    def test_rmse_known_values(self):
        # errors = [3, 4] -> mean(sq) = (9+16)/2 = 12.5 -> sqrt(12.5)
        assert rmse([3.0, 4.0]) == pytest.approx(math.sqrt(12.5))

    def test_rmse_single_value_equals_absolute_value(self):
        assert rmse([7.0]) == pytest.approx(7.0)

    def test_rmse_empty_is_none_not_zero(self):
        assert rmse([]) is None

    def test_rmse_all_zero_errors_is_zero(self):
        assert rmse([0.0, 0.0, 0.0]) == pytest.approx(0.0)


class TestMeanHelper:
    def test_mean_basic(self):
        assert mean([1.0, 2.0, 3.0]) == pytest.approx(2.0)

    def test_mean_empty_is_none(self):
        assert mean([]) is None


# ---------------------------------------------------------------------------
# TelemetryRecorder
# ---------------------------------------------------------------------------


class TestTelemetryRecorder:
    def test_record_accumulates_sim_time_from_dt(self):
        rec = TelemetryRecorder()
        rec.record(0, dt=0.1, wall_time_ms=1.0, detected=False, locked=False,
                   tracked_position=None, ground_truth_position=None)
        rec.record(1, dt=0.1, wall_time_ms=1.0, detected=False, locked=False,
                   tracked_position=None, ground_truth_position=None)
        assert rec.records[0].sim_time_s == pytest.approx(0.1)
        assert rec.records[1].sim_time_s == pytest.approx(0.2)

    def test_record_computes_pixel_error_only_when_locked(self):
        rec = TelemetryRecorder()
        # Locked with tracked + ground truth -> pixel_error defined.
        r0 = rec.record(0, dt=0.033, wall_time_ms=1.0, detected=True, locked=True,
                         tracked_position=(100.0, 100.0), ground_truth_position=(103.0, 104.0))
        assert r0.pixel_error == pytest.approx(5.0)

        # Unlocked, even with a stray tracked position -> pixel_error must be None.
        r1 = rec.record(1, dt=0.033, wall_time_ms=1.0, detected=False, locked=False,
                         tracked_position=(100.0, 100.0), ground_truth_position=(103.0, 104.0))
        assert r1.pixel_error is None

    def test_reset_clears_records_and_sim_time(self):
        rec = TelemetryRecorder()
        rec.record(0, dt=0.5, wall_time_ms=1.0, detected=False, locked=False,
                   tracked_position=None, ground_truth_position=None)
        rec.reset()
        assert rec.records == []
        # sim time restarts from zero after reset.
        r = rec.record(0, dt=0.25, wall_time_ms=1.0, detected=False, locked=False,
                       tracked_position=None, ground_truth_position=None)
        assert r.sim_time_s == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# compute_metrics: FPS / latency
# ---------------------------------------------------------------------------


class TestFPSAndLatency:
    def test_average_fps_from_wall_time(self):
        # 10 frames, each taking exactly 10ms wall time -> total 0.1s -> 100 FPS.
        records = [_make_record(i, sim_time_s=(i + 1) * 0.033, wall_time_ms=10.0) for i in range(10)]
        m = compute_metrics(records)
        assert m.average_fps == pytest.approx(100.0)
        assert m.average_frame_time_ms == pytest.approx(10.0)

    def test_zero_wall_duration_marks_fps_undefined(self):
        records = [_make_record(0, sim_time_s=0.033, wall_time_ms=0.0)]
        m = compute_metrics(records)
        assert m.average_fps is None
        assert "zero_wall_duration_fps_undefined" in m.edge_case_notes


# ---------------------------------------------------------------------------
# compute_metrics: acquisition time
# ---------------------------------------------------------------------------


class TestAcquisitionTime:
    def test_acquisition_time_is_sim_time_of_first_lock(self):
        records = [
            _make_record(0, sim_time_s=0.1, locked=False),
            _make_record(1, sim_time_s=0.2, locked=False),
            _make_record(2, sim_time_s=0.3, locked=True, tracked=(1.0, 1.0), gt=(1.0, 1.0), detected=True),
            _make_record(3, sim_time_s=0.4, locked=True, tracked=(1.0, 1.0), gt=(1.0, 1.0), detected=True),
        ]
        m = compute_metrics(records)
        assert m.ever_acquired is True
        assert m.acquisition_time_s == pytest.approx(0.3)

    def test_acquisition_time_none_when_never_acquired(self):
        records = [_make_record(i, sim_time_s=(i + 1) * 0.1, locked=False) for i in range(5)]
        m = compute_metrics(records)
        assert m.ever_acquired is False
        assert m.acquisition_time_s is None
        assert "target_never_acquired" in m.edge_case_notes

    def test_acquisition_time_first_frame_locked_immediately(self):
        records = [_make_record(0, sim_time_s=0.033, locked=True, tracked=(1.0, 1.0), gt=(1.0, 1.0))]
        m = compute_metrics(records)
        assert m.acquisition_time_s == pytest.approx(0.033)


# ---------------------------------------------------------------------------
# compute_metrics: loss events / loss rate / lock retention
# ---------------------------------------------------------------------------


class TestLossAndRetention:
    def test_loss_rate_and_retention_are_complementary(self):
        # 4 locked, 6 unlocked out of 10 -> retention 40%, loss rate 60%.
        records = []
        for i in range(10):
            locked = i < 4
            records.append(_make_record(i, sim_time_s=(i + 1) * 0.1, locked=locked,
                                         tracked=(1.0, 1.0) if locked else None,
                                         gt=(1.0, 1.0)))
        m = compute_metrics(records)
        assert m.lock_retention_rate_percent == pytest.approx(40.0)
        assert m.target_loss_rate_percent == pytest.approx(60.0)
        assert m.lock_retention_rate_percent + m.target_loss_rate_percent == pytest.approx(100.0)

    def test_never_locked_gives_100_percent_loss_rate(self):
        records = [_make_record(i, sim_time_s=(i + 1) * 0.1, locked=False) for i in range(5)]
        m = compute_metrics(records)
        assert m.target_loss_rate_percent == pytest.approx(100.0)
        assert m.lock_retention_rate_percent == pytest.approx(0.0)

    def test_always_locked_gives_zero_percent_loss_rate(self):
        records = [
            _make_record(i, sim_time_s=(i + 1) * 0.1, locked=True, tracked=(1.0, 1.0), gt=(1.0, 1.0))
            for i in range(5)
        ]
        m = compute_metrics(records)
        assert m.target_loss_rate_percent == pytest.approx(0.0)
        assert m.lock_retention_rate_percent == pytest.approx(100.0)
        assert m.num_target_loss_events == 0

    def test_single_loss_event_counted_once(self):
        # locked, locked, unlocked, unlocked, locked -> exactly ONE loss event
        # (the locked->unlocked transition), not one per unlocked frame.
        pattern = [True, True, False, False, True]
        records = [
            _make_record(
                i, sim_time_s=(i + 1) * 0.1, locked=locked,
                tracked=(1.0, 1.0) if locked else None,
                gt=(1.0, 1.0),
            )
            for i, locked in enumerate(pattern)
        ]
        m = compute_metrics(records)
        assert m.num_target_loss_events == 1

    def test_starting_unlocked_is_not_a_loss_event(self):
        # Never-yet-acquired frames must not be counted as a "loss".
        pattern = [False, False, True, True]
        records = [
            _make_record(
                i, sim_time_s=(i + 1) * 0.1, locked=locked,
                tracked=(1.0, 1.0) if locked else None,
                gt=(1.0, 1.0),
            )
            for i, locked in enumerate(pattern)
        ]
        m = compute_metrics(records)
        assert m.num_target_loss_events == 0


# ---------------------------------------------------------------------------
# compute_metrics: re-acquisition time
# ---------------------------------------------------------------------------


class TestReacquisitionTime:
    def test_reacquisition_time_resolved_loss(self):
        # Locked at t=0.1, lost at t=0.2 (i.e. unlocked starting frame index 1),
        # reacquired at t=0.4 -> reacquisition duration = 0.4 - 0.1 = 0.3s
        # (loss "event" timestamp is defined at the first unlocked frame).
        records = [
            _make_record(0, sim_time_s=0.1, locked=True, tracked=(1.0, 1.0), gt=(1.0, 1.0)),
            _make_record(1, sim_time_s=0.2, locked=False),
            _make_record(2, sim_time_s=0.3, locked=False),
            _make_record(3, sim_time_s=0.4, locked=True, tracked=(1.0, 1.0), gt=(1.0, 1.0)),
        ]
        m = compute_metrics(records)
        assert m.num_target_loss_events == 1
        assert m.reacquisition_time_s == pytest.approx(0.3 - 0.1)  # 0.2s
        assert m.unresolved_loss_at_end is False

    def test_reacquisition_time_averages_multiple_resolved_losses(self):
        # Two loss/reacquire cycles: durations 0.1s and 0.2s -> mean 0.15s.
        records = [
            _make_record(0, sim_time_s=0.1, locked=True, tracked=(1.0, 1.0), gt=(1.0, 1.0)),
            _make_record(1, sim_time_s=0.2, locked=False),          # loss #1 at t=0.2
            _make_record(2, sim_time_s=0.3, locked=True, tracked=(1.0, 1.0), gt=(1.0, 1.0)),  # reacquired at t=0.3 -> dur 0.1
            _make_record(3, sim_time_s=0.4, locked=False),          # loss #2 at t=0.4
            _make_record(4, sim_time_s=0.5, locked=False),
            _make_record(5, sim_time_s=0.6, locked=True, tracked=(1.0, 1.0), gt=(1.0, 1.0)),  # reacquired at t=0.6 -> dur 0.2
        ]
        m = compute_metrics(records)
        assert m.num_target_loss_events == 2
        assert m.reacquisition_time_s == pytest.approx((0.1 + 0.2) / 2.0)

    def test_unresolved_loss_at_end_is_excluded_not_averaged_as_zero(self):
        records = [
            _make_record(0, sim_time_s=0.1, locked=True, tracked=(1.0, 1.0), gt=(1.0, 1.0)),
            _make_record(1, sim_time_s=0.2, locked=False),  # loss at end, never reacquired
            _make_record(2, sim_time_s=0.3, locked=False),
        ]
        m = compute_metrics(records)
        assert m.num_target_loss_events == 1
        assert m.reacquisition_time_s is None
        assert m.unresolved_loss_at_end is True
        assert "target_lost_at_end_of_simulation" in m.edge_case_notes

    def test_no_loss_events_gives_none_reacquisition_time(self):
        records = [
            _make_record(i, sim_time_s=(i + 1) * 0.1, locked=True, tracked=(1.0, 1.0), gt=(1.0, 1.0))
            for i in range(4)
        ]
        m = compute_metrics(records)
        assert m.num_target_loss_events == 0
        assert m.reacquisition_time_s is None
        assert m.unresolved_loss_at_end is False


# ---------------------------------------------------------------------------
# compute_metrics: tracking error aggregates (avg / max / RMSE)
# ---------------------------------------------------------------------------


class TestTrackingErrorAggregates:
    def test_average_max_rmse_over_locked_scored_frames(self):
        records = [
            _make_record(0, sim_time_s=0.1, locked=True, tracked=(0.0, 0.0), gt=(3.0, 4.0)),   # err 5
            _make_record(1, sim_time_s=0.2, locked=True, tracked=(0.0, 0.0), gt=(6.0, 8.0)),   # err 10
            _make_record(2, sim_time_s=0.3, locked=False),  # unlocked -> excluded from stats
        ]
        m = compute_metrics(records)
        assert m.average_tracking_error_px == pytest.approx(7.5)
        assert m.max_tracking_error_px == pytest.approx(10.0)
        assert m.rmse_tracking_error_px == pytest.approx(math.sqrt((25.0 + 100.0) / 2.0))

    def test_no_scored_frames_gives_none_not_zero(self):
        records = [_make_record(0, sim_time_s=0.1, locked=False)]
        m = compute_metrics(records)
        assert m.average_tracking_error_px is None
        assert m.max_tracking_error_px is None
        assert m.rmse_tracking_error_px is None
        assert "no_scored_frames_tracking_error_undefined" in m.edge_case_notes


# ---------------------------------------------------------------------------
# Edge cases: empty / very short simulations
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_zero_frames(self):
        m = compute_metrics([])
        assert m.total_frames == 0
        assert m.average_fps is None
        assert m.acquisition_time_s is None
        assert m.average_tracking_error_px is None
        assert m.lock_retention_rate_percent == 0.0
        assert m.target_loss_rate_percent == 0.0
        assert "no_frames_recorded" in m.edge_case_notes

    def test_single_frame_simulation_does_not_raise(self):
        records = [_make_record(0, sim_time_s=0.033, locked=True, tracked=(1.0, 1.0), gt=(1.0, 1.0))]
        m = compute_metrics(records)
        assert m.total_frames == 1
        assert "very_short_simulation" in m.edge_case_notes

    def test_two_frame_simulation_does_not_raise(self):
        records = [
            _make_record(0, sim_time_s=0.033, locked=False),
            _make_record(1, sim_time_s=0.066, locked=True, tracked=(1.0, 1.0), gt=(1.0, 1.0)),
        ]
        m = compute_metrics(records)
        assert m.total_frames == 2


# ---------------------------------------------------------------------------
# Report generation (JSON + CSV)
# ---------------------------------------------------------------------------


class TestReportGeneration:
    def test_build_report_structure(self):
        records = [_make_record(0, sim_time_s=0.033, locked=True, tracked=(1.0, 1.0), gt=(1.0, 1.0))]
        m = compute_metrics(records)
        config = {"trajectory_mode": "circular"}
        report = build_report(m, records, config)

        assert report["step"] == "8"
        assert report["configuration"] == config
        assert report["metrics"]["total_frames"] == 1
        assert "sih_reference_thresholds" in report
        assert report["sih_reference_thresholds"] is SIH_REFERENCE_THRESHOLDS

    def test_write_json_report_creates_file_and_dirs(self, tmp_path):
        records = [_make_record(0, sim_time_s=0.033, locked=False)]
        m = compute_metrics(records)
        report = build_report(m, records, {"trajectory_mode": "straight"})

        out_path = tmp_path / "nested" / "dir" / "report.json"
        write_json_report(report, str(out_path))

        assert out_path.exists()
        with open(out_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["metrics"]["total_frames"] == 1

    def test_write_csv_log_creates_file_with_header_and_rows(self, tmp_path):
        records = [
            _make_record(0, sim_time_s=0.033, locked=False),
            _make_record(1, sim_time_s=0.066, locked=True, tracked=(1.0, 2.0), gt=(1.0, 2.0)),
        ]
        out_path = tmp_path / "log.csv"
        write_csv_log(records, str(out_path))

        assert out_path.exists()
        with open(out_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert rows[0]["frame_number"] == "0"
        assert rows[1]["locked"] == "True"

    def test_write_csv_log_empty_records_still_writes_header(self, tmp_path):
        out_path = tmp_path / "empty_log.csv"
        write_csv_log([], str(out_path))
        assert out_path.exists()
        with open(out_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert rows == []


# ---------------------------------------------------------------------------
# Harness integration: run_telemetry_evaluation / run_step8_evaluation
# ---------------------------------------------------------------------------


class TestTelemetryHarnessIntegration:
    """
    Exercises the real Step 7B pipeline (unmodified) headlessly through the
    new evaluation harness. Mirrors the style of
    tests/test_autotrack.py::TestAutotrackHeadlessExecution.
    """

    @pytest.mark.parametrize("mode", ["straight", "circular", "figure8", "random"])
    def test_runs_headless_for_all_motion_profiles(self, mode):
        rec = run_telemetry_evaluation(mode=mode, max_frames=30)
        assert len(rec.records) == 30
        for r in rec.records:
            assert isinstance(r.detected, bool)
            assert isinstance(r.locked, bool)

    def test_zero_max_frames_returns_empty_recorder(self):
        rec = run_telemetry_evaluation(mode="circular", max_frames=0)
        assert rec.records == []

    def test_negative_max_frames_returns_empty_recorder(self):
        rec = run_telemetry_evaluation(mode="circular", max_frames=-5)
        assert rec.records == []

    def test_starting_boresighted_eventually_acquires_lock(self):
        # Mirrors test_autotrack.py's convergence test: starting perfectly
        # boresighted on the beacon, the pipeline should acquire lock.
        rec = run_telemetry_evaluation(
            mode="circular",
            max_frames=90,
            initial_beacon_pos=(1000.0, 1000.0),
            initial_camera_pos=(1000.0, 1000.0),
        )
        m = compute_metrics(rec.records)
        assert m.ever_acquired is True
        assert m.acquisition_time_s is not None

    def test_beacon_far_outside_fov_never_acquires_and_does_not_raise(self):
        rec = run_telemetry_evaluation(
            mode="circular",
            max_frames=15,
            initial_beacon_pos=(50.0, 50.0),
            initial_camera_pos=(1900.0, 1900.0),
        )
        m = compute_metrics(rec.records)
        assert m.total_frames == 15
        assert m.ever_acquired is False
        assert m.target_loss_rate_percent == pytest.approx(100.0)

    def test_recorder_can_be_reused_across_calls(self):
        shared = TelemetryRecorder()
        run_telemetry_evaluation(mode="circular", max_frames=10, recorder=shared)
        run_telemetry_evaluation(mode="circular", max_frames=10, recorder=shared)
        assert len(shared.records) == 20


class TestRunStep8Evaluation:
    """End-to-end: harness -> metrics -> JSON (+ CSV) artifacts on disk."""

    def test_generates_json_and_csv_artifacts(self, tmp_path):
        out_dir = str(tmp_path / "step8_out")
        report = run_step8_evaluation(
            mode="circular",
            max_frames=40,
            output_dir=out_dir,
        )

        json_path = report["_artifacts"]["json_path"]
        csv_path = report["_artifacts"]["csv_path"]
        assert os.path.isfile(json_path)
        assert os.path.isfile(csv_path)

        with open(json_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["metrics"]["total_frames"] == 40
        assert loaded["configuration"]["trajectory_mode"] == "circular"

        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 40

    def test_can_skip_csv_generation(self, tmp_path):
        out_dir = str(tmp_path / "step8_out_no_csv")
        report = run_step8_evaluation(
            mode="straight",
            max_frames=10,
            output_dir=out_dir,
            write_csv=False,
        )
        assert "csv_path" not in report["_artifacts"]
        assert os.path.isfile(report["_artifacts"]["json_path"])

    def test_zero_frames_still_produces_a_valid_report(self, tmp_path):
        out_dir = str(tmp_path / "step8_zero")
        report = run_step8_evaluation(
            mode="circular",
            max_frames=0,
            output_dir=out_dir,
        )
        assert report["metrics"]["total_frames"] == 0
        assert "no_frames_recorded" in report["metrics"]["edge_case_notes"]
        assert os.path.isfile(report["_artifacts"]["json_path"])


# ---------------------------------------------------------------------------
# Architectural isolation: this module must never feed ground truth upstream
# ---------------------------------------------------------------------------


class TestArchitecturalIsolation:
    def test_performance_metrics_module_does_not_import_pipeline_components(self):
        import src.evaluation.performance_metrics as pm
        import inspect

        source = inspect.getsource(pm)
        forbidden = [
            "from src.detection",
            "from src.tracking",
            "from src.control",
            "from src.camera",
            "import src.detection",
            "import src.tracking",
            "import src.control",
            "import src.camera",
        ]
        for token in forbidden:
            assert token not in source, f"performance_metrics.py must not import {token}"

    def test_detection_result_and_base_detector_are_unmodified_contracts(self):
        # Sanity check that Step 8 did not alter the Step 5A/6A contracts it
        # depends on -- DetectionResult and BaseDetector are used exactly as
        # they already existed.
        from src.detection.detection_result import DetectionResult
        from src.detection.base_detector import BaseDetector

        dr = DetectionResult(detected=False)
        assert hasattr(dr, "center_x") and hasattr(dr, "center_y")
        assert hasattr(BaseDetector, "detect") and hasattr(BaseDetector, "_detect_impl")
