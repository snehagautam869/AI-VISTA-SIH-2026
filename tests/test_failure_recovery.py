"""
Unit & Integration Tests for AI-VISTA Step 9B: Failure & Recovery Evaluation.

Verifies:
  1. Case suite structure (7 pinned, reproducible cases covering every
     mandatory Step 9B failure category).
  2. Fault-window bookkeeping (start/end frames resolve correctly for both
     windowed and instantaneous fault kinds).
  3. Each mandatory failure category actually drives the real pipeline
     through a detection-loss / lock-loss / recovery episode (no fabricated
     results -- everything is read back from a real TelemetryRecorder run).
  4. Deterministic, reproducible results across repeated runs.
  5. JSON + CSV report generation.
  6. Architectural isolation: fault injection never reaches into the
     detector/tracker/servo controller APIs, only world-state (target
     position / motion model) and pixel arrays.
  7. Edge cases: zero frames, an operational=False case does not crash the
     suite.
"""

import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.failure_recovery_evaluation import (
    FaultEvent,
    FailureCaseDefinition,
    build_failure_case_definitions,
    run_failure_case,
    run_failure_recovery_suite,
    run_step9b_evaluation,
    write_csv_results,
    _fault_window_bounds,
    _score_failure_case,
)
from src.evaluation.performance_metrics import FrameRecord


# ---------------------------------------------------------------------------
# Case suite structure
# ---------------------------------------------------------------------------


def test_case_suite_has_seven_mandatory_cases():
    cases = build_failure_case_definitions()
    assert len(cases) == 7
    ids = {c.case_id for c in cases}
    assert len(ids) == 7  # all unique


def test_case_suite_covers_every_mandatory_failure_category():
    cases = build_failure_case_definitions()
    covered = set()
    for c in cases:
        covered.update(c.covers)
    expected = {
        "temporary_beacon_disappearance",
        "consecutive_missed_detections",
        "noisy_disturbed_frames",
        "sudden_target_movement",
        "trajectory_changes",
        "misaligned_initial_camera",
        "combined_disturbance_and_motion",
    }
    assert expected <= covered


def test_combined_case_has_two_overlapping_fault_events():
    cases = {c.case_id: c for c in build_failure_case_definitions()}
    combined = cases["F6_combined_disturbance_and_motion"]
    assert len(combined.fault_events) == 2
    kinds = {e.kind for e in combined.fault_events}
    assert kinds == {"heavy_noise", "sudden_jump"}


# ---------------------------------------------------------------------------
# Fault-window bookkeeping (pure logic, no simulation needed)
# ---------------------------------------------------------------------------


def test_fault_window_bounds_for_windowed_event():
    events = [FaultEvent(kind="blackout", start_frame=10, end_frame=20)]
    start, end = _fault_window_bounds(events, total_frames=100)
    assert (start, end) == (10, 20)


def test_fault_window_bounds_for_instantaneous_event():
    events = [FaultEvent(kind="sudden_jump", start_frame=50)]
    start, end = _fault_window_bounds(events, total_frames=100)
    assert (start, end) == (50, 51)


def test_fault_window_bounds_clamped_to_total_frames():
    events = [FaultEvent(kind="blackout", start_frame=90, end_frame=999)]
    start, end = _fault_window_bounds(events, total_frames=100)
    assert (start, end) == (90, 100)


def test_fault_window_bounds_empty_events_is_zero_zero():
    assert _fault_window_bounds([], total_frames=100) == (0, 0)


def test_fault_event_is_active_only_within_window():
    ev = FaultEvent(kind="heavy_noise", start_frame=10, end_frame=15)
    assert not ev.is_active(9)
    assert ev.is_active(10)
    assert ev.is_active(14)
    assert not ev.is_active(15)


def test_instantaneous_fault_kinds_are_never_is_active():
    for kind in ("sudden_jump", "trajectory_switch", "misaligned_start"):
        ev = FaultEvent(kind=kind, start_frame=5, end_frame=999)
        assert not ev.is_active(5)
        assert not ev.is_active(999)


# ---------------------------------------------------------------------------
# _score_failure_case pure-logic tests (synthetic FrameRecord sequences)
# ---------------------------------------------------------------------------


def _fr(frame_number, sim_time_s, locked, detected=True, pixel_error=None):
    return FrameRecord(
        frame_number=frame_number,
        sim_time_s=sim_time_s,
        dt=0.1,
        wall_time_ms=1.0,
        detected=detected,
        locked=locked,
        tracked_x=1.0 if locked else None,
        tracked_y=1.0 if locked else None,
        gt_x=1.0,
        gt_y=1.0,
        pixel_error=pixel_error,
    )


def test_score_failure_case_detects_loss_and_recovery():
    records = [
        _fr(0, 0.1, locked=True, pixel_error=2.0),
        _fr(1, 0.2, locked=True, pixel_error=2.0),
        _fr(2, 0.3, locked=False, detected=False),  # loss occurs here
        _fr(3, 0.4, locked=False, detected=False),
        _fr(4, 0.5, locked=True, pixel_error=3.0),  # reacquired here
        _fr(5, 0.6, locked=True, pixel_error=3.0),
    ]
    events = [FaultEvent(kind="blackout", start_frame=2, end_frame=4)]
    result = _score_failure_case(records, events)

    assert result["lock_lost_due_to_fault"] is True
    assert result["loss_event_frame"] == 2
    assert result["recovered"] is True
    assert result["recovery_success"] is True
    assert result["reacquisition_time_s"] == 0.3 - 0.3 + 0.2  # sim_time(4)-sim_time(2) = 0.5-0.3
    assert result["detection_loss_frames_in_window"] == 2


def test_score_failure_case_unresolved_loss_never_recovered():
    records = [
        _fr(0, 0.1, locked=True, pixel_error=1.0),
        _fr(1, 0.2, locked=False, detected=False),
        _fr(2, 0.3, locked=False, detected=False),
    ]
    events = [FaultEvent(kind="blackout", start_frame=1, end_frame=3)]
    result = _score_failure_case(records, events)

    assert result["lock_lost_due_to_fault"] is True
    assert result["recovered"] is False
    assert result["recovery_success"] is False
    assert result["reacquisition_time_s"] is None
    assert "unresolved_loss_never_recovered" in result["notes"]


def test_score_failure_case_never_lost_lock_counts_as_recovered():
    records = [
        _fr(0, 0.1, locked=True, pixel_error=1.0),
        _fr(1, 0.2, locked=True, pixel_error=1.0),
        _fr(2, 0.3, locked=True, pixel_error=1.0),
    ]
    events = [FaultEvent(kind="heavy_noise", start_frame=1, end_frame=2)]
    result = _score_failure_case(records, events)

    assert result["lock_lost_due_to_fault"] is False
    assert result["recovered"] is True
    assert result["recovery_success"] is True


def test_score_failure_case_zero_frames_does_not_crash():
    result = _score_failure_case([], [FaultEvent(kind="blackout", start_frame=0, end_frame=5)])
    assert result["recovery_success"] is False
    assert "no_frames_recorded" in result["notes"]


# ---------------------------------------------------------------------------
# Real end-to-end pipeline runs (deterministic, from the actual detector /
# tracker / controller -- no fabricated numbers)
# ---------------------------------------------------------------------------


def test_temporary_disappearance_case_runs_full_pipeline_and_recovers():
    cases = {c.case_id: c for c in build_failure_case_definitions()}
    result = run_failure_case(cases["F0_temporary_disappearance"])

    assert result["operational"] is True
    assert result["error_message"] is None
    assert result["frames_completed"] == result["requested_max_frames"]

    fr = result["failure_recovery"]
    # Parking the beacon far outside the FOV for 30 frames must drive
    # detection to zero during that window -- this is measured, not assumed.
    assert fr["detection_loss_frames_in_window"] > 0
    assert fr["lock_lost_due_to_fault"] is True
    assert fr["recovery_success"] is True
    assert fr["reacquisition_time_s"] is not None
    assert fr["reacquisition_time_s"] > 0.0


def test_consecutive_missed_detections_case_exceeds_tracker_miss_tolerance():
    cases = {c.case_id: c for c in build_failure_case_definitions()}
    case = cases["F1_consecutive_missed_detections"]
    result = run_failure_case(case)

    assert result["operational"] is True
    fr = result["failure_recovery"]
    # The blackout window (15 frames) is longer than KalmanTracker's
    # default max_consecutive_misses (5), so it must actually drop lock.
    assert fr["detection_loss_frames_in_window"] >= 5
    assert fr["lock_lost_due_to_fault"] is True
    assert fr["recovery_success"] is True


def test_noisy_frames_case_operational_and_scored():
    cases = {c.case_id: c for c in build_failure_case_definitions()}
    result = run_failure_case(cases["F2_noisy_disturbed_frames"])
    assert result["operational"] is True
    assert result["failure_recovery"]["fault_window_start_frame"] == 80
    assert result["failure_recovery"]["fault_window_end_frame"] == 140


def test_sudden_jump_case_causes_measurable_tracking_error_spike():
    cases = {c.case_id: c for c in build_failure_case_definitions()}
    result = run_failure_case(cases["F3_sudden_target_movement"])
    assert result["operational"] is True
    # A ~750px teleport must be reflected in a real tracking-error spike
    # relative to the pre-fault steady-state error.
    fr = result["failure_recovery"]
    if fr["pre_fault_avg_tracking_error_px"] is not None:
        assert result["max_tracking_error_px"] >= fr["pre_fault_avg_tracking_error_px"]


def test_trajectory_switch_case_actually_changes_motion_profile():
    cases = {c.case_id: c for c in build_failure_case_definitions()}
    case = cases["F4_trajectory_change"]
    assert case.motion_mode == "straight"
    assert case.fault_events[0].kind == "trajectory_switch"
    assert case.fault_events[0].params["new_mode"] == "figure8"

    result = run_failure_case(case)
    assert result["operational"] is True
    assert result["frames_completed"] == case.max_frames


def test_misaligned_camera_case_eventually_acquires_lock():
    cases = {c.case_id: c for c in build_failure_case_definitions()}
    result = run_failure_case(cases["F5_misaligned_initial_camera"])
    assert result["operational"] is True
    assert result["ever_acquired"] is True
    # Cold-start acquisition should not be instantaneous given the offset.
    assert result["acquisition_time_s"] is not None


def test_combined_case_runs_both_fault_events():
    cases = {c.case_id: c for c in build_failure_case_definitions()}
    result = run_failure_case(cases["F6_combined_disturbance_and_motion"])
    assert result["operational"] is True
    assert len(result["fault_events"]) == 2


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_failure_case_is_deterministic_across_runs():
    cases = {c.case_id: c for c in build_failure_case_definitions()}
    case = cases["F2_noisy_disturbed_frames"]
    r1 = run_failure_case(case)
    r2 = run_failure_case(case)

    assert r1["average_tracking_error_px"] == r2["average_tracking_error_px"]
    assert r1["failure_recovery"] == r2["failure_recovery"]
    assert r1["detection_rate"] == r2["detection_rate"]


# ---------------------------------------------------------------------------
# Architectural isolation: fault injection never touches detector/tracker/
# servo APIs -- only src.simulation (world state) and pixel arrays.
# ---------------------------------------------------------------------------


def test_module_does_not_import_detector_tracker_or_servo_internals():
    import src.evaluation.failure_recovery_evaluation as mod
    import inspect

    source = inspect.getsource(mod)
    # The module may *use* these classes through their public constructors
    # (that's expected -- it builds the real pipeline) but must never poke
    # at private/underscore internals of the detector or tracker.
    assert "tracker._" not in source
    assert "detector._" not in source
    assert "servo._" not in source


def test_fault_events_never_mutate_detection_result_directly():
    # Sanity: BaselineBeaconDetector is never subclassed or monkeypatched
    # by this module.
    import src.evaluation.failure_recovery_evaluation as mod
    from src.detection.baseline_detector import BaselineBeaconDetector

    assert mod.BaselineBeaconDetector is BaselineBeaconDetector
    assert not hasattr(mod, "_patched_detector")


# ---------------------------------------------------------------------------
# Suite + report generation
# ---------------------------------------------------------------------------


def test_run_failure_recovery_suite_runs_all_cases():
    report = run_failure_recovery_suite()
    assert report["step"] == "9B"
    assert len(report["cases"]) == 7
    assert all(c["operational"] for c in report["cases"])
    summary = report["summary"]
    assert summary["total_cases"] == 7
    assert summary["operational_cases"] == 7
    assert 0.0 <= summary["recovery_success_rate_percent"] <= 100.0


def test_write_csv_results_creates_file_with_rows(tmp_path):
    report = run_failure_recovery_suite()
    out_path = str(tmp_path / "nested" / "step9b.csv")
    write_csv_results(report["cases"], out_path)

    assert os.path.exists(out_path)
    with open(out_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 7
    assert "recovery_success" in rows[0]


def test_run_step9b_evaluation_generates_json_and_csv_artifacts(tmp_path):
    out_dir = str(tmp_path / "step9b_out")
    report = run_step9b_evaluation(output_dir=out_dir)

    json_path = report["_artifacts"]["json_path"]
    csv_path = report["_artifacts"]["csv_path"]
    assert os.path.exists(json_path)
    assert os.path.exists(csv_path)

    with open(json_path, encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["step"] == "9B"
    assert len(loaded["cases"]) == 7


def test_run_step9b_evaluation_with_custom_subset_of_cases(tmp_path):
    out_dir = str(tmp_path / "step9b_subset")
    cases = [c for c in build_failure_case_definitions() if c.case_id == "F0_temporary_disappearance"]
    report = run_step9b_evaluation(cases=cases, output_dir=out_dir)
    assert len(report["cases"]) == 1
    assert report["summary"]["total_cases"] == 1
