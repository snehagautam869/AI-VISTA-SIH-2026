"""
AI-VISTA: Performance Metrics
Problem Statement: SIH26169 (Smart India Hackathon 2026)
Step 8 -- Performance Telemetry & Evaluation.

Pure, dependency-light metric definitions and aggregation for scoring the
existing closed-loop tracking pipeline (Step 7B: BaselineBeaconDetector ->
KalmanTracker -> ServoController) against ground truth.

CRITICAL ARCHITECTURE CONTRACT:
  - This module NEVER imports BaselineBeaconDetector, KalmanTracker,
    ServoController, VirtualCamera, BeaconTarget, or any other pipeline /
    simulation component. It only consumes plain `FrameRecord` telemetry
    rows (defined here) that some other layer (src.evaluation.telemetry)
    has already produced.
  - Ground truth (`gt_x` / `gt_y` on a FrameRecord) is used here ONLY to
    score already-produced tracker output after the fact. Nothing in this
    module feeds ground truth back into detection, tracking, or control --
    it is a read-only, downstream scoring layer.

Metric definitions (frame i of N total frames, 0-indexed):

    pixel error_i        = sqrt((tracked_x_i - gt_x_i)^2 + (tracked_y_i - gt_y_i)^2)
                            Only defined when the tracker is LOCKED with a
                            valid tracked position AND ground truth is
                            available for that frame. Undefined frames are
                            excluded from average/max/RMSE below (they are
                            not counted as zero error).

    RMSE                 = sqrt(mean(error_i^2))   over all defined error_i

    average FPS          = total_frames / total_wall_duration_s
                            (total_wall_duration_s is the sum of the real
                            wall-clock time spent executing the
                            detect -> track -> servo pipeline per frame --
                            NOT the nominal simulated dt. This is what
                            makes FPS/latency genuine performance evidence
                            rather than a restatement of the fixed
                            simulation timestep.)

    avg frame time (ms)  = mean(wall_time_ms_i)

    acquisition time (s) = sim_time_s at the first frame where the tracker
                            is locked, measured from evaluation start
                            (sim_time_s == 0 at the start of frame 0).
                            None if the tracker is never acquired.

    target-loss event    = a transition from locked=True (frame i-1) to
                            locked=False (frame i). A track that starts
                            unlocked and has not yet acquired is NOT a
                            loss event (there is nothing to lose yet).

    target loss rate (%) = (frames with locked=False) / total_frames * 100
                            (per the project specification; this counts
                            every non-locked frame, including frames
                            before the initial acquisition, not just
                            frames following a loss event.)

    lock retention (%)   = (frames with locked=True) / total_frames * 100
                            (== 100 - target loss rate, by construction.)

    re-acquisition time  = for each loss event, the elapsed sim_time_s
                            between the loss event and the next
                            subsequent locked frame. Reported as the mean
                            over all *resolved* loss events. A loss event
                            with no later lock before the simulation ends
                            (e.g. "target lost at end of simulation") is
                            NOT resolved -- it is excluded from the mean
                            (never treated as zero or infinite duration)
                            and flagged via `unresolved_loss_at_end` /
                            `edge_case_notes` instead.
"""

import csv
import json
import math
import os
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Per-frame telemetry record
# ---------------------------------------------------------------------------


@dataclass
class FrameRecord:
    """
    One row of raw telemetry captured for a single simulated frame.

    Attributes:
        frame_number: 0-indexed frame counter.
        sim_time_s: Cumulative *simulated* elapsed time (sum of dt values)
            at the end of this frame. Deterministic and reproducible --
            used for acquisition/re-acquisition timing.
        dt: Simulated timestep (seconds) used for this frame's
            predict/servo update.
        wall_time_ms: Real wall-clock time (milliseconds) spent executing
            the detect -> track -> servo pipeline for this frame. Used for
            FPS / latency performance evidence.
        detected: Whether BaselineBeaconDetector reported a detection this
            frame (detection status).
        locked: Whether KalmanTracker considered the target locked/
            acquired this frame (tracking lock status).
        tracked_x / tracked_y: Tracker's estimated sensor-space position
            this frame, or None if unlocked.
        gt_x / gt_y: Ground-truth sensor-space beacon position this frame
            (evaluation layer only -- never seen by the detector/tracker/
            servo), or None if unavailable (e.g. beacon fully outside the
            simulated world).
        pixel_error: Precomputed sqrt((tracked-gt)^2) distance for this
            frame, or None if undefined (unlocked, or no ground truth).
    """

    frame_number: int
    sim_time_s: float
    dt: float
    wall_time_ms: float
    detected: bool
    locked: bool
    tracked_x: Optional[float] = None
    tracked_y: Optional[float] = None
    gt_x: Optional[float] = None
    gt_y: Optional[float] = None
    pixel_error: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_number": self.frame_number,
            "sim_time_s": round(self.sim_time_s, 6),
            "dt": round(self.dt, 6),
            "wall_time_ms": round(self.wall_time_ms, 4),
            "detected": self.detected,
            "locked": self.locked,
            "tracked_x": round(self.tracked_x, 3) if self.tracked_x is not None else None,
            "tracked_y": round(self.tracked_y, 3) if self.tracked_y is not None else None,
            "gt_x": round(self.gt_x, 3) if self.gt_x is not None else None,
            "gt_y": round(self.gt_y, 3) if self.gt_y is not None else None,
            "pixel_error": round(self.pixel_error, 3) if self.pixel_error is not None else None,
        }


CSV_FIELDNAMES: Tuple[str, ...] = (
    "frame_number",
    "sim_time_s",
    "dt",
    "wall_time_ms",
    "detected",
    "locked",
    "tracked_x",
    "tracked_y",
    "gt_x",
    "gt_y",
    "pixel_error",
)


# ---------------------------------------------------------------------------
# Pure metric math
# ---------------------------------------------------------------------------


def pixel_error(tracked: Optional[Tuple[float, float]], ground_truth: Optional[Tuple[float, float]]) -> Optional[float]:
    """
    Euclidean pixel distance between a tracked position and ground truth.

        error = sqrt((tracked_x - gt_x)^2 + (tracked_y - gt_y)^2)

    Returns None if either position is unavailable.
    """
    if tracked is None or ground_truth is None:
        return None
    tx, ty = tracked
    gx, gy = ground_truth
    if tx is None or ty is None or gx is None or gy is None:
        return None
    return math.hypot(float(tx) - float(gx), float(ty) - float(gy))


def rmse(errors: List[float]) -> Optional[float]:
    """RMSE = sqrt(mean(error^2)). None for an empty list (undefined, not zero)."""
    if not errors:
        return None
    mean_sq = sum(e * e for e in errors) / len(errors)
    return math.sqrt(mean_sq)


def mean(values: List[float]) -> Optional[float]:
    """Arithmetic mean. None for an empty list (undefined, not zero)."""
    if not values:
        return None
    return statistics.fmean(values)


# ---------------------------------------------------------------------------
# Aggregate performance metrics
# ---------------------------------------------------------------------------


@dataclass
class PerformanceMetrics:
    """Aggregate Step 8 performance metrics computed from a list of FrameRecord rows."""

    total_frames: int = 0
    total_simulation_duration_s: float = 0.0
    total_wall_duration_s: float = 0.0
    average_fps: Optional[float] = None
    average_frame_time_ms: Optional[float] = None
    average_tracking_error_px: Optional[float] = None
    max_tracking_error_px: Optional[float] = None
    rmse_tracking_error_px: Optional[float] = None
    acquisition_time_s: Optional[float] = None
    num_target_loss_events: int = 0
    target_loss_rate_percent: float = 0.0
    reacquisition_time_s: Optional[float] = None
    lock_retention_rate_percent: float = 0.0
    unresolved_loss_at_end: bool = False
    ever_acquired: bool = False
    edge_case_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        def r(v, nd=4):
            return round(v, nd) if isinstance(v, float) else v

        return {
            "total_frames": self.total_frames,
            "total_simulation_duration_s": r(self.total_simulation_duration_s, 4),
            "total_wall_duration_s": r(self.total_wall_duration_s, 6),
            "average_fps": r(self.average_fps),
            "average_frame_time_ms": r(self.average_frame_time_ms),
            "average_tracking_error_px": r(self.average_tracking_error_px, 3),
            "max_tracking_error_px": r(self.max_tracking_error_px, 3),
            "rmse_tracking_error_px": r(self.rmse_tracking_error_px, 3),
            "acquisition_time_s": r(self.acquisition_time_s, 4),
            "num_target_loss_events": self.num_target_loss_events,
            "target_loss_rate_percent": r(self.target_loss_rate_percent, 3),
            "reacquisition_time_s": r(self.reacquisition_time_s, 4),
            "lock_retention_rate_percent": r(self.lock_retention_rate_percent, 3),
            "unresolved_loss_at_end": self.unresolved_loss_at_end,
            "ever_acquired": self.ever_acquired,
            "edge_case_notes": list(self.edge_case_notes),
        }


def compute_metrics(records: List[FrameRecord]) -> PerformanceMetrics:
    """
    Compute all Step 8 aggregate metrics from raw per-frame telemetry.

    Handles, without raising:
      - zero frames
      - no detection ever
      - no lock ever (never acquired)
      - target lost at the very end of the simulation (unresolved)
      - very short simulations (1-2 frames)
    """
    metrics = PerformanceMetrics()
    total_frames = len(records)
    metrics.total_frames = total_frames

    if total_frames == 0:
        metrics.edge_case_notes.append("no_frames_recorded")
        return metrics

    # --- Duration / throughput -------------------------------------------------
    metrics.total_simulation_duration_s = sum(r.dt for r in records)
    metrics.total_wall_duration_s = sum(r.wall_time_ms for r in records) / 1000.0

    if metrics.total_wall_duration_s > 0:
        metrics.average_fps = total_frames / metrics.total_wall_duration_s
    else:
        metrics.edge_case_notes.append("zero_wall_duration_fps_undefined")

    frame_times = [r.wall_time_ms for r in records]
    metrics.average_frame_time_ms = mean(frame_times)

    # --- Tracking accuracy -------------------------------------------------
    errors = [r.pixel_error for r in records if r.pixel_error is not None]
    metrics.average_tracking_error_px = mean(errors)
    metrics.max_tracking_error_px = max(errors) if errors else None
    metrics.rmse_tracking_error_px = rmse(errors)
    if not errors:
        metrics.edge_case_notes.append("no_scored_frames_tracking_error_undefined")

    # --- Lock / loss bookkeeping ---------------------------------------------
    locked_frames = sum(1 for r in records if r.locked)
    metrics.lock_retention_rate_percent = (locked_frames / total_frames) * 100.0
    metrics.target_loss_rate_percent = 100.0 - metrics.lock_retention_rate_percent

    first_lock_idx: Optional[int] = None
    loss_events: List[int] = []  # indices where a locked->unlocked transition occurs
    prev_locked = False
    for i, r in enumerate(records):
        if r.locked and first_lock_idx is None:
            first_lock_idx = i
        if prev_locked and not r.locked:
            loss_events.append(i)
        prev_locked = r.locked

    metrics.ever_acquired = first_lock_idx is not None
    if first_lock_idx is not None:
        metrics.acquisition_time_s = records[first_lock_idx].sim_time_s
    else:
        metrics.edge_case_notes.append("target_never_acquired")

    metrics.num_target_loss_events = len(loss_events)

    # --- Re-acquisition time (mean over resolved loss events) --------------
    reacquisition_durations: List[float] = []
    for loss_idx in loss_events:
        loss_time = records[loss_idx].sim_time_s
        reacquired_time: Optional[float] = None
        for j in range(loss_idx, total_frames):
            if records[j].locked:
                reacquired_time = records[j].sim_time_s
                break
        if reacquired_time is not None:
            reacquisition_durations.append(reacquired_time - loss_time)
        else:
            metrics.unresolved_loss_at_end = True

    metrics.reacquisition_time_s = mean(reacquisition_durations)
    if loss_events and not reacquisition_durations:
        metrics.edge_case_notes.append("all_loss_events_unresolved")
    if metrics.unresolved_loss_at_end:
        metrics.edge_case_notes.append("target_lost_at_end_of_simulation")

    if total_frames < 5:
        metrics.edge_case_notes.append("very_short_simulation")

    return metrics


# ---------------------------------------------------------------------------
# SIH reference thresholds (requirements, NOT measured/achieved values)
# ---------------------------------------------------------------------------

SIH_REFERENCE_THRESHOLDS: Dict[str, Any] = {
    "_label": "SIH Problem Statement 4 reference/requirement targets -- NOT achieved values",
    "_note": (
        "These are representative coarse-alignment performance targets used to "
        "judge the measured values in this report. Confirm against the exact "
        "current-cycle SIH PS4 document text before citing them externally."
    ),
    "min_average_fps": 30.0,
    "max_average_frame_time_ms": 33.3,
    "max_average_tracking_error_px": 5.0,
    "max_acquisition_time_s": 2.0,
    "max_target_loss_rate_percent": 5.0,
    "max_reacquisition_time_s": 1.0,
    "min_lock_retention_rate_percent": 95.0,
}


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def build_report(
    metrics: PerformanceMetrics,
    records: List[FrameRecord],
    configuration: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble the full Step 8 JSON-serializable performance report."""
    return {
        "step": "8",
        "title": "AI-VISTA Performance Telemetry & Evaluation Report",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": configuration,
        "metrics": metrics.to_dict(),
        "sih_reference_thresholds": SIH_REFERENCE_THRESHOLDS,
        "frame_count_in_log": len(records),
    }


def write_json_report(report: Dict[str, Any], path: str) -> str:
    """Write `report` as pretty-printed JSON to `path`, creating parent dirs as needed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return path


def write_csv_log(records: List[FrameRecord], path: str) -> str:
    """Write one CSV row per FrameRecord to `path`, creating parent dirs as needed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_FIELDNAMES))
        writer.writeheader()
        for r in records:
            writer.writerow(r.to_dict())
    return path
