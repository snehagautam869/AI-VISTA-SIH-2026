"""
AI-VISTA: Closed-Loop Failure & Recovery Evaluation
Problem Statement: SIH26169 (Smart India Hackathon 2026)
Step 9B -- Failure / Recovery Evaluation.

Additive evaluation layer, sibling to `src.evaluation.robust_tracking_evaluation`
(Step 9A), that stress-tests the COMPLETE existing closed-loop tracking
pipeline (Step 7B) under deliberately injected FAULT EVENTS -- transient
conditions that are expected to make the tracker lose lock -- and measures
whether/how well the pipeline recovers on its own once the fault clears:

    VirtualEnvironment -> VirtualCamera -> [Fault Injection Layer] ->
    BaselineBeaconDetector -> KalmanTracker -> ServoController/PID ->
    VirtualCamera -> Telemetry/Evaluation

CRITICAL ARCHITECTURE CONTRACT (unchanged from Step 7B / 8 / 9A):
  - VirtualEnvironment, BeaconTarget, motion models, EnvironmentRenderer,
    VirtualCamera, BaselineBeaconDetector, KalmanTracker, PIDController,
    and ServoController are used strictly through their existing,
    already-tested public APIs. NONE of them are modified or subclassed
    here.
  - The detector, tracker, and servo controller are NEVER given ground
    truth, a fault label, or a scenario identifier -- they only ever see
    the (possibly disturbed / possibly beacon-absent) sensor frame,
    exactly as in `main.run_autonomous_simulation`.
  - Ground truth (the beacon's true world/sensor position) and simulation
    state (target position, camera pan/tilt) are read/written ONLY by this
    evaluation layer, exactly as already established by
    `src.evaluation.robust_tracking_evaluation` (Step 9A):
      * Reading ground truth to score tracker output is already standard
        practice in this evaluation package.
      * WRITING simulation-level ground truth (moving the beacon, or
        pre-setting the camera's initial gimbal angle before frame 0) is
        the mechanism this module uses to *inject* a fault -- it never
        reaches into the detector/tracker/servo to force a particular
        output. This mirrors how a real test rig would inject faults: by
        manipulating the physical/simulated world, not by cheating inside
        the algorithm under test.
  - This module does not import or modify `robustness_evaluator.py`
    (Step 5B), `telemetry.py` (Step 8), or `robust_tracking_evaluation.py`
    (Step 9A); it is purely additive and reuses their shared
    `performance_metrics.py` scoring primitives and `TelemetryRecorder`.
  - Pixel-space faults reuse the exact same, already-tested,
    ground-truth-free functions in `src.disturbances.image_disturbances`
    used by Step 9A (no new pixel transforms are invented here beyond
    plain reuse).

This module is headless-only (no cv2 display/window calls), mirroring
`headless=True` in `run_autonomous_simulation`, so it runs in CI/test
environments and from a plain terminal.

Fault types (`FaultEvent.kind`):
  - "occlusion":            beacon is moved far outside the camera's FOV
                             for [start_frame, end_frame), simulating a
                             temporary physical beacon disappearance
                             (e.g. behind an obstacle), then restored to
                             its natural trajectory position afterward.
  - "blackout":              every pixel of the sensor frame is driven to
                             0 for [start_frame, end_frame) -- a total
                             signal-loss fault that reliably drives the
                             detector to zero consecutive detections,
                             exercising the tracker's
                             `max_consecutive_misses` drop-lock logic.
  - "heavy_noise":           severe Gaussian sensor noise is applied for
                             [start_frame, end_frame), exercising
                             degraded-but-not-zero detection conditions.
  - "sudden_jump":           at `start_frame`, the beacon is teleported by
                             a large offset (instead of following its
                             normal motion model for that one frame),
                             simulating an abrupt, discontinuous target
                             movement.
  - "trajectory_switch":     at `start_frame`, the beacon's motion model
                             is swapped for a different motion profile,
                             simulating a genuine trajectory change
                             (e.g. straight -> circular) rather than a
                             single discontinuity.
  - "misaligned_start":      the camera's initial pan/tilt is offset so
                             the beacon starts outside the FOV at frame 0,
                             simulating a misaligned/uncalibrated camera
                             that must cold-acquire the target.

Multiple fault events may be combined in one case (e.g. "heavy_noise" +
"sudden_jump" overlapping in time) to cover the mandatory "combined
disturbance + motion" scenario.
"""

import csv
import json
import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from src.simulation.environment import VirtualEnvironment
from src.simulation.target import BeaconTarget
from src.simulation.motion import create_motion_model
from src.simulation.renderer import EnvironmentRenderer
from src.camera.virtual_camera import VirtualCamera
from src.detection.baseline_detector import BaselineBeaconDetector
from src.tracking.kalman_tracker import KalmanTracker
from src.control.pid_controller import PIDController
from src.control.servo_controller import ServoController

from src.disturbances.image_disturbances import add_gaussian_noise

from src.evaluation.performance_metrics import (
    FrameRecord,
    PerformanceMetrics,
    compute_metrics,
    write_json_report,
)
from src.evaluation.telemetry import TelemetryRecorder


BASE_SEED = 4242
OCCLUSION_PARK_MARGIN = 5000.0  # world-units offset, guaranteed outside any realistic FOV
HEAVY_NOISE_SIGMA = 45.0
SUDDEN_JUMP_OFFSET = (600.0, -450.0)


# ---------------------------------------------------------------------------
# Fault event definitions
# ---------------------------------------------------------------------------


@dataclass
class FaultEvent:
    """
    One injected fault, active over the half-open frame range
    [start_frame, end_frame) (end_frame exclusive). "instant" fault kinds
    (`sudden_jump`, `trajectory_switch`) fire once at `start_frame` and
    have no meaningful `end_frame` (it is accepted but ignored beyond
    labeling); their "duration" downstream is whatever it takes the
    pipeline to recover, which is exactly what this module measures.
    """

    kind: str
    start_frame: int
    end_frame: int = -1  # -1 => open-ended / instantaneous, resolved at build time
    params: Dict[str, Any] = field(default_factory=dict)

    def is_active(self, frame_idx: int) -> bool:
        if self.kind in ("sudden_jump", "trajectory_switch", "misaligned_start"):
            return False  # instantaneous / setup-time faults, not a per-frame window
        return self.start_frame <= frame_idx < self.end_frame


@dataclass
class FailureCaseDefinition:
    """Definition of a single Step 9B failure/recovery evaluation case."""

    case_id: str
    name: str
    motion_mode: str
    max_frames: int
    fault_events: List[FaultEvent] = field(default_factory=list)
    initial_pan_offset_deg: float = 0.0
    initial_tilt_offset_deg: float = 0.0
    covers: List[str] = field(default_factory=list)


def build_failure_case_definitions() -> List[FailureCaseDefinition]:
    """
    Build the fixed, reproducible list of Step 9B failure/recovery cases.

    Covers, per the Step 9B specification:
      - temporary beacon disappearance
      - consecutive missed detections
      - noisy/disturbed frames
      - sudden target movement
      - trajectory changes
      - misaligned initial camera
      - combined disturbance + motion
    """
    return [
        FailureCaseDefinition(
            case_id="F0_temporary_disappearance",
            name="Temporary beacon disappearance (moved out of FOV, then restored)",
            motion_mode="circular",
            max_frames=240,
            fault_events=[FaultEvent(kind="occlusion", start_frame=80, end_frame=110)],
            covers=["temporary_beacon_disappearance"],
        ),
        FailureCaseDefinition(
            case_id="F1_consecutive_missed_detections",
            name="Consecutive missed detections (total signal blackout)",
            motion_mode="circular",
            max_frames=240,
            fault_events=[FaultEvent(kind="blackout", start_frame=80, end_frame=95)],
            covers=["consecutive_missed_detections"],
        ),
        FailureCaseDefinition(
            case_id="F2_noisy_disturbed_frames",
            name="Severe sensor noise burst (degraded, not absent, signal)",
            motion_mode="circular",
            max_frames=240,
            fault_events=[
                FaultEvent(kind="heavy_noise", start_frame=80, end_frame=140, params={"sigma": HEAVY_NOISE_SIGMA})
            ],
            covers=["noisy_disturbed_frames"],
        ),
        FailureCaseDefinition(
            case_id="F3_sudden_target_movement",
            name="Sudden discontinuous target movement (teleport)",
            motion_mode="circular",
            max_frames=240,
            fault_events=[FaultEvent(kind="sudden_jump", start_frame=100, params={"offset": SUDDEN_JUMP_OFFSET})],
            covers=["sudden_target_movement"],
        ),
        FailureCaseDefinition(
            case_id="F4_trajectory_change",
            name="Mid-run trajectory change (straight -> figure8)",
            motion_mode="straight",
            max_frames=240,
            fault_events=[FaultEvent(kind="trajectory_switch", start_frame=100, params={"new_mode": "figure8"})],
            covers=["trajectory_changes"],
        ),
        FailureCaseDefinition(
            case_id="F5_misaligned_initial_camera",
            name="Misaligned/uncalibrated initial camera (cold acquisition off-boresight)",
            motion_mode="circular",
            max_frames=240,
            fault_events=[FaultEvent(kind="misaligned_start", start_frame=0)],
            initial_pan_offset_deg=2.5,
            initial_tilt_offset_deg=-2.0,
            covers=["misaligned_initial_camera"],
        ),
        FailureCaseDefinition(
            case_id="F6_combined_disturbance_and_motion",
            name="Combined: severe noise burst overlapping a sudden target movement",
            motion_mode="circular",
            max_frames=240,
            fault_events=[
                FaultEvent(kind="heavy_noise", start_frame=90, end_frame=150, params={"sigma": HEAVY_NOISE_SIGMA}),
                FaultEvent(kind="sudden_jump", start_frame=110, params={"offset": SUDDEN_JUMP_OFFSET}),
            ],
            covers=["combined_disturbance_and_motion"],
        ),
    ]


# ---------------------------------------------------------------------------
# Pipeline construction (mirrors telemetry._build_pipeline / Step 9A
# _build_pipeline exactly -- no new detection, tracking, or control logic)
# ---------------------------------------------------------------------------


def _build_pipeline(
    world_size: Tuple[int, int],
    camera_resolution: Tuple[int, int],
    horizontal_fov: float,
    vertical_fov: float,
    beacon_size: int,
    initial_beacon_pos: Tuple[float, float],
    initial_camera_pos: Tuple[float, float],
    mode: str,
    initial_pan_offset_deg: float = 0.0,
    initial_tilt_offset_deg: float = 0.0,
):
    env = VirtualEnvironment(width=world_size[0], height=world_size[1])
    target = BeaconTarget(initial_position=initial_beacon_pos, size=beacon_size, shape="square")
    motion_model = create_motion_model(mode=mode, world_size=world_size, center=initial_beacon_pos)
    camera = VirtualCamera(
        world_size=world_size,
        initial_position=initial_camera_pos,
        output_resolution=camera_resolution,
        horizontal_fov=horizontal_fov,
        vertical_fov=vertical_fov,
        move_speed=20.0,
        pan_tilt_speed=0.25,
    )
    if initial_pan_offset_deg:
        camera.set_pan(camera.pan + initial_pan_offset_deg)
    if initial_tilt_offset_deg:
        camera.set_tilt(camera.tilt + initial_tilt_offset_deg)

    renderer = EnvironmentRenderer(environment=env, display_size=None)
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
    return env, target, motion_model, camera, renderer, detector, tracker, servo


# ---------------------------------------------------------------------------
# Fault application (world-state faults + pixel-space faults)
# ---------------------------------------------------------------------------


def _apply_world_faults(
    target: BeaconTarget,
    motion_model,
    world_size: Tuple[int, int],
    frame_idx: int,
    natural_pos: Tuple[float, float],
    active_events: List[FaultEvent],
) -> Tuple[Tuple[float, float], Any]:
    """
    Apply any active world-state (ground-truth-level) faults for this frame.

    Returns the (possibly overridden) beacon position and (possibly
    replaced) motion_model to use going forward. `natural_pos` is the
    position the motion model already computed this frame (before fault
    override) -- occlusion/jump faults may override it.
    """
    pos = natural_pos
    for ev in active_events:
        if ev.kind == "occlusion" and ev.is_active(frame_idx):
            # Park the beacon far outside any realistic FOV/world bounds.
            pos = (
                -OCCLUSION_PARK_MARGIN,
                -OCCLUSION_PARK_MARGIN,
            )
        elif ev.kind == "sudden_jump" and ev.start_frame == frame_idx:
            dx, dy = ev.params.get("offset", (0.0, 0.0))
            x, y = pos
            new_x = min(max(x + dx, 0.0), float(world_size[0]))
            new_y = min(max(y + dy, 0.0), float(world_size[1]))
            pos = (new_x, new_y)
        elif ev.kind == "trajectory_switch" and ev.start_frame == frame_idx:
            new_mode = ev.params.get("new_mode", "circular")
            motion_model = create_motion_model(mode=new_mode, world_size=world_size, center=pos)
    return pos, motion_model


def _apply_pixel_faults(image, frame_idx: int, active_events: List[FaultEvent], base_seed: int):
    """Apply any active pixel-space (image) faults for this frame, in order."""
    out = image
    for ev in active_events:
        if ev.kind == "blackout" and ev.is_active(frame_idx):
            out = out * 0
        elif ev.kind == "heavy_noise" and ev.is_active(frame_idx):
            sigma = ev.params.get("sigma", HEAVY_NOISE_SIGMA)
            frame_seed = int(base_seed) * 100_000 + int(frame_idx)
            out = add_gaussian_noise(out, sigma=sigma, seed=frame_seed)
    return out


# ---------------------------------------------------------------------------
# Failure-window scoring (detection loss / lock loss / recovery / reacq.)
# ---------------------------------------------------------------------------


def _fault_window_bounds(fault_events: List[FaultEvent], total_frames: int) -> Tuple[int, int]:
    """
    Compute a single [start, end) "fault window" covering every event in a
    case, used to score detection-loss-during-fault and recovery-after-fault.
    Instantaneous faults (sudden_jump/trajectory_switch/misaligned_start)
    contribute just their start_frame as a 1-frame window; the true
    "recovery tail" that follows is scored regardless via the reacquisition
    logic below, which looks for the loss event nearest the window.
    """
    starts: List[int] = []
    ends: List[int] = []
    for ev in fault_events:
        starts.append(ev.start_frame)
        if ev.kind in ("sudden_jump", "trajectory_switch", "misaligned_start"):
            ends.append(ev.start_frame + 1)
        else:
            ends.append(ev.end_frame if ev.end_frame > 0 else ev.start_frame + 1)
    if not starts:
        return (0, 0)
    return (min(starts), min(max(ends), total_frames))


def _score_failure_case(records: List[FrameRecord], fault_events: List[FaultEvent]) -> Dict[str, Any]:
    """
    Compute Step 9B failure-specific metrics from raw per-frame telemetry:
      detection loss, lock loss, recovery, reacquisition time, recovery
      success, and tracking error before/after the fault window.
    """
    total_frames = len(records)
    win_start, win_end = _fault_window_bounds(fault_events, total_frames)

    notes: List[str] = []
    if total_frames == 0:
        notes.append("no_frames_recorded")
        return {
            "fault_window_start_frame": win_start,
            "fault_window_end_frame": win_end,
            "detection_loss_frames_in_window": 0,
            "detection_loss_rate_in_window_percent": None,
            "lock_lost_due_to_fault": False,
            "loss_event_frame": None,
            "recovered": False,
            "reacquisition_time_s": None,
            "recovery_success": False,
            "pre_fault_avg_tracking_error_px": None,
            "post_recovery_avg_tracking_error_px": None,
            "notes": notes,
        }

    window_records = [r for r in records if win_start <= r.frame_number < win_end]
    detection_loss_frames = sum(1 for r in window_records if not r.detected)
    detection_loss_rate = (
        (detection_loss_frames / len(window_records)) * 100.0 if window_records else None
    )

    # Was the tracker LOCKED immediately before the fault window began?
    pre_fault_records = [r for r in records if r.frame_number < win_start]
    was_locked_before = pre_fault_records[-1].locked if pre_fault_records else False

    # Find the first locked->unlocked transition at/after the fault window
    # start (the loss event this fault plausibly caused). Walk
    # chronologically from the start of the window, seeded with whatever
    # the lock state was immediately before the window began.
    loss_event_frame: Optional[int] = None
    prev_locked = was_locked_before
    for r in records:
        if r.frame_number < win_start:
            continue
        if prev_locked and not r.locked:
            loss_event_frame = r.frame_number
            break
        prev_locked = r.locked

    lock_lost_due_to_fault = loss_event_frame is not None

    reacquisition_time_s: Optional[float] = None
    recovered = False
    if lock_lost_due_to_fault:
        loss_record = next(r for r in records if r.frame_number == loss_event_frame)
        for r in records:
            if r.frame_number > loss_event_frame and r.locked:
                reacquisition_time_s = r.sim_time_s - loss_record.sim_time_s
                recovered = True
                break
    else:
        # Never lost lock at all because of the fault -- pipeline rode
        # through it cleanly. That counts as a (trivial) recovery success
        # as long as it is still locked by the end of / after the window.
        post_window = [r for r in records if r.frame_number >= win_end]
        if post_window:
            recovered = post_window[-1].locked or any(r.locked for r in post_window)
        else:
            recovered = records[-1].locked

    recovery_success = bool(recovered)

    pre_fault_errors = [r.pixel_error for r in pre_fault_records if r.pixel_error is not None]
    post_records = [r for r in records if r.frame_number >= win_end]
    post_errors = [r.pixel_error for r in post_records if r.pixel_error is not None]

    def _mean(xs: List[float]) -> Optional[float]:
        return (sum(xs) / len(xs)) if xs else None

    if not lock_lost_due_to_fault and not was_locked_before:
        notes.append("never_locked_before_fault_window")
    if lock_lost_due_to_fault and not recovered:
        notes.append("unresolved_loss_never_recovered")
    if not window_records:
        notes.append("empty_fault_window")

    return {
        "fault_window_start_frame": win_start,
        "fault_window_end_frame": win_end,
        "detection_loss_frames_in_window": detection_loss_frames,
        "detection_loss_rate_in_window_percent": (
            round(detection_loss_rate, 3) if detection_loss_rate is not None else None
        ),
        "lock_lost_due_to_fault": lock_lost_due_to_fault,
        "loss_event_frame": loss_event_frame,
        "recovered": recovered,
        "reacquisition_time_s": (round(reacquisition_time_s, 4) if reacquisition_time_s is not None else None),
        "recovery_success": recovery_success,
        "pre_fault_avg_tracking_error_px": (
            round(_mean(pre_fault_errors), 3) if _mean(pre_fault_errors) is not None else None
        ),
        "post_recovery_avg_tracking_error_px": (
            round(_mean(post_errors), 3) if _mean(post_errors) is not None else None
        ),
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Case execution
# ---------------------------------------------------------------------------


def run_failure_case(
    case: FailureCaseDefinition,
    world_size: Tuple[int, int] = (2000, 2000),
    camera_resolution: Tuple[int, int] = (640, 480),
    horizontal_fov: float = 4.0,
    vertical_fov: float = 3.0,
    beacon_size: int = 10,
    initial_beacon_pos: Tuple[float, float] = (1000.0, 1000.0),
    initial_camera_pos: Tuple[float, float] = (1000.0, 1000.0),
    dt: float = 1.0 / 30.0,
    base_seed: int = BASE_SEED,
) -> Dict[str, Any]:
    """
    Run ONE Step 9B failure/recovery case end-to-end through the complete,
    unmodified closed-loop pipeline, injecting the case's fault event(s),
    and return its full result dict.

    Never raises: any exception encountered while building or running the
    pipeline is caught and reported via `operational=False` /
    `error_message`, so one failing case cannot abort the whole suite.
    """
    recorder = TelemetryRecorder()
    operational = True
    error_message: Optional[str] = None
    frames_completed = 0
    max_frames = case.max_frames
    motion_mode_label = case.motion_mode

    try:
        env, target, motion_model, camera, renderer, detector, tracker, servo = _build_pipeline(
            world_size=world_size,
            camera_resolution=camera_resolution,
            horizontal_fov=horizontal_fov,
            vertical_fov=vertical_fov,
            beacon_size=beacon_size,
            initial_beacon_pos=initial_beacon_pos,
            initial_camera_pos=initial_camera_pos,
            mode=case.motion_mode,
            initial_pan_offset_deg=case.initial_pan_offset_deg,
            initial_tilt_offset_deg=case.initial_tilt_offset_deg,
        )

        for frame_idx in range(max_frames):
            active_world_events = [e for e in case.fault_events if e.is_active(frame_idx) or e.start_frame == frame_idx]

            # Kinematic step: advance the (ground-truth) beacon position,
            # then let any active world-state fault override it.
            curr_pos = target.get_position()
            natural_x, natural_y = motion_model.update(current_pos=curr_pos, dt=dt)
            new_pos, motion_model = _apply_world_faults(
                target, motion_model, world_size, frame_idx, (natural_x, natural_y), active_world_events
            )
            target.update_position(new_pos[0], new_pos[1])
            if any(e.kind == "trajectory_switch" and e.start_frame == frame_idx for e in case.fault_events):
                motion_mode_label = next(
                    e.params.get("new_mode", motion_mode_label)
                    for e in case.fault_events
                    if e.kind == "trajectory_switch" and e.start_frame == frame_idx
                )

            world_canvas = renderer.render_frame(
                target=target, camera=camera, motion_mode=motion_mode_label, frame_idx=frame_idx, fps=0.0
            )
            raw_camera_view = camera.get_camera_view(world_canvas)

            # ---------------- PIXEL-SPACE FAULT INJECTION ----------------
            disturbed_view = _apply_pixel_faults(raw_camera_view, frame_idx, active_world_events, base_seed)

            # ---------------- CLOSED-LOOP TRACKING PIPELINE (measured) ----------------
            t_start = time.perf_counter()
            detection = detector.detect(disturbed_view)
            track_state = tracker.step(detection, dt)
            servo_cmd = servo.compute(locked=track_state.locked, position=track_state.position, dt=dt)
            wall_time_ms = (time.perf_counter() - t_start) * 1000.0
            # ---------------------------------------------------------------------------

            camera.change_pan(servo_cmd.pan_delta_deg, dt=dt)
            camera.change_tilt(servo_cmd.tilt_delta_deg, dt=dt)

            if camera.is_target_in_fov((target.x, target.y)):
                ground_truth_position = camera.target_sensor_coordinates((target.x, target.y))
            else:
                ground_truth_position = None

            recorder.record(
                frame_number=frame_idx,
                dt=dt,
                wall_time_ms=wall_time_ms,
                detected=detection.detected,
                locked=track_state.locked,
                tracked_position=track_state.position,
                ground_truth_position=ground_truth_position,
            )
            frames_completed = frame_idx + 1

    except Exception as exc:  # noqa: BLE001 - one bad case must not kill the suite
        operational = False
        error_message = f"{type(exc).__name__}: {exc}"

    metrics: PerformanceMetrics = compute_metrics(recorder.records)
    failure_metrics = _score_failure_case(recorder.records, case.fault_events)

    result: Dict[str, Any] = {
        "case_id": case.case_id,
        "name": case.name,
        "motion_mode": case.motion_mode,
        "covers": case.covers,
        "fault_events": [
            {"kind": e.kind, "start_frame": e.start_frame, "end_frame": e.end_frame, "params": e.params}
            for e in case.fault_events
        ],
        "requested_max_frames": max_frames,
        "frames_completed": frames_completed,
        "total_frames": metrics.total_frames,
        "detection_rate": (
            round(sum(1 for r in recorder.records if r.detected) / len(recorder.records), 4)
            if recorder.records
            else None
        ),
        "lock_retention_rate_percent": metrics.lock_retention_rate_percent,
        "num_target_loss_events": metrics.num_target_loss_events,
        "acquisition_time_s": metrics.acquisition_time_s,
        "ever_acquired": metrics.ever_acquired,
        "average_tracking_error_px": metrics.average_tracking_error_px,
        "rmse_tracking_error_px": metrics.rmse_tracking_error_px,
        "max_tracking_error_px": metrics.max_tracking_error_px,
        "average_fps": metrics.average_fps,
        "average_frame_time_ms": metrics.average_frame_time_ms,
        "operational": operational,
        "error_message": error_message,
        "edge_case_notes": metrics.edge_case_notes,
        "failure_recovery": failure_metrics,
    }
    return result


# ---------------------------------------------------------------------------
# Suite orchestration + report/CSV generation
# ---------------------------------------------------------------------------


def _summarize(case_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate cross-case summary counts (no fabricated thresholds)."""
    total = len(case_results)
    operational_count = sum(1 for r in case_results if r["operational"])
    recovered = [r for r in case_results if r["operational"]]
    recovery_flags = [r["failure_recovery"]["recovery_success"] for r in recovered]
    recovery_success_rate_percent = (
        round(100.0 * sum(1 for f in recovery_flags if f) / len(recovery_flags), 3) if recovery_flags else None
    )
    reacq_times = [
        r["failure_recovery"]["reacquisition_time_s"]
        for r in recovered
        if r["failure_recovery"]["reacquisition_time_s"] is not None
    ]
    mean_reacq = round(sum(reacq_times) / len(reacq_times), 4) if reacq_times else None
    return {
        "total_cases": total,
        "operational_cases": operational_count,
        "non_operational_cases": total - operational_count,
        "cases_with_lock_lost_due_to_fault": sum(
            1 for r in recovered if r["failure_recovery"]["lock_lost_due_to_fault"]
        ),
        "cases_recovered": sum(1 for f in recovery_flags if f),
        "recovery_success_rate_percent": recovery_success_rate_percent,
        "mean_reacquisition_time_s": mean_reacq,
    }


def run_failure_recovery_suite(
    cases: Optional[List[FailureCaseDefinition]] = None,
    world_size: Tuple[int, int] = (2000, 2000),
    camera_resolution: Tuple[int, int] = (640, 480),
    horizontal_fov: float = 4.0,
    vertical_fov: float = 3.0,
    beacon_size: int = 10,
    initial_beacon_pos: Tuple[float, float] = (1000.0, 1000.0),
    initial_camera_pos: Tuple[float, float] = (1000.0, 1000.0),
    dt: float = 1.0 / 30.0,
) -> Dict[str, Any]:
    """
    Run every Step 9B failure/recovery case end-to-end and assemble the
    full report dict (same content written to the JSON file by
    `run_step9b_evaluation`).
    """
    if cases is None:
        cases = build_failure_case_definitions()

    results = [
        run_failure_case(
            c,
            world_size=world_size,
            camera_resolution=camera_resolution,
            horizontal_fov=horizontal_fov,
            vertical_fov=vertical_fov,
            beacon_size=beacon_size,
            initial_beacon_pos=initial_beacon_pos,
            initial_camera_pos=initial_camera_pos,
            dt=dt,
        )
        for c in cases
    ]

    return {
        "step": "9B",
        "title": "AI-VISTA Closed-Loop Failure & Recovery Evaluation Report",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "world_size": list(world_size),
            "camera_resolution": list(camera_resolution),
            "horizontal_fov_deg": horizontal_fov,
            "vertical_fov_deg": vertical_fov,
            "beacon_size_px": beacon_size,
            "initial_beacon_pos": list(initial_beacon_pos),
            "initial_camera_pos": list(initial_camera_pos),
            "nominal_dt_s": dt,
            "detector": "BaselineCVDetector",
            "tracker": "KalmanTracker (constant-velocity)",
            "controller": "ServoController + PIDController (pan/tilt)",
        },
        "base_seed": BASE_SEED,
        "cases": results,
        "summary": _summarize(results),
    }


_CSV_FIELDNAMES: Tuple[str, ...] = (
    "case_id",
    "name",
    "motion_mode",
    "total_frames",
    "detection_rate",
    "lock_retention_rate_percent",
    "average_tracking_error_px",
    "rmse_tracking_error_px",
    "max_tracking_error_px",
    "average_fps",
    "fault_window_start_frame",
    "fault_window_end_frame",
    "detection_loss_frames_in_window",
    "detection_loss_rate_in_window_percent",
    "lock_lost_due_to_fault",
    "reacquisition_time_s",
    "recovery_success",
    "operational",
    "error_message",
)


def write_csv_results(case_results: List[Dict[str, Any]], path: str) -> str:
    """Write one CSV row per case result to `path`, creating parent dirs as needed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(_CSV_FIELDNAMES))
        writer.writeheader()
        for r in case_results:
            fr = r["failure_recovery"]
            row = {k: r.get(k) for k in _CSV_FIELDNAMES if k in r}
            row.update(
                {
                    "fault_window_start_frame": fr["fault_window_start_frame"],
                    "fault_window_end_frame": fr["fault_window_end_frame"],
                    "detection_loss_frames_in_window": fr["detection_loss_frames_in_window"],
                    "detection_loss_rate_in_window_percent": fr["detection_loss_rate_in_window_percent"],
                    "lock_lost_due_to_fault": fr["lock_lost_due_to_fault"],
                    "reacquisition_time_s": fr["reacquisition_time_s"],
                    "recovery_success": fr["recovery_success"],
                }
            )
            writer.writerow(row)
    return path


def run_step9b_evaluation(
    cases: Optional[List[FailureCaseDefinition]] = None,
    output_dir: str = "data/output",
    json_filename: str = "step9b_failure_recovery_report.json",
    csv_filename: str = "step9b_failure_recovery_results.csv",
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    End-to-end Step 9B entry point: run the full failure/recovery
    evaluation suite and persist the JSON report + CSV results table under
    `output_dir`.

    Returns:
        The full report dict (identical to what is written to the JSON
        file), plus an `_artifacts` key with the written file path(s).
    """
    report = run_failure_recovery_suite(cases=cases, **kwargs)

    json_path = os.path.join(output_dir, json_filename)
    write_json_report(report, json_path)

    csv_path = os.path.join(output_dir, csv_filename)
    write_csv_results(report["cases"], csv_path)

    report["_artifacts"] = {"json_path": json_path, "csv_path": csv_path}
    return report


if __name__ == "__main__":
    result = run_step9b_evaluation()
    print(json.dumps(result["summary"], indent=2))
