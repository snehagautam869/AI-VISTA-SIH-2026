"""
AI-VISTA: Performance Telemetry
Problem Statement: SIH26169 (Smart India Hackathon 2026)
Step 8 -- Performance Telemetry & Evaluation.

Additive telemetry/evaluation layer that produces objective performance
evidence for the existing Step 7B autonomous closed-loop tracking pipeline
(BaselineBeaconDetector -> KalmanTracker -> ServoController).

CRITICAL ARCHITECTURE CONTRACT (unchanged from Step 7B):
  - DetectionResult, BaseDetector, BaselineBeaconDetector, KalmanTracker,
    TrackState, PIDController, ServoController, and VirtualCamera are used
    strictly through their existing, already-tested public APIs. NONE of
    them are modified or subclassed here.
  - The detector and tracker are never given ground truth. Exactly as in
    `main.run_autonomous_simulation` / `tests/test_autotrack.py`, they only
    ever see the rendered 640x480 sensor frame.
  - Ground truth (the beacon's sensor-space position, obtained via the
    existing `VirtualCamera.target_sensor_coordinates()`) is read ONLY in
    this evaluation layer, strictly for scoring already-produced tracker
    output after the fact. It is never passed to the detector, tracker, or
    servo controller.
  - This module does not import or modify anything in src.evaluation
    .robustness_evaluator (Step 5B); that module is untouched and
    unrelated to this one.

This module is intentionally headless-only (no cv2 display/window calls,
mirroring `headless=True` in `run_autonomous_simulation`) so it can run in
CI/test environments and from a plain terminal.
"""

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.simulation.environment import VirtualEnvironment
from src.simulation.target import BeaconTarget
from src.simulation.motion import create_motion_model
from src.simulation.renderer import EnvironmentRenderer
from src.camera.virtual_camera import VirtualCamera
from src.detection.baseline_detector import BaselineBeaconDetector
from src.detection.base_detector import BaseDetector
from src.detection.detector_factory import create_detector, DEFAULT_DETECTOR_KIND
from src.tracking.kalman_tracker import KalmanTracker
from src.control.pid_controller import PIDController
from src.control.servo_controller import ServoController

from src.evaluation.performance_metrics import (
    FrameRecord,
    PerformanceMetrics,
    compute_metrics,
    build_report,
    write_json_report,
    write_csv_log,
    pixel_error as _pixel_error,
)


# ---------------------------------------------------------------------------
# Telemetry recorder
# ---------------------------------------------------------------------------


@dataclass
class TelemetryRecorder:
    """
    Collects one `FrameRecord` per frame during a tracking run.

    A thin, storage-only collector: it does not know about the detector,
    tracker, or camera -- callers hand it already-computed per-frame values
    and it appends a `FrameRecord`, computing the ground-truth pixel error
    itself (the one piece of scoring logic simple enough to inline).
    """

    records: List[FrameRecord] = field(default_factory=list)
    _sim_time_s: float = 0.0

    def reset(self) -> None:
        self.records.clear()
        self._sim_time_s = 0.0

    def record(
        self,
        frame_number: int,
        dt: float,
        wall_time_ms: float,
        detected: bool,
        locked: bool,
        tracked_position: Optional[Tuple[float, float]],
        ground_truth_position: Optional[Tuple[float, float]],
    ) -> FrameRecord:
        """Append and return one FrameRecord for the current frame."""
        self._sim_time_s += float(dt)

        tx, ty = (tracked_position if tracked_position is not None else (None, None))
        gx, gy = (ground_truth_position if ground_truth_position is not None else (None, None))

        rec = FrameRecord(
            frame_number=frame_number,
            sim_time_s=self._sim_time_s,
            dt=float(dt),
            wall_time_ms=float(wall_time_ms),
            detected=bool(detected),
            locked=bool(locked),
            tracked_x=tx,
            tracked_y=ty,
            gt_x=gx,
            gt_y=gy,
            pixel_error=_pixel_error(
                tracked_position if locked else None,
                ground_truth_position,
            ),
        )
        self.records.append(rec)
        return rec


# ---------------------------------------------------------------------------
# Evaluation harness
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
    detector: Optional[BaseDetector] = None,
):
    """
    Build one instance of the existing Step 7B pipeline components, wired
    identically to `main.run_autonomous_simulation` /
    `tests/test_autotrack.py::_build_pipeline`. No new tracking or control
    logic is introduced -- this just re-instantiates the already-tested
    public classes.

    `detector` (additive, optional): pass a pre-built `BaseDetector` (e.g.
    from `src.detection.detector_factory.create_detector`) to use in place
    of a fresh `BaselineBeaconDetector()`. Defaults to None, which
    preserves the exact original Step 8 behavior (always
    `BaselineBeaconDetector()`).
    """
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
    renderer = EnvironmentRenderer(environment=env, display_size=None)
    detector = detector if detector is not None else BaselineBeaconDetector()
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


def run_telemetry_evaluation(
    mode: str = "circular",
    max_frames: int = 300,
    world_size: Tuple[int, int] = (2000, 2000),
    camera_resolution: Tuple[int, int] = (640, 480),
    horizontal_fov: float = 4.0,
    vertical_fov: float = 3.0,
    beacon_size: int = 10,
    initial_beacon_pos: Tuple[float, float] = (1000.0, 1000.0),
    initial_camera_pos: Tuple[float, float] = (1000.0, 1000.0),
    dt: float = 1.0 / 30.0,
    recorder: Optional[TelemetryRecorder] = None,
    detector: Optional[BaseDetector] = None,
) -> TelemetryRecorder:
    """
    Run the existing autonomous closed-loop tracking pipeline headlessly for
    `max_frames` frames, recording one `FrameRecord` per frame.

    This reproduces exactly the same wiring as
    `main.run_autonomous_simulation(headless=True)`:

        VirtualEnvironment -> VirtualCamera (sensor crop)
            -> BaselineBeaconDetector (pixels only, no ground truth)
            -> KalmanTracker (predict + update from detections)
            -> ServoController (sensor error -> pan/tilt correction)
            -> VirtualCamera.change_pan()/change_tilt() (gimbal actuation)

    The one addition is that, after the pipeline step (i.e. AFTER the
    detector/tracker/servo have already produced their output from the
    sensor image alone), this evaluation layer separately reads the
    beacon's true sensor-space position via the existing
    `VirtualCamera.target_sensor_coordinates()` and records it alongside
    the tracker's estimate for later scoring. That ground-truth read has
    no path back into the detector, tracker, or servo controller.

    Args:
        mode: Beacon motion profile ("straight", "circular", "figure8",
            "random"), matching main.py's `--mode`.
        max_frames: Number of frames to simulate (must be > 0 to produce
            any telemetry; max_frames <= 0 returns an empty recorder).
        world_size, camera_resolution, horizontal_fov, vertical_fov,
            beacon_size, initial_beacon_pos, initial_camera_pos: Same
            meaning/defaults as `main.run_autonomous_simulation`.
        dt: Fixed nominal simulated timestep (seconds) used to advance the
            beacon motion model and the Kalman/PID/servo updates, matching
            `run_autonomous_simulation`'s internal `dt = 1.0 / 30.0`.
        recorder: Optional existing `TelemetryRecorder` to append into
            (mainly for tests). A fresh one is created if omitted.
        detector: Optional pre-built `BaseDetector` (additive, Step 9B).
            Defaults to None, which preserves the exact original
            `BaselineBeaconDetector()` behavior.

    Returns:
        TelemetryRecorder: the recorder containing one FrameRecord per
        simulated frame (empty if max_frames <= 0).
    """
    if recorder is None:
        recorder = TelemetryRecorder()

    if max_frames is None or max_frames <= 0:
        return recorder

    env, target, motion_model, camera, renderer, detector, tracker, servo = _build_pipeline(
        world_size=world_size,
        camera_resolution=camera_resolution,
        horizontal_fov=horizontal_fov,
        vertical_fov=vertical_fov,
        beacon_size=beacon_size,
        initial_beacon_pos=initial_beacon_pos,
        initial_camera_pos=initial_camera_pos,
        mode=mode,
        detector=detector,
    )

    for frame_idx in range(max_frames):
        # Kinematic step: advance the (ground-truth) beacon position.
        curr_pos = target.get_position()
        new_x, new_y = motion_model.update(current_pos=curr_pos, dt=dt)
        target.update_position(new_x, new_y)

        # Render full world canvas, then extract the sensor crop -- the
        # ONLY input the detector/tracker/servo pipeline is allowed to see.
        world_canvas = renderer.render_frame(
            target=target, camera=camera, motion_mode=mode, frame_idx=frame_idx, fps=0.0
        )
        raw_camera_view = camera.get_camera_view(world_canvas)

        # ---------------- CLOSED-LOOP TRACKING PIPELINE (measured) ----------------
        t_start = time.perf_counter()
        detection = detector.detect(raw_camera_view)
        track_state = tracker.step(detection, dt)
        servo_cmd = servo.compute(locked=track_state.locked, position=track_state.position, dt=dt)
        wall_time_ms = (time.perf_counter() - t_start) * 1000.0
        # ---------------------------------------------------------------------------

        camera.change_pan(servo_cmd.pan_delta_deg, dt=dt)
        camera.change_tilt(servo_cmd.tilt_delta_deg, dt=dt)

        # ---- Evaluation-layer-only ground truth (never seen by the pipeline) ----
        if camera.is_target_in_fov((target.x, target.y)):
            ground_truth_position = camera.target_sensor_coordinates((target.x, target.y))
        else:
            ground_truth_position = None
        # ---------------------------------------------------------------------------

        recorder.record(
            frame_number=frame_idx,
            dt=dt,
            wall_time_ms=wall_time_ms,
            detected=detection.detected,
            locked=track_state.locked,
            tracked_position=track_state.position,
            ground_truth_position=ground_truth_position,
        )

    return recorder


def run_step8_evaluation(
    mode: str = "circular",
    max_frames: int = 300,
    world_size: Tuple[int, int] = (2000, 2000),
    camera_resolution: Tuple[int, int] = (640, 480),
    horizontal_fov: float = 4.0,
    vertical_fov: float = 3.0,
    beacon_size: int = 10,
    initial_beacon_pos: Tuple[float, float] = (1000.0, 1000.0),
    initial_camera_pos: Tuple[float, float] = (1000.0, 1000.0),
    dt: float = 1.0 / 30.0,
    output_dir: str = "data/output",
    json_filename: str = "step8_performance_report.json",
    csv_filename: str = "step8_performance_log.csv",
    write_csv: bool = True,
    detector_kind: str = DEFAULT_DETECTOR_KIND,
    yolo_weights: Optional[str] = None,
    yolo_conf: float = 0.25,
) -> Dict[str, Any]:
    """
    End-to-end Step 8 entry point: run the telemetry evaluation harness,
    compute aggregate performance metrics, and persist the JSON report
    (and, if `write_csv`, the per-frame CSV log) under `output_dir`.

    `detector_kind`/`yolo_weights`/`yolo_conf` (additive, Step 9B):
    selects "baseline" (default -- exactly reproduces the original Step 8
    behavior/report) or "yolo" (falls back to "baseline" automatically,
    with a printed message, if YOLO is unavailable). The report's
    "configuration.detector" field always reflects the detector that
    ACTUALLY ran, never the one merely requested.

    Returns:
        The full report dict (identical to what is written to the JSON
        file), plus an `_artifacts` key with the written file path(s).
    """
    selection = create_detector(
        kind=detector_kind, yolo_weights=yolo_weights, yolo_conf=yolo_conf
    )

    recorder = run_telemetry_evaluation(
        mode=mode,
        max_frames=max_frames,
        world_size=world_size,
        camera_resolution=camera_resolution,
        horizontal_fov=horizontal_fov,
        vertical_fov=vertical_fov,
        beacon_size=beacon_size,
        initial_beacon_pos=initial_beacon_pos,
        initial_camera_pos=initial_camera_pos,
        dt=dt,
        detector=selection.detector,
    )

    metrics: PerformanceMetrics = compute_metrics(recorder.records)

    configuration = {
        "trajectory_mode": mode,
        "requested_max_frames": max_frames,
        "world_size": list(world_size),
        "camera_resolution": list(camera_resolution),
        "horizontal_fov_deg": horizontal_fov,
        "vertical_fov_deg": vertical_fov,
        "beacon_size_px": beacon_size,
        "initial_beacon_pos": list(initial_beacon_pos),
        "initial_camera_pos": list(initial_camera_pos),
        "nominal_dt_s": dt,
        "requested_detector": selection.requested_kind,
        "detector": selection.detector.name,
        "detector_fell_back_to_baseline": selection.fell_back,
        "tracker": "KalmanTracker (constant-velocity)",
        "controller": "ServoController + PIDController (pan/tilt)",
    }

    report = build_report(metrics, recorder.records, configuration)

    json_path = os.path.join(output_dir, json_filename)
    write_json_report(report, json_path)
    artifacts = {"json_path": json_path}

    if write_csv:
        csv_path = os.path.join(output_dir, csv_filename)
        write_csv_log(recorder.records, csv_path)
        artifacts["csv_path"] = csv_path

    report["_artifacts"] = artifacts
    return report


if __name__ == "__main__":
    result = run_step8_evaluation()
    print(json.dumps(result["metrics"], indent=2))
