"""
AI-VISTA: Closed-Loop Robustness / Disturbance Evaluation
Problem Statement: SIH26169 (Smart India Hackathon 2026)
Step 9A -- Robustness / Disturbance Evaluation.

Additive evaluation layer that stress-tests the COMPLETE existing closed-loop
tracking pipeline (Step 7B) -- not just the detector in isolation (that is
what src.evaluation.robustness_evaluator / Step 5B already covers) -- under
realistic image-space sensor disturbances and every mandatory beacon motion
trajectory:

    VirtualEnvironment -> VirtualCamera -> Image Disturbance Layer ->
    BaselineBeaconDetector -> KalmanTracker -> ServoController/PID ->
    VirtualCamera -> Telemetry/Evaluation

CRITICAL ARCHITECTURE CONTRACT (unchanged from Step 7B / Step 8):
  - VirtualEnvironment, BeaconTarget, motion models, EnvironmentRenderer,
    VirtualCamera, BaselineBeaconDetector, KalmanTracker, PIDController,
    and ServoController are used strictly through their existing,
    already-tested public APIs. NONE of them are modified or subclassed
    here.
  - The image disturbance layer sits strictly BETWEEN the camera sensor
    crop and the detector. It operates on nothing but the rendered 640x480
    pixel array (via the existing, ground-truth-free functions in
    `src.disturbances.image_disturbances`), exactly like Step 5B.
  - The detector, tracker, and servo controller are never given ground
    truth, a disturbance label, or a scenario identifier -- they only ever
    see the (possibly disturbed) sensor frame, exactly as in
    `main.run_autonomous_simulation` / `src.evaluation.telemetry`.
  - Ground truth (the beacon's true sensor-space position, read via the
    existing `VirtualCamera.target_sensor_coordinates()`) is read ONLY in
    this evaluation layer, strictly to score already-produced tracker
    output after the fact.
  - This module does not import or modify
    `src.evaluation.robustness_evaluator` (Step 5B, detector-only) or
    `src.evaluation.telemetry` (Step 8, clean-only); it is purely additive
    and reuses their sibling module `performance_metrics.py` for the
    per-frame scoring math instead of redefining it.

This module is headless-only (no cv2 display/window calls), mirroring
`headless=True` in `run_autonomous_simulation`, so it runs in CI/test
environments and from a plain terminal.
"""

import csv
import json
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

from src.disturbances.image_disturbances import (
    add_gaussian_noise,
    add_salt_and_pepper_noise,
    add_poisson_noise,
    adjust_brightness,
    adjust_contrast,
)

from src.evaluation.performance_metrics import (
    FrameRecord,
    PerformanceMetrics,
    compute_metrics,
    write_json_report,
)
from src.evaluation.telemetry import TelemetryRecorder


# ---------------------------------------------------------------------------
# Pinned, reproducible disturbance parameters (per project specification)
# ---------------------------------------------------------------------------
BASE_SEED = 42

GAUSSIAN_NOISE_SIGMA = 20.0
SALT_AND_PEPPER_AMOUNT = 0.03
POISSON_SCALE = 0.35
LOW_LIGHT_BRIGHTNESS_DELTA = -15.0
LOW_LIGHT_CONTRAST_FACTOR = 0.85


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------


@dataclass
class ScenarioDefinition:
    """
    Definition of a single Step 9A robustness scenario: one full closed-loop
    run under a fixed beacon trajectory and (optionally) a fixed image-space
    disturbance applied every frame between the camera and the detector.
    """

    scenario_id: str
    name: str
    category: str  # "disturbance" or "trajectory"
    motion_mode: str
    disturbance: Optional[Dict[str, Any]] = None
    covers: List[str] = field(default_factory=list)


def build_scenario_definitions() -> List[ScenarioDefinition]:
    """
    Build the fixed, reproducible list of Step 9A robustness scenarios.

    Covers, per the Step 9A specification:
      - clean baseline
      - Gaussian noise / salt-and-pepper noise / Poisson noise
      - low-light / contrast degradation
      - circular / straight / figure-8 / random trajectories
    """
    return [
        ScenarioDefinition(
            scenario_id="D0_clean_baseline",
            name="Clean baseline (no disturbance)",
            category="disturbance",
            motion_mode="circular",
            disturbance=None,
            covers=["clean_baseline"],
        ),
        ScenarioDefinition(
            scenario_id="D1_gaussian_noise",
            name=f"Gaussian sensor noise (sigma={GAUSSIAN_NOISE_SIGMA})",
            category="disturbance",
            motion_mode="circular",
            disturbance={"type": "gaussian_noise", "sigma": GAUSSIAN_NOISE_SIGMA},
            covers=["gaussian_noise"],
        ),
        ScenarioDefinition(
            scenario_id="D2_salt_and_pepper_noise",
            name=f"Salt-and-pepper noise (amount={SALT_AND_PEPPER_AMOUNT})",
            category="disturbance",
            motion_mode="circular",
            disturbance={"type": "salt_and_pepper", "amount": SALT_AND_PEPPER_AMOUNT},
            covers=["salt_and_pepper_noise"],
        ),
        ScenarioDefinition(
            scenario_id="D3_poisson_noise",
            name=f"Poisson (photon shot) noise (scale={POISSON_SCALE})",
            category="disturbance",
            motion_mode="circular",
            disturbance={"type": "poisson", "scale": POISSON_SCALE},
            covers=["poisson_noise"],
        ),
        ScenarioDefinition(
            scenario_id="D4_low_light_contrast",
            name="Low-light / reduced-contrast degradation",
            category="disturbance",
            motion_mode="circular",
            disturbance={
                "type": "low_light",
                "brightness_delta": LOW_LIGHT_BRIGHTNESS_DELTA,
                "contrast_factor": LOW_LIGHT_CONTRAST_FACTOR,
            },
            covers=["low_light_contrast_degradation"],
        ),
        ScenarioDefinition(
            scenario_id="T0_circular_trajectory",
            name="Circular trajectory (clean)",
            category="trajectory",
            motion_mode="circular",
            disturbance=None,
            covers=["circular_trajectory"],
        ),
        ScenarioDefinition(
            scenario_id="T1_straight_trajectory",
            name="Straight-line trajectory (clean)",
            category="trajectory",
            motion_mode="straight",
            disturbance=None,
            covers=["straight_trajectory"],
        ),
        ScenarioDefinition(
            scenario_id="T2_figure8_trajectory",
            name="Figure-8 trajectory (clean)",
            category="trajectory",
            motion_mode="figure8",
            disturbance=None,
            covers=["figure8_trajectory"],
        ),
        ScenarioDefinition(
            scenario_id="T3_random_trajectory",
            name="Random-walk trajectory (clean)",
            category="trajectory",
            motion_mode="random",
            disturbance=None,
            covers=["random_trajectory"],
        ),
    ]


# ---------------------------------------------------------------------------
# Image disturbance layer (sits strictly between camera and detector)
# ---------------------------------------------------------------------------


def apply_disturbance(
    image,
    disturbance: Optional[Dict[str, Any]],
    frame_idx: int,
    base_seed: int = BASE_SEED,
):
    """
    Apply the named disturbance (if any) to a rendered sensor frame using
    pinned parameters, deterministic per-frame across runs.

    This is the ONLY new image-space transformation logic Step 9A adds
    beyond Step 5B's existing `add_gaussian_noise` / `adjust_brightness` /
    `adjust_contrast` (reused as-is) and the two new pure disturbance
    primitives added to `src.disturbances.image_disturbances`
    (`add_salt_and_pepper_noise`, `add_poisson_noise`). It never touches
    ground truth, camera state, or simulation state -- only the image
    array and the disturbance spec/frame index are consulted.

    Args:
        image: Rendered 640x480 sensor frame (numpy array), untouched
            (a new array is returned; input is never mutated).
        disturbance: Disturbance spec dict (as produced by
            `build_scenario_definitions()`), or None for a clean pass-through.
        frame_idx: Current frame index, mixed into the per-frame seed so
            noise varies frame-to-frame while remaining reproducible run-to-run.
        base_seed: Base RNG seed for reproducibility (default: BASE_SEED).

    Returns:
        np.ndarray: The (possibly disturbed) sensor frame.
    """
    if disturbance is None:
        return image

    frame_seed = int(base_seed) * 100_000 + int(frame_idx)
    kind = disturbance["type"]

    if kind == "gaussian_noise":
        return add_gaussian_noise(image, sigma=disturbance["sigma"], seed=frame_seed)
    if kind == "salt_and_pepper":
        return add_salt_and_pepper_noise(image, amount=disturbance["amount"], seed=frame_seed)
    if kind == "poisson":
        return add_poisson_noise(image, scale=disturbance["scale"], seed=frame_seed)
    if kind == "low_light":
        dim = adjust_brightness(image, delta=disturbance["brightness_delta"])
        return adjust_contrast(dim, factor=disturbance["contrast_factor"])

    raise ValueError(f"Unknown disturbance type: {kind}")


# ---------------------------------------------------------------------------
# Closed-loop pipeline construction (mirrors telemetry._build_pipeline /
# main.run_autonomous_simulation exactly -- no new detection, tracking, or
# control logic is introduced)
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
# Scenario execution
# ---------------------------------------------------------------------------


def run_scenario(
    scenario: ScenarioDefinition,
    max_frames: int = 200,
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
    Run ONE Step 9A scenario end-to-end through the complete, unmodified
    closed-loop pipeline (with the disturbance layer inserted between the
    camera sensor crop and the detector), and return its full result dict.

    Never raises: any exception encountered while building or running the
    pipeline is caught and reported via `operational=False` /
    `error_message`, so one failing scenario cannot abort the whole suite.
    """
    recorder = TelemetryRecorder()
    final_pan: Optional[float] = None
    final_tilt: Optional[float] = None
    operational = True
    error_message: Optional[str] = None
    frames_completed = 0

    try:
        env, target, motion_model, camera, renderer, detector, tracker, servo = _build_pipeline(
            world_size=world_size,
            camera_resolution=camera_resolution,
            horizontal_fov=horizontal_fov,
            vertical_fov=vertical_fov,
            beacon_size=beacon_size,
            initial_beacon_pos=initial_beacon_pos,
            initial_camera_pos=initial_camera_pos,
            mode=scenario.motion_mode,
        )

        for frame_idx in range(max_frames):
            # Kinematic step: advance the (ground-truth) beacon position.
            curr_pos = target.get_position()
            new_x, new_y = motion_model.update(current_pos=curr_pos, dt=dt)
            target.update_position(new_x, new_y)

            # Render full world canvas, then extract the sensor crop.
            world_canvas = renderer.render_frame(
                target=target,
                camera=camera,
                motion_mode=scenario.motion_mode,
                frame_idx=frame_idx,
                fps=0.0,
            )
            raw_camera_view = camera.get_camera_view(world_canvas)

            # ---------------- IMAGE DISTURBANCE LAYER ----------------
            # Ground-truth-free, pixels-only transformation. The detector
            # below never learns this frame was disturbed.
            disturbed_view = apply_disturbance(
                raw_camera_view, scenario.disturbance, frame_idx, base_seed=base_seed
            )

            # ---------------- CLOSED-LOOP TRACKING PIPELINE (measured) ----------------
            t_start = time.perf_counter()
            detection = detector.detect(disturbed_view)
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
            frames_completed = frame_idx + 1

        final_pan = camera.pan
        final_tilt = camera.tilt

    except Exception as exc:  # noqa: BLE001 - intentionally broad: one bad scenario must not kill the suite
        operational = False
        error_message = f"{type(exc).__name__}: {exc}"

    metrics: PerformanceMetrics = compute_metrics(recorder.records)

    detected_frames = sum(1 for r in recorder.records if r.detected)
    total_frames = len(recorder.records)
    detection_rate = (detected_frames / total_frames) if total_frames > 0 else None

    result: Dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "name": scenario.name,
        "category": scenario.category,
        "motion_mode": scenario.motion_mode,
        "disturbance": scenario.disturbance,
        "covers": scenario.covers,
        "requested_max_frames": max_frames,
        "frames_completed": frames_completed,
        "total_frames": metrics.total_frames,
        "detected_frames": detected_frames,
        "detection_rate": round(detection_rate, 4) if detection_rate is not None else None,
        "lock_retention_rate_percent": metrics.lock_retention_rate_percent,
        "num_target_loss_events": metrics.num_target_loss_events,
        "target_loss_rate_percent": metrics.target_loss_rate_percent,
        "acquisition_time_s": metrics.acquisition_time_s,
        "ever_acquired": metrics.ever_acquired,
        "reacquisition_time_s": metrics.reacquisition_time_s,
        "unresolved_loss_at_end": metrics.unresolved_loss_at_end,
        "average_tracking_error_px": metrics.average_tracking_error_px,
        "rmse_tracking_error_px": metrics.rmse_tracking_error_px,
        "max_tracking_error_px": metrics.max_tracking_error_px,
        "average_fps": metrics.average_fps,
        "average_frame_time_ms": metrics.average_frame_time_ms,
        "final_pan_deg": round(final_pan, 4) if final_pan is not None else None,
        "final_tilt_deg": round(final_tilt, 4) if final_tilt is not None else None,
        "operational": operational,
        "error_message": error_message,
        "edge_case_notes": metrics.edge_case_notes,
    }
    return result


# ---------------------------------------------------------------------------
# Suite orchestration + report/CSV generation
# ---------------------------------------------------------------------------


def _summarize(scenario_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate cross-scenario summary counts (no fabricated thresholds)."""
    total = len(scenario_results)
    operational_count = sum(1 for r in scenario_results if r["operational"])
    ever_acquired_count = sum(1 for r in scenario_results if r["ever_acquired"])
    return {
        "total_scenarios": total,
        "operational_scenarios": operational_count,
        "non_operational_scenarios": total - operational_count,
        "scenarios_that_ever_acquired_lock": ever_acquired_count,
        "scenarios_that_never_acquired_lock": total - ever_acquired_count,
    }


def run_robustness_evaluation_suite(
    scenarios: Optional[List[ScenarioDefinition]] = None,
    max_frames: int = 200,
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
    Run every Step 9A scenario end-to-end and assemble the full report dict
    (same content written to the JSON file by `run_step9_evaluation`).
    """
    if scenarios is None:
        scenarios = build_scenario_definitions()

    results = [
        run_scenario(
            s,
            max_frames=max_frames,
            world_size=world_size,
            camera_resolution=camera_resolution,
            horizontal_fov=horizontal_fov,
            vertical_fov=vertical_fov,
            beacon_size=beacon_size,
            initial_beacon_pos=initial_beacon_pos,
            initial_camera_pos=initial_camera_pos,
            dt=dt,
        )
        for s in scenarios
    ]

    return {
        "step": "9A",
        "title": "AI-VISTA Closed-Loop Robustness / Disturbance Evaluation Report",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "requested_max_frames_per_scenario": max_frames,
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
        "pinned_disturbance_parameters": {
            "base_seed": BASE_SEED,
            "gaussian_noise_sigma": GAUSSIAN_NOISE_SIGMA,
            "salt_and_pepper_amount": SALT_AND_PEPPER_AMOUNT,
            "poisson_scale": POISSON_SCALE,
            "low_light_brightness_delta": LOW_LIGHT_BRIGHTNESS_DELTA,
            "low_light_contrast_factor": LOW_LIGHT_CONTRAST_FACTOR,
        },
        "scenarios": results,
        "summary": _summarize(results),
    }


_CSV_FIELDNAMES: Tuple[str, ...] = (
    "scenario_id",
    "name",
    "category",
    "motion_mode",
    "disturbance_type",
    "total_frames",
    "detected_frames",
    "detection_rate",
    "lock_retention_rate_percent",
    "num_target_loss_events",
    "target_loss_rate_percent",
    "acquisition_time_s",
    "ever_acquired",
    "reacquisition_time_s",
    "average_tracking_error_px",
    "rmse_tracking_error_px",
    "max_tracking_error_px",
    "average_fps",
    "final_pan_deg",
    "final_tilt_deg",
    "operational",
    "error_message",
)


def write_csv_results(scenario_results: List[Dict[str, Any]], path: str) -> str:
    """Write one CSV row per scenario result to `path`, creating parent dirs as needed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(_CSV_FIELDNAMES))
        writer.writeheader()
        for r in scenario_results:
            row = {k: r.get(k) for k in _CSV_FIELDNAMES if k != "disturbance_type"}
            row["disturbance_type"] = r["disturbance"]["type"] if r.get("disturbance") else "none"
            writer.writerow(row)
    return path


def run_step9_evaluation(
    scenarios: Optional[List[ScenarioDefinition]] = None,
    max_frames: int = 200,
    output_dir: str = "data/output",
    json_filename: str = "step9_robustness_report.json",
    csv_filename: str = "step9_robustness_results.csv",
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    End-to-end Step 9A entry point: run the full robustness/disturbance
    evaluation suite and persist the JSON report + CSV results table under
    `output_dir`.

    Returns:
        The full report dict (identical to what is written to the JSON
        file), plus an `_artifacts` key with the written file path(s).
    """
    report = run_robustness_evaluation_suite(scenarios=scenarios, max_frames=max_frames, **kwargs)

    json_path = os.path.join(output_dir, json_filename)
    write_json_report(report, json_path)

    csv_path = os.path.join(output_dir, csv_filename)
    write_csv_results(report["scenarios"], csv_path)

    report["_artifacts"] = {"json_path": json_path, "csv_path": csv_path}
    return report


if __name__ == "__main__":
    result = run_step9_evaluation()
    print(json.dumps(result["summary"], indent=2))
