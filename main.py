"""
AI-VISTA: Main Simulation Entrypoint
Problem Statement: SIH26169 (Smart India Hackathon 2026)
Step 3: Virtual Camera & Field-of-View (FOV) System.

Features:
  - 2000 x 2000 virtual world with moving optical beacon target.
  - Movable Virtual Camera with 640 x 480 output resolution.
  - Angular FOV: 4.0° horizontal x 3.0° vertical.
  - Pan (azimuth) and Tilt (elevation) gimbal control.
  - Manual camera control via keyboard:
      W = move up, S = move down, A = move left, D = move right
      Q = pan left, E = pan right, Z = tilt down, X = tilt up
      1/2/3/4 = switch beacon trajectory (Straight, Circular, Figure-8, Random)
      ESC = exit

Step 7B: Autonomous Closed-Loop Tracking (--autotrack).
  Wires VirtualEnvironment -> VirtualCamera -> BaselineBeaconDetector ->
  KalmanTracker -> ServoController -> VirtualCamera pan/tilt every frame,
  with no keyboard input driving the gimbal. See run_autonomous_simulation().
"""

import sys
import time
import math
import argparse
from pathlib import Path

import cv2

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.simulation.environment import VirtualEnvironment
from src.simulation.target import BeaconTarget
from src.simulation.motion import create_motion_model
from src.simulation.renderer import EnvironmentRenderer
from src.camera.virtual_camera import VirtualCamera
from src.detection.baseline_detector import BaselineBeaconDetector
from src.detection.detector_factory import (
    create_detector,
    DEFAULT_DETECTOR_KIND,
    VALID_DETECTOR_KINDS,
)
from src.tracking.kalman_tracker import KalmanTracker
from src.control.pid_controller import PIDController
from src.control.servo_controller import ServoController
from src.evaluation.telemetry import run_step8_evaluation
from src.evaluation.robust_tracking_evaluation import run_step9_evaluation


def run_simulation(
    initial_mode: str = "circular",
    world_size: tuple = (2000, 2000),
    camera_resolution: tuple = (640, 480),
    horizontal_fov: float = 4.0,
    vertical_fov: float = 3.0,
    beacon_size: int = 10,
    initial_beacon_pos: tuple = (1000.0, 1000.0),
    initial_camera_pos: tuple = (1000.0, 1000.0),
    max_frames: int = 0,
    headless: bool = False,
):
    """
    Run Step 3 simulation showing both the full virtual world and camera view.
    """
    # Calculate spatial density dynamically from configured resolution and FOV
    ppd_h = camera_resolution[0] / max(1e-5, horizontal_fov)
    ppd_v = camera_resolution[1] / max(1e-5, vertical_fov)
    ppd_str = f"{ppd_h:.1f} px/deg" if abs(ppd_h - ppd_v) < 1e-3 else f"{ppd_h:.1f} H / {ppd_v:.1f} V px/deg"

    print("=" * 75)
    print("AI-VISTA: Virtual Camera & FOV System (STEP 3)")
    print(f"World Space       : {world_size[0]} x {world_size[1]} pixels")
    print(f"Camera Sensor     : {camera_resolution[0]} x {camera_resolution[1]} pixels")
    print(f"Camera FOV        : {horizontal_fov:.1f} deg H x {vertical_fov:.1f} deg V ({ppd_str})")
    print(f"Gimbal Limits     : Pan +/-45.0 deg | Tilt +/-45.0 deg (Max speed: 5.0 deg/s)")
    print(f"Beacon Target     : {beacon_size} x {beacon_size} pixels (Square)")
    print(f"Initial Mode      : {initial_mode.upper()}")
    print("-" * 75)
    print("Camera Semantics & Keyboard Controls:")
    print("  [WASD] Platform Position:  W=Up, S=Down, A=Left, D=Right (Moves terminal in world)")
    print("  [Q/E]  Gimbal Azimuth:     Q=Pan Left, E=Pan Right (+/-45 deg limit, max 5 deg/s)")
    print("  [Z/X]  Gimbal Elevation:   Z=Tilt Down, X=Tilt Up  (+/-45 deg limit, max 5 deg/s)")
    print("  [1-4]  Target Trajectory:  1=Straight, 2=Circular, 3=Figure-8, 4=Random")
    print("  [ESC]  Exit Simulation")
    print("=" * 75)

    # 1. Virtual Environment
    env = VirtualEnvironment(width=world_size[0], height=world_size[1])

    # 2. Beacon Target
    target = BeaconTarget(initial_position=initial_beacon_pos, size=beacon_size, shape="square")

    # 3. Motion Model
    current_mode = initial_mode
    motion_model = create_motion_model(
        mode=current_mode,
        world_size=world_size,
        center=initial_beacon_pos,
    )

    # 4. Virtual Camera
    camera = VirtualCamera(
        world_size=world_size,
        initial_position=initial_camera_pos,
        output_resolution=camera_resolution,
        horizontal_fov=horizontal_fov,
        vertical_fov=vertical_fov,
        move_speed=20.0,
        pan_tilt_speed=0.25,
    )

    # 5. Renderer
    renderer = EnvironmentRenderer(environment=env, display_size=(800, 800))

    frame_idx = 0
    dt = 1.0 / 30.0
    prev_time = time.time()
    measured_fps = 30.0

    try:
        while True:
            # Kinematic step: update beacon position
            curr_pos = target.get_position()
            new_x, new_y = motion_model.update(current_pos=curr_pos, dt=dt)
            target.update_position(new_x, new_y)

            # Render full 2000x2000 world canvas (showing beacon + camera FOV footprint)
            world_canvas = renderer.render_frame(
                target=target,
                camera=camera,
                motion_mode=current_mode,
                frame_idx=frame_idx,
                fps=measured_fps,
            )

            # Extract 640x480 camera view from world canvas
            raw_camera_view = camera.get_camera_view(world_canvas)

            # Render annotated camera sensor view (with crosshair and lock telemetry)
            annotated_camera_view = renderer.render_camera_view(
                raw_sensor_view=raw_camera_view,
                camera=camera,
                target=target,
            )

            # Display windows & handle input
            if not headless:
                key = renderer.show(
                    world_canvas=world_canvas,
                    camera_view=annotated_camera_view,
                    wait_ms=10,
                )

                # Exit on ESC
                if key == 27:
                    print("\nSimulation exited by user (ESC).")
                    break

                # Camera translation: W / S / A / D
                elif key in (ord("w"), ord("W")):
                    camera.move(0, -camera.move_speed)
                elif key in (ord("s"), ord("S")):
                    camera.move(0, +camera.move_speed)
                elif key in (ord("a"), ord("A")):
                    camera.move(-camera.move_speed, 0)
                elif key in (ord("d"), ord("D")):
                    camera.move(+camera.move_speed, 0)

                # Camera Pan (Azimuth): Q / E (Rate limited by max_pan_tilt_rate * dt)
                elif key in (ord("q"), ord("Q")):
                    camera.change_pan(-camera.pan_tilt_speed, dt=dt)
                elif key in (ord("e"), ord("E")):
                    camera.change_pan(+camera.pan_tilt_speed, dt=dt)

                # Camera Tilt (Elevation): Z / X (Rate limited by max_pan_tilt_rate * dt)
                elif key in (ord("z"), ord("Z")):
                    camera.change_tilt(-camera.pan_tilt_speed, dt=dt)
                elif key in (ord("x"), ord("X")):
                    camera.change_tilt(+camera.pan_tilt_speed, dt=dt)

                # Trajectory profile switching: 1 / 2 / 3 / 4
                elif key == ord("1"):
                    current_mode = "straight"
                    motion_model = create_motion_model(mode=current_mode, world_size=world_size)
                    print("\n[Trajectory Switched] -> STRAIGHT LINE")
                elif key == ord("2"):
                    current_mode = "circular"
                    motion_model = create_motion_model(mode=current_mode, center=initial_beacon_pos)
                    print("\n[Trajectory Switched] -> CIRCULAR")
                elif key == ord("3"):
                    current_mode = "figure8"
                    motion_model = create_motion_model(mode=current_mode, center=initial_beacon_pos)
                    print("\n[Trajectory Switched] -> FIGURE-8")
                elif key == ord("4"):
                    current_mode = "random"
                    motion_model = create_motion_model(mode=current_mode, world_size=world_size)
                    print("\n[Trajectory Switched] -> RANDOM WALK")
            else:
                # Simulated movement during headless testing
                time.sleep(0.005)

            frame_idx += 1

            # Performance telemetry
            if frame_idx % 15 == 0:
                now = time.time()
                elapsed = now - prev_time
                if elapsed > 0:
                    measured_fps = 15.0 / elapsed
                prev_time = now

                target_visible = camera.is_target_in_fov((target.x, target.y))
                vis_str = "LOCKED [IN FOV]" if target_visible else "SEARCHING [OUT]"
                bs_x, bs_y = camera.get_boresight()
                print(
                    f"\rFrame: {frame_idx:05d} | FPS: {measured_fps:4.1f} | "
                    f"Cam Boresight: ({bs_x:6.1f}, {bs_y:6.1f}) | "
                    f"Pan: {camera.pan:+5.2f} deg | Tilt: {camera.tilt:+5.2f} deg | Status: {vis_str}",
                    end="",
                    flush=True,
                )

            if max_frames > 0 and frame_idx >= max_frames:
                print(f"\nCompleted {max_frames} frames test.")
                break

    finally:
        if not headless:
            renderer.close()

    print("\nSimulation session finished successfully.")


def run_autonomous_simulation(
    initial_mode: str = "circular",
    world_size: tuple = (2000, 2000),
    camera_resolution: tuple = (640, 480),
    horizontal_fov: float = 4.0,
    vertical_fov: float = 3.0,
    beacon_size: int = 10,
    initial_beacon_pos: tuple = (1000.0, 1000.0),
    initial_camera_pos: tuple = (1000.0, 1000.0),
    max_frames: int = 0,
    headless: bool = False,
    detector_kind: str = DEFAULT_DETECTOR_KIND,
    yolo_weights: str = None,
    yolo_conf: float = 0.25,
):
    """
    Step 7B: End-to-end autonomous closed-loop beacon tracking.

    Step 9B (additive, optional): `detector_kind` selects the detector
    stage of the pipeline -- "baseline" (default, unchanged behavior) or
    "yolo" (optional YOLO adapter; gracefully falls back to "baseline"
    with a printed message if YOLO weights/dependency are unavailable).
    Everything downstream of the detector (KalmanTracker, ServoController,
    VirtualCamera) is completely unmodified and unaware of which detector
    produced the DetectionResult.

    Every frame wires together, in order:

        VirtualEnvironment -> VirtualCamera (sensor crop)
            -> BaselineBeaconDetector (pixels only, no ground truth)
            -> KalmanTracker (predict + update from detections)
            -> ServoController (sensor error -> pan/tilt correction)
            -> VirtualCamera.change_pan()/change_tilt() (gimbal actuation)

    No keyboard input drives the camera in this mode: the gimbal is
    steered entirely by the detection/tracking/servo pipeline. This
    function does not modify any of the detection, camera, simulation,
    tracking, disturbance, or evaluation modules -- it only calls their
    existing, already-tested public APIs.
    """
    ppd_h = camera_resolution[0] / max(1e-5, horizontal_fov)
    ppd_v = camera_resolution[1] / max(1e-5, vertical_fov)
    ppd_str = f"{ppd_h:.1f} px/deg" if abs(ppd_h - ppd_v) < 1e-3 else f"{ppd_h:.1f} H / {ppd_v:.1f} V px/deg"

    print("=" * 75)
    print("AI-VISTA: AUTONOMOUS CLOSED-LOOP BEACON TRACKING (STEP 7B)")
    print(f"World Space       : {world_size[0]} x {world_size[1]} pixels")
    print(f"Camera Sensor     : {camera_resolution[0]} x {camera_resolution[1]} pixels")
    print(f"Camera FOV        : {horizontal_fov:.1f} deg H x {vertical_fov:.1f} deg V ({ppd_str})")
    print(f"Gimbal Limits     : Pan +/-45.0 deg | Tilt +/-45.0 deg (Max speed: 5.0 deg/s)")
    print(f"Beacon Target     : {beacon_size} x {beacon_size} pixels (Square)")
    print(f"Initial Mode      : {initial_mode.upper()}")
    print(f"Requested Detector: {detector_kind.upper()}")
    print("-" * 75)
    print("Closed-Loop Pipeline (runs every frame, no keyboard input):")
    print("  VirtualEnvironment -> VirtualCamera -> BaselineBeaconDetector ->")
    print("  KalmanTracker -> ServoController -> VirtualCamera.change_pan()/change_tilt()")
    print("  [ESC]  Exit Simulation (display window only)")
    print("=" * 75)

    # 1. Virtual Environment
    env = VirtualEnvironment(width=world_size[0], height=world_size[1])

    # 2. Beacon Target
    target = BeaconTarget(initial_position=initial_beacon_pos, size=beacon_size, shape="square")

    # 3. Motion Model
    current_mode = initial_mode
    motion_model = create_motion_model(
        mode=current_mode,
        world_size=world_size,
        center=initial_beacon_pos,
    )

    # 4. Virtual Camera
    camera = VirtualCamera(
        world_size=world_size,
        initial_position=initial_camera_pos,
        output_resolution=camera_resolution,
        horizontal_fov=horizontal_fov,
        vertical_fov=vertical_fov,
        move_speed=20.0,
        pan_tilt_speed=0.25,
    )

    # 5. Renderer
    renderer = EnvironmentRenderer(environment=env, display_size=(800, 800))

    # 6. Detection -> Tracking -> Control pipeline
    detector_selection = create_detector(
        kind=detector_kind, yolo_weights=yolo_weights, yolo_conf=yolo_conf
    )
    detector = detector_selection.detector
    active_detector_label = detector_selection.label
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

    frame_idx = 0
    dt = 1.0 / 30.0
    prev_time = time.time()
    measured_fps = 30.0

    # Telemetry defaults for the first (pre-loop) print, in case
    # max_frames == 0 and the loop is interrupted before frame 15.
    detection_ok = False
    track_locked = False
    tracking_error_px = -1.0

    try:
        while True:
            # Kinematic step: update beacon position (ground truth, unknown to the pipeline)
            curr_pos = target.get_position()
            new_x, new_y = motion_model.update(current_pos=curr_pos, dt=dt)
            target.update_position(new_x, new_y)

            # Render full 2000x2000 world canvas
            world_canvas = renderer.render_frame(
                target=target,
                camera=camera,
                motion_mode=current_mode,
                frame_idx=frame_idx,
                fps=measured_fps,
            )

            # Extract 640x480 camera view -- this is the ONLY thing the
            # detector/tracker/servo pipeline is allowed to see.
            raw_camera_view = camera.get_camera_view(world_canvas)

            # ---------------- CLOSED-LOOP TRACKING PIPELINE ----------------
            detection = detector.detect(raw_camera_view)
            track_state = tracker.step(detection, dt)
            servo_cmd = servo.compute(
                locked=track_state.locked,
                position=track_state.position,
                dt=dt,
            )
            camera.change_pan(servo_cmd.pan_delta_deg, dt=dt)
            camera.change_tilt(servo_cmd.tilt_delta_deg, dt=dt)
            # -----------------------------------------------------------------

            detection_ok = bool(detection.detected)
            detection_confidence = float(detection.confidence)
            track_locked = bool(track_state.locked)
            tracking_error_px = (
                math.hypot(servo_cmd.error_x_px, servo_cmd.error_y_px)
                if servo_cmd.active
                else -1.0
            )
            # Display-only ground-truth check (judge-facing telemetry only --
            # never fed back into the detector/tracker/servo pipeline above).
            target_in_fov = camera.is_target_in_fov(target.get_position())

            # Render annotated camera sensor view (ground-truth overlay from renderer.py)
            annotated_camera_view = renderer.render_camera_view(
                raw_sensor_view=raw_camera_view,
                camera=camera,
                target=target,
            )

            if not headless:
                # Extra autonomous-mode telemetry overlay (drawn here in
                # main.py only -- renderer.py itself is left untouched).
                overlay_lines = [
                    f"AUTOTRACK | Detector: {active_detector_label} | "
                    f"Detect: {'YES' if detection_ok else 'NO '} "
                    f"(Conf: {detection_confidence:.2f}) | "
                    f"Track: {'LOCKED' if track_locked else 'SEARCH'}",
                    f"Pan: {camera.pan:+.2f} deg | Tilt: {camera.tilt:+.2f} deg | FPS: {measured_fps:4.1f}",
                    (
                        f"Tracking Error: {tracking_error_px:.1f} px"
                        if servo_cmd.active
                        else "Tracking Error: N/A"
                    ),
                    f"In-FOV: {'YES' if target_in_fov else 'NO'} | Trajectory: {current_mode.upper()}",
                ]
                base_y = annotated_camera_view.shape[0] - 78
                for i, line in enumerate(overlay_lines):
                    cv2.putText(
                        annotated_camera_view,
                        line,
                        (12, base_y + i * 16),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (0, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

                key = renderer.show(
                    world_canvas=world_canvas,
                    camera_view=annotated_camera_view,
                    wait_ms=10,
                )

                # Exit on ESC (the only "input" this mode responds to)
                if key == 27:
                    print("\nAutonomous simulation exited by user (ESC).")
                    break
            else:
                # Simulated pacing during headless testing
                time.sleep(0.005)

            frame_idx += 1

            # Performance telemetry
            if frame_idx % 15 == 0:
                now = time.time()
                elapsed = now - prev_time
                if elapsed > 0:
                    measured_fps = 15.0 / elapsed
                prev_time = now

                det_str = "YES" if detection_ok else "NO"
                lock_str = "LOCKED" if track_locked else "SEARCHING"
                err_str = f"{tracking_error_px:5.1f}px" if tracking_error_px >= 0 else "  N/A "
                fov_str = "YES" if target_in_fov else "NO "
                print(
                    f"\rFrame: {frame_idx:05d} | FPS: {measured_fps:4.1f} | "
                    f"Detector: {active_detector_label:8s} | "
                    f"Detect: {det_str:>3s} (Conf: {detection_confidence:4.2f}) | "
                    f"Track: {lock_str:9s} | "
                    f"Pan: {camera.pan:+5.2f} deg | Tilt: {camera.tilt:+5.2f} deg | "
                    f"Error: {err_str} | InFOV: {fov_str} | Traj: {current_mode.upper():8s}",
                    end="",
                    flush=True,
                )

            if max_frames > 0 and frame_idx >= max_frames:
                print(f"\nCompleted {max_frames} autonomous frames test.")
                break

    finally:
        if not headless:
            renderer.close()

    print("\nAutonomous tracking session finished successfully.")


def main():
    parser = argparse.ArgumentParser(description="AI-VISTA Virtual Camera & FOV - Step 3")
    parser.add_argument(
        "--mode",
        type=str,
        default="circular",
        choices=["straight", "circular", "figure8", "random"],
        help="Beacon motion profile (default: circular)",
    )
    parser.add_argument(
        "--hfov",
        type=float,
        default=4.0,
        help="Horizontal FOV in degrees (default: 4.0)",
    )
    parser.add_argument(
        "--vfov",
        type=float,
        default=3.0,
        help="Vertical FOV in degrees (default: 3.0)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional max frames to run (0 = continuous)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without displaying GUI windows",
    )
    parser.add_argument(
        "--autotrack",
        action="store_true",
        help=(
            "Run autonomous closed-loop tracking mode: BaselineBeaconDetector -> "
            "KalmanTracker -> ServoController drive the camera's pan/tilt gimbal "
            "automatically every frame, with no keyboard input."
        ),
    )
    parser.add_argument(
        "--detector",
        type=str,
        default=DEFAULT_DETECTOR_KIND,
        choices=list(VALID_DETECTOR_KINDS),
        help=(
            "Detector stage used by --autotrack / --evaluate / "
            "--evaluate-robustness: 'baseline' (default, classical CV, "
            "always available) or 'yolo' (optional; falls back to "
            "'baseline' automatically with a printed message if YOLO "
            "weights/dependency are unavailable)."
        ),
    )
    parser.add_argument(
        "--yolo-weights",
        type=str,
        default=None,
        help=(
            "Optional explicit path to YOLO weights (.onnx or .pt) for "
            "--detector yolo. Defaults to models/yolov8n.onnx, then "
            "models/yolov8n.pt, if omitted."
        ),
    )
    parser.add_argument(
        "--yolo-conf",
        type=float,
        default=0.25,
        help="Confidence threshold for --detector yolo (default: 0.25).",
    )
    parser.add_argument(
        "--compare-detectors",
        action="store_true",
        help=(
            "Run the Step 8 telemetry harness for BOTH the baseline "
            "detector and the YOLO detector (if available) over the same "
            "scenario, and write data/output/detector_comparison_report.json "
            "(+ .md). Reports YOLO as unavailable rather than fabricating "
            "numbers if no YOLO weights/dependency are present."
        ),
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help=(
            "Step 8: Run the headless performance telemetry & evaluation harness "
            "against the existing autonomous tracking pipeline (does not open any "
            "display windows) and write data/output/step8_performance_report.json "
            "(+ step8_performance_log.csv)."
        ),
    )
    parser.add_argument(
        "--evaluate-robustness",
        action="store_true",
        help=(
            "Step 9A: Run the closed-loop robustness/disturbance evaluation "
            "suite (every mandatory motion profile x every disturbance "
            "scenario) against the full, unmodified autonomous tracking "
            "pipeline and write data/output/step9_robustness_report.json "
            "(+ step9_robustness_results.csv)."
        ),
    )
    args = parser.parse_args()

    if args.evaluate_robustness:
        result = run_step9_evaluation()
        print("=" * 75)
        print("AI-VISTA: CLOSED-LOOP ROBUSTNESS / DISTURBANCE EVALUATION (STEP 9A)")
        print("=" * 75)
        summary = result.get("summary", result)
        for key, value in summary.items():
            print(f"  {key}: {value}")
        print("-" * 75)
        artifacts = result.get("_artifacts", {})
        if "json_path" in artifacts:
            print(f"Report written to: {artifacts['json_path']}")
        if "csv_path" in artifacts:
            print(f"Per-scenario results written to: {artifacts['csv_path']}")
        print("=" * 75)
    elif args.compare_detectors:
        from src.evaluation.comparison_report import run_comparison_report

        eval_max_frames = args.max_frames if args.max_frames > 0 else 300
        report = run_comparison_report(
            mode=args.mode,
            max_frames=eval_max_frames,
            horizontal_fov=args.hfov,
            vertical_fov=args.vfov,
            yolo_weights=args.yolo_weights,
            yolo_conf=args.yolo_conf,
        )
        print("=" * 75)
        print("AI-VISTA: BASELINE vs YOLO DETECTOR COMPARISON REPORT")
        print("=" * 75)
        print(report["_markdown"])
        print("-" * 75)
        print(f"Report written to: {report['_artifacts']['json_path']}")
        print(f"Report written to: {report['_artifacts']['md_path']}")
        print("=" * 75)
    elif args.evaluate:
        eval_max_frames = args.max_frames if args.max_frames > 0 else 300
        report = run_step8_evaluation(
            mode=args.mode,
            max_frames=eval_max_frames,
            horizontal_fov=args.hfov,
            vertical_fov=args.vfov,
            detector_kind=args.detector,
            yolo_weights=args.yolo_weights,
            yolo_conf=args.yolo_conf,
        )
        print("=" * 75)
        print("AI-VISTA: PERFORMANCE TELEMETRY & EVALUATION (STEP 8)")
        print("=" * 75)
        for key, value in report["metrics"].items():
            print(f"  {key}: {value}")
        print("-" * 75)
        print(f"Report written to: {report['_artifacts']['json_path']}")
        if "csv_path" in report["_artifacts"]:
            print(f"Per-frame log written to: {report['_artifacts']['csv_path']}")
        print("=" * 75)
    elif args.autotrack:
        run_autonomous_simulation(
            initial_mode=args.mode,
            horizontal_fov=args.hfov,
            vertical_fov=args.vfov,
            max_frames=args.max_frames,
            headless=args.headless,
            detector_kind=args.detector,
            yolo_weights=args.yolo_weights,
            yolo_conf=args.yolo_conf,
        )
    else:
        run_simulation(
            initial_mode=args.mode,
            horizontal_fov=args.hfov,
            vertical_fov=args.vfov,
            max_frames=args.max_frames,
            headless=args.headless,
        )


if __name__ == "__main__":
    main()
