"""
AI-VISTA: Geometric Validation Module
Problem Statement: SIH26169 (Smart India Hackathon 2026)
Step 4: Geometric Transformation & Sensor Position Validation.

Mathematically verifies that:
  WORLD BEACON POSITION -> CAMERA TRANSFORMATION -> PREDICTED SENSOR PIXEL POSITION
agrees precisely with the rendered 640 x 480 camera view.

Computes ground-truth spatial and pixel errors:
  error_x = target_x - camera_center_x
  error_y = target_y - camera_center_y
  pixel_error = sqrt(error_x^2 + error_y^2)

Validates 6 mandatory camera states:
  A. Camera centered on beacon
  B. Camera translated using WASD
  C. Camera panned using QE
  D. Camera tilted using ZX
  E. Beacon near edge of FOV
  F. Beacon outside FOV

NOTE: This module performs passive geometric verification only.
No AI detection, tracking, or automated camera control is introduced.
"""

import os
import sys
import math
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import cv2
import numpy as np

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.simulation.environment import VirtualEnvironment
from src.simulation.target import BeaconTarget
from src.simulation.renderer import EnvironmentRenderer
from src.camera.virtual_camera import VirtualCamera


class GeometricValidator:
    """
    Validates optical geometry, coordinate transformations, and boresight errors
    between world coordinates and 640 x 480 camera sensor space.
    """

    def __init__(
        self,
        output_resolution: Tuple[int, int] = (640, 480),
        discrepancy_tolerance_px: float = 1.0,
    ):
        """
        Args:
            output_resolution: (width, height) of camera sensor (default: 640x480).
            discrepancy_tolerance_px: Max allowed difference in pixels between
                                      analytical prediction and rendered centroid (default: 1.0 px).
        """
        self.out_w, self.out_h = output_resolution
        self.center_x = self.out_w / 2.0  # 320.0
        self.center_y = self.out_h / 2.0  # 240.0
        self.tolerance = discrepancy_tolerance_px

    def compute_analytical_error(
        self,
        camera: VirtualCamera,
        beacon_pos: Tuple[float, float],
    ) -> Dict[str, Any]:
        """
        Compute predicted sensor coordinates and boresight tracking errors
        using pure analytical geometry.

        Args:
            camera: VirtualCamera instance.
            beacon_pos: (x, y) beacon world coordinates.

        Returns:
            Dict containing predicted coordinates, error vector, and FOV status.
        """
        bx_w, by_w = beacon_pos
        u_pred, v_pred = camera.target_sensor_coordinates((bx_w, by_w))
        inside_fov = camera.is_target_in_fov((bx_w, by_w))

        # Error relative to sensor boresight center (320, 240)
        error_x = u_pred - self.center_x
        error_y = v_pred - self.center_y
        euclidean_error = math.hypot(error_x, error_y)

        bs_x, bs_y = camera.get_boresight()

        return {
            "beacon_world": (round(bx_w, 2), round(by_w, 2)),
            "camera_position": (round(camera.x, 2), round(camera.y, 2)),
            "camera_boresight": (round(bs_x, 2), round(bs_y, 2)),
            "pan_deg": round(camera.pan, 3),
            "tilt_deg": round(camera.tilt, 3),
            "camera_center": (self.center_x, self.center_y),
            "predicted_sensor": (round(u_pred, 3), round(v_pred, 3)),
            "error_x": round(error_x, 3),
            "error_y": round(error_y, 3),
            "euclidean_error": round(euclidean_error, 3),
            "inside_fov": bool(inside_fov),
        }

    def measure_rendered_beacon_centroid(
        self,
        raw_sensor_view: np.ndarray,
        threshold: int = 200,
    ) -> Optional[Tuple[float, float]]:
        """
        Directly measure the empirical pixel centroid of the rendered white beacon
        spot in the 640 x 480 sensor frame.

        Args:
            raw_sensor_view: 640 x 480 x 3 uint8 sensor image.
            threshold: Minimum channel intensity to classify as beacon spot.

        Returns:
            Optional[Tuple[float, float]]: (u, v) centroid if spot is present, else None.
        """
        # Beacon spot is drawn with white (255, 255, 255)
        mask = (
            (raw_sensor_view[:, :, 0] >= threshold)
            & (raw_sensor_view[:, :, 1] >= threshold)
            & (raw_sensor_view[:, :, 2] >= threshold)
        )

        ys, xs = np.where(mask)
        if len(xs) == 0 or len(ys) == 0:
            return None

        # Empirical center of gravity of the rendered beacon pixels
        u_meas = float(np.mean(xs))
        v_meas = float(np.mean(ys))
        return u_meas, v_meas

    def validate_state(
        self,
        state_id: str,
        description: str,
        camera: VirtualCamera,
        beacon_pos: Tuple[float, float],
        env: VirtualEnvironment,
        renderer: EnvironmentRenderer,
    ) -> Dict[str, Any]:
        """
        Execute validation on a specific camera-beacon state.
        Renders the scene, extracts camera view, and compares predicted vs rendered coordinates.
        """
        # 1. Analytical prediction
        analytical = self.compute_analytical_error(camera, beacon_pos)

        # 2. Render virtual world with beacon
        target = BeaconTarget(initial_position=beacon_pos, size=10, shape="square")
        world_canvas = renderer.render_frame(
            target=target,
            camera=camera,
            motion_mode="validation",
            frame_idx=1,
            fps=30.0,
        )

        # 3. Extract 640x480 raw camera sensor view
        raw_sensor_view = camera.get_camera_view(world_canvas)

        # 4. Measure rendered spot position
        measured = self.measure_rendered_beacon_centroid(raw_sensor_view)

        # 5. Evaluate discrepancy
        discrepancy_px: Optional[float] = None
        agreement_pass = True

        if analytical["inside_fov"]:
            if measured is not None:
                u_pred, v_pred = analytical["predicted_sensor"]
                u_meas, v_meas = measured
                discrepancy_px = round(math.hypot(u_pred - u_meas, v_pred - v_meas), 3)
                agreement_pass = discrepancy_px <= self.tolerance
            else:
                # Beacon predicted inside but not rendered (possible if on very subpixel border)
                u_pred, v_pred = analytical["predicted_sensor"]
                # If predicted within 5px of sensor edge, partial cropping can occur
                margin = 6.0
                if (0 <= u_pred < self.out_w) and (0 <= v_pred < self.out_h):
                    agreement_pass = False
        else:
            # Predicted outside FOV -> should not appear in rendered view
            if measured is not None:
                agreement_pass = False

        result = {
            "state_id": state_id,
            "description": description,
            **analytical,
            "measured_sensor": (round(measured[0], 3), round(measured[1], 3)) if measured else None,
            "discrepancy_px": discrepancy_px,
            "agreement_pass": agreement_pass,
            "raw_sensor_view": raw_sensor_view,
        }

        return result

    def render_validation_visualization(
        self,
        result: Dict[str, Any],
        camera: VirtualCamera,
    ) -> np.ndarray:
        """
        Generate a visual validation artifact showing:
          - 640 x 480 sensor view
          - Camera boresight center crosshair at (320, 240)
          - Ground-truth beacon location and tracking reticle
          - Error vector arrow connecting center to beacon
          - Telemetry HUD with X error, Y error, and total Euclidean error
        """
        raw_view = result["raw_sensor_view"].copy()
        h, w = raw_view.shape[:2]
        cx, cy = int(self.center_x), int(self.center_y)

        # 1. Optical boresight reticle (320, 240)
        reticle_color = (0, 255, 120)  # Green
        cv2.drawMarker(raw_view, (cx, cy), reticle_color, cv2.MARKER_CROSS, markerSize=25, thickness=2)
        cv2.circle(raw_view, (cx, cy), 6, reticle_color, thickness=1)
        cv2.circle(raw_view, (cx, cy), 60, (40, 80, 50), thickness=1, lineType=cv2.LINE_AA)
        cv2.circle(raw_view, (cx, cy), 120, (30, 60, 40), thickness=1, lineType=cv2.LINE_AA)

        # 2. Beacon spot ground-truth annotation & error vector
        if result["inside_fov"]:
            u_pred, v_pred = result["predicted_sensor"]
            u_int, v_int = int(round(u_pred)), int(round(v_pred))

            # Draw ground-truth target reticle
            cv2.rectangle(
                raw_view,
                (u_int - 10, v_int - 10),
                (u_int + 10, v_int + 10),
                (0, 200, 255),  # Yellow
                thickness=1,
            )
            cv2.putText(
                raw_view,
                "Ground Truth",
                (u_int + 14, v_int + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 200, 255),
                1,
                cv2.LINE_AA,
            )

            # Error vector arrow from boresight center to beacon
            cv2.arrowedLine(
                raw_view,
                (cx, cy),
                (u_int, v_int),
                (0, 80, 255),  # Bright Orange/Red
                thickness=2,
                tipLength=0.08,
            )

        # 3. Top telemetry header bar
        cv2.rectangle(raw_view, (0, 0), (w, 50), (15, 15, 22), thickness=-1)
        cv2.line(raw_view, (0, 50), (w, 50), (0, 160, 255), thickness=1)

        title = "AI-VISTA STEP 4: GEOMETRIC ERROR VALIDATION"
        subtitle = f"State {result['state_id']}: {result['description']}"
        cv2.putText(raw_view, title, (14, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(raw_view, subtitle, (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)

        # 4. Bottom error metrics HUD
        cv2.rectangle(raw_view, (0, h - 55), (w, h), (15, 15, 22), thickness=-1)
        cv2.line(raw_view, (0, h - 55), (w, h - 55), (60, 60, 80), thickness=1)

        err_x = result["error_x"]
        err_y = result["error_y"]
        euc_err = result["euclidean_error"]
        fov_str = "INSIDE FOV" if result["inside_fov"] else "OUTSIDE FOV"
        disc_str = f"{result['discrepancy_px']:.2f} px" if result["discrepancy_px"] is not None else "N/A"

        row1 = (
            f"Boresight Center: ({cx}, {cy}) | Target Sensor: ({result['predicted_sensor'][0]:.1f}, {result['predicted_sensor'][1]:.1f}) | Status: {fov_str}"
        )
        row2 = (
            f"Error X: {err_x:+6.2f} px | Error Y: {err_y:+6.2f} px | "
            f"Total Pixel Error: {euc_err:6.2f} px | Discrepancy: {disc_str}"
        )

        cv2.putText(raw_view, row1, (14, h - 33), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(raw_view, row2, (14, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 120), 1, cv2.LINE_AA)

        return raw_view


def run_geometric_validation(output_dir: str = "data/output") -> Dict[str, Any]:
    """
    Run the complete 6-state geometric validation suite.
    Outputs:
      - data/output/step4_geometric_validation.json
      - data/output/step4_geometric_validation.txt
      - data/output/step4_geometric_validation.png
    """
    os.makedirs(output_dir, exist_ok=True)
    validator = GeometricValidator(output_resolution=(640, 480), discrepancy_tolerance_px=1.0)
    env = VirtualEnvironment(width=2000, height=2000)
    renderer = EnvironmentRenderer(environment=env)

    beacon_world = (1000.0, 1000.0)

    # 6 Mandatory Test Configurations
    states_config = [
        {
            "id": "A",
            "desc": "Camera centered on beacon",
            "cam_pos": (1000.0, 1000.0),
            "pan": 0.0,
            "tilt": 0.0,
            "beacon": beacon_world,
        },
        {
            "id": "B",
            "desc": "Camera translated using WASD (+50 px X, -30 px Y)",
            "cam_pos": (1050.0, 970.0),
            "pan": 0.0,
            "tilt": 0.0,
            "beacon": beacon_world,
        },
        {
            "id": "C",
            "desc": "Camera panned using QE (+0.50 deg pan right)",
            "cam_pos": (1000.0, 1000.0),
            "pan": 0.50,
            "tilt": 0.0,
            "beacon": beacon_world,
        },
        {
            "id": "D",
            "desc": "Camera tilted using ZX (+0.30 deg tilt up)",
            "cam_pos": (1000.0, 1000.0),
            "pan": 0.0,
            "tilt": 0.30,
            "beacon": beacon_world,
        },
        {
            "id": "E",
            "desc": "Beacon near edge of FOV (Pan +1.85 deg, Tilt -1.35 deg)",
            "cam_pos": (1000.0, 1000.0),
            "pan": 1.85,
            "tilt": -1.35,
            "beacon": beacon_world,
        },
        {
            "id": "F",
            "desc": "Beacon outside FOV (Camera translated to 1500, 1500)",
            "cam_pos": (1500.0, 1500.0),
            "pan": 0.0,
            "tilt": 0.0,
            "beacon": beacon_world,
        },
    ]

    results = []
    max_discrepancy = 0.0
    all_passed = True

    print("=" * 95)
    print("AI-VISTA: STEP 4 GEOMETRIC VALIDATION REPORT")
    print(f"World Space: 2000x2000 | Sensor: 640x480 | Center: (320, 240) | Tolerance: 1.0 px")
    print("-" * 95)
    header_fmt = "{:<5} {:<24} {:<12} {:<10} {:<15} {:<12} {:<10} {:<8}"
    print(header_fmt.format("State", "Description", "Pan/Tilt", "Boresight", "Pred Sensor", "Pixel Error", "In FOV?", "Match?"))
    print("-" * 95)

    rep_viz_frame = None

    for cfg in states_config:
        cam = VirtualCamera(
            world_size=(2000, 2000),
            initial_position=cfg["cam_pos"],
            output_resolution=(640, 480),
            horizontal_fov=4.0,
            vertical_fov=3.0,
            pan=cfg["pan"],
            tilt=cfg["tilt"],
        )

        res = validator.validate_state(
            state_id=cfg["id"],
            description=cfg["desc"],
            camera=cam,
            beacon_pos=cfg["beacon"],
            env=env,
            renderer=renderer,
        )

        if res["discrepancy_px"] is not None:
            max_discrepancy = max(max_discrepancy, res["discrepancy_px"])

        if not res["agreement_pass"]:
            all_passed = False

        results.append(res)

        pan_tilt_str = f"{res['pan_deg']:+.2f}/{res['tilt_deg']:+.2f}"
        bs_str = f"({res['camera_boresight'][0]:.0f},{res['camera_boresight'][1]:.0f})"
        pred_str = f"({res['predicted_sensor'][0]:.1f},{res['predicted_sensor'][1]:.1f})"
        err_str = f"{res['euclidean_error']:.1f} px"
        fov_str = "YES" if res["inside_fov"] else "NO"
        match_str = "PASS" if res["agreement_pass"] else "FAIL"

        print(header_fmt.format(
            res["state_id"],
            res["description"][:23],
            pan_tilt_str,
            bs_str,
            pred_str,
            err_str,
            fov_str,
            match_str,
        ))

        # Save State B (representative displaced state with error vector) for visualization image
        if cfg["id"] == "B":
            rep_viz_frame = validator.render_validation_visualization(res, cam)

    print("-" * 95)
    print(f"Maximum Observed Analytical vs Rendered Discrepancy: {max_discrepancy:.3f} pixels")
    print(f"Validation Tolerance                               : {validator.tolerance:.1f} pixels")
    print(f"Overall Geometric Agreement                        : {'PASS' if all_passed else 'FAIL'}")
    print("=" * 95)

    # 1. Save Visual Validation Image
    img_path = os.path.join(output_dir, "step4_geometric_validation.png")
    if rep_viz_frame is not None:
        cv2.imwrite(img_path, rep_viz_frame)
        print(f"\n[Artifact Saved] Visual validation image -> {img_path}")

    # 2. Save JSON Report
    json_path = os.path.join(output_dir, "step4_geometric_validation.json")
    json_export = {
        "step": 4,
        "title": "AI-VISTA Geometric Validation Report",
        "tolerance_px": validator.tolerance,
        "max_discrepancy_px": round(max_discrepancy, 3),
        "overall_status": "PASS" if all_passed else "FAIL",
        "states": [
            {k: v for k, v in r.items() if k != "raw_sensor_view"}
            for r in results
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_export, f, indent=2)
    print(f"[Artifact Saved] Structured JSON telemetry   -> {json_path}")

    # 3. Save Text Report
    txt_path = os.path.join(output_dir, "step4_geometric_validation.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("AI-VISTA STEP 4: GEOMETRIC VALIDATION REPORT\n")
        f.write("=" * 80 + "\n")
        f.write(f"Camera Output Resolution : 640 x 480 pixels\n")
        f.write(f"Camera Optical Center    : (320.0, 240.0)\n")
        f.write(f"Maximum Discrepancy      : {max_discrepancy:.3f} px (Tolerance: {validator.tolerance} px)\n")
        f.write(f"Overall Status           : {'PASS' if all_passed else 'FAIL'}\n\n")

        for r in results:
            f.write(f"State {r['state_id']}: {r['description']}\n")
            f.write(f"  Camera Position      : {r['camera_position']}\n")
            f.write(f"  Gimbal Pan / Tilt    : {r['pan_deg']:+.2f} deg / {r['tilt_deg']:+.2f} deg\n")
            f.write(f"  Camera Boresight     : {r['camera_boresight']}\n")
            f.write(f"  Beacon World Pos     : {r['beacon_world']}\n")
            f.write(f"  Predicted Sensor     : ({r['predicted_sensor'][0]:.2f}, {r['predicted_sensor'][1]:.2f})\n")
            f.write(f"  Camera Center        : (320.0, 240.0)\n")
            f.write(f"  Error Vector (X, Y)  : ({r['error_x']:+.2f} px, {r['error_y']:+.2f} px)\n")
            f.write(f"  Euclidean Pixel Error: {r['euclidean_error']:.2f} px\n")
            f.write(f"  Inside FOV           : {'YES' if r['inside_fov'] else 'NO'}\n")
            meas_str = f"({r['measured_sensor'][0]:.2f}, {r['measured_sensor'][1]:.2f})" if r['measured_sensor'] else "None (Outside FOV)"
            f.write(f"  Rendered Sensor Pos  : {meas_str}\n")
            disc_str = f"{r['discrepancy_px']:.3f} px" if r['discrepancy_px'] is not None else "N/A"
            f.write(f"  Analytical vs Render : {disc_str}\n")
            f.write(f"  State Result         : {'PASS' if r['agreement_pass'] else 'FAIL'}\n")
            f.write("-" * 80 + "\n")
    print(f"[Artifact Saved] Detailed text summary        -> {txt_path}\n")

    return {
        "max_discrepancy": max_discrepancy,
        "all_passed": all_passed,
        "results": results,
    }


if __name__ == "__main__":
    run_geometric_validation()
