"""
Unit & Integration Tests for AI-VISTA Step 5A: Detection Architecture.
Verifies standardized DetectionResult and BaselineBeaconDetector behavior.

Tests:
  1. Beacon near center of FOV
  2. Beacon clearly visible (displaced)
  3. Beacon near edge of FOV
  4. Beacon outside the FOV
  5. Sensor image containing no beacon
  6. Ground-truth isolation (detector receives image only)

Generates:
  - data/output/step5_detection_baseline.json
  - data/output/step5_detection_baseline.png
"""

import sys
import math
import json
import os
from pathlib import Path
from typing import Dict, Any, List
import cv2
import numpy as np

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.simulation.environment import VirtualEnvironment
from src.simulation.target import BeaconTarget
from src.simulation.renderer import EnvironmentRenderer
from src.camera.virtual_camera import VirtualCamera
from src.detection.detection_result import DetectionResult
from src.detection.baseline_detector import BaselineBeaconDetector


def create_test_sensor_frame(
    cam_pos: tuple,
    cam_pan: float,
    cam_tilt: float,
    beacon_pos: tuple,
) -> np.ndarray:
    """Helper to render world and extract raw 640x480 sensor frame."""
    env = VirtualEnvironment(2000, 2000)
    target = BeaconTarget(initial_position=beacon_pos, size=10, shape="square")
    cam = VirtualCamera(
        world_size=(2000, 2000),
        initial_position=cam_pos,
        output_resolution=(640, 480),
        pan=cam_pan,
        tilt=cam_tilt,
    )
    renderer = EnvironmentRenderer(env)
    world_canvas = renderer.render_frame(target, cam, "test", 1, 30.0)
    raw_sensor_view = cam.get_camera_view(world_canvas)
    return raw_sensor_view


def test_beacon_near_center():
    detector = BaselineBeaconDetector()
    image = create_test_sensor_frame((1000, 1000), 0.0, 0.0, (1000, 1000))
    res = detector.detect(image)

    assert res.detected is True
    assert res.center_x is not None and res.center_y is not None
    assert math.isclose(res.center_x, 320.0, abs_tol=0.75)
    assert math.isclose(res.center_y, 240.0, abs_tol=0.75)
    assert res.confidence >= 0.70
    assert res.processing_time_ms >= 0.0
    assert res.bbox is not None


def test_beacon_clearly_visible_displaced():
    detector = BaselineBeaconDetector()
    # Camera moved right 50px, up 30px -> beacon appears at (270, 270) on sensor
    image = create_test_sensor_frame((1050, 970), 0.0, 0.0, (1000, 1000))
    res = detector.detect(image)

    assert res.detected is True
    assert math.isclose(res.center_x, 270.0, abs_tol=0.75)
    assert math.isclose(res.center_y, 270.0, abs_tol=0.75)
    assert res.confidence >= 0.70


def test_beacon_near_edge():
    detector = BaselineBeaconDetector()
    # Pan +1.85 deg, Tilt -1.35 deg -> beacon appears at (24, 24) near top-left edge
    image = create_test_sensor_frame((1000, 1000), 1.85, -1.35, (1000, 1000))
    res = detector.detect(image)

    assert res.detected is True
    assert math.isclose(res.center_x, 24.0, abs_tol=1.0)
    assert math.isclose(res.center_y, 24.0, abs_tol=1.0)


def test_beacon_outside_fov():
    detector = BaselineBeaconDetector()
    # Camera moved far away (1500, 1500) -> beacon outside FOV
    image = create_test_sensor_frame((1500, 1500), 0.0, 0.0, (1000, 1000))
    res = detector.detect(image)

    assert res.detected is False
    assert res.center_x is None
    assert res.center_y is None
    assert res.bbox is None
    assert res.confidence == 0.0


def test_image_containing_no_beacon():
    detector = BaselineBeaconDetector()
    # Synthetic blank dark sensor image
    empty_image = np.full((480, 640, 3), 15, dtype=np.uint8)
    res = detector.detect(empty_image)

    assert res.detected is False
    assert res.confidence == 0.0
    assert res.center is None


def test_ground_truth_isolation():
    detector = BaselineBeaconDetector()
    # Assert detector has no attributes or methods related to ground truth or world coords
    assert not hasattr(detector, "target_world_pos")
    assert not hasattr(detector, "camera_position")
    assert not hasattr(detector, "world_size")


def run_full_detection_suite(output_dir: str = "data/output"):
    os.makedirs(output_dir, exist_ok=True)
    detector = BaselineBeaconDetector()

    scenarios = [
        {
            "id": "1",
            "name": "Beacon clearly visible (Centered)",
            "cam_pos": (1000.0, 1000.0),
            "pan": 0.0,
            "tilt": 0.0,
            "beacon": (1000.0, 1000.0),
            "expected_center": (320.0, 240.0),
        },
        {
            "id": "2",
            "name": "Beacon clearly visible (Displaced)",
            "cam_pos": (1050.0, 970.0),
            "pan": 0.0,
            "tilt": 0.0,
            "beacon": (1000.0, 1000.0),
            "expected_center": (270.0, 270.0),
        },
        {
            "id": "3",
            "name": "Beacon near edge of FOV",
            "cam_pos": (1000.0, 1000.0),
            "pan": 1.85,
            "tilt": -1.35,
            "beacon": (1000.0, 1000.0),
            "expected_center": (24.0, 24.0),
        },
        {
            "id": "4",
            "name": "Beacon outside FOV",
            "cam_pos": (1500.0, 1500.0),
            "pan": 0.0,
            "tilt": 0.0,
            "beacon": (1000.0, 1000.0),
            "expected_center": None,
        },
        {
            "id": "5",
            "name": "Empty image (no beacon)",
            "cam_pos": None,
            "pan": None,
            "tilt": None,
            "beacon": None,
            "expected_center": None,
        },
    ]

    report_entries = []
    print("=" * 95)
    print("AI-VISTA: STEP 5A BASELINE BEACON DETECTION BENCHMARK")
    print("Detector: BaselineBeaconDetector (Classical CV / Pixel Moments)")
    print("-" * 95)
    fmt = "{:<4} {:<32} {:<10} {:<16} {:<12} {:<12} {:<10}"
    print(fmt.format("ID", "Scenario", "Detected?", "Center (u, v)", "Bounding Box", "Confidence", "Latency"))
    print("-" * 95)

    sample_viz_image = None

    for sc in scenarios:
        if sc["cam_pos"] is not None:
            image = create_test_sensor_frame(sc["cam_pos"], sc["pan"], sc["tilt"], sc["beacon"])
        else:
            image = np.full((480, 640, 3), 15, dtype=np.uint8)

        # Execute detection strictly on image pixels
        res = detector.detect(image)

        det_str = "YES" if res.detected else "NO"
        center_str = f"({res.center_x:.1f}, {res.center_y:.1f})" if res.detected else "None"
        bbox_str = f"[{res.bbox[0]},{res.bbox[1]}..]" if res.bbox else "None"
        conf_str = f"{res.confidence:.3f}"
        time_str = f"{res.processing_time_ms:.2f} ms"

        print(fmt.format(sc["id"], sc["name"][:31], det_str, center_str, bbox_str, conf_str, time_str))

        entry = {
            "scenario_id": sc["id"],
            "scenario_name": sc["name"],
            "expected_center": list(sc["expected_center"]) if sc["expected_center"] else None,
            "result": res.to_dict(),
        }
        report_entries.append(entry)

        # Use Scenario 2 (displaced beacon) for visual verification image
        if sc["id"] == "2" and res.detected:
            annotated = image.copy()
            h, w = annotated.shape[:2]

            # 1. Detected bounding box (bright green)
            xmin, ymin, xmax, ymax = res.bbox
            cv2.rectangle(annotated, (xmin, ymin), (xmax, ymax), (0, 255, 100), 2)

            # 2. Detected centroid reticle (bright green)
            cx, cy = int(round(res.center_x)), int(round(res.center_y))
            cv2.drawMarker(annotated, (cx, cy), (0, 255, 100), cv2.MARKER_CROSS, markerSize=18, thickness=2)
            cv2.circle(annotated, (cx, cy), 14, (0, 255, 100), 1, cv2.LINE_AA)

            # 3. Optical boresight reticle (gray/green crosshair at 320, 240)
            cv2.drawMarker(annotated, (320, 240), (80, 120, 80), cv2.MARKER_CROSS, markerSize=20, thickness=1)

            # 4. Top telemetry HUD
            cv2.rectangle(annotated, (0, 0), (w, 42), (12, 12, 18), -1)
            cv2.line(annotated, (0, 42), (w, 42), (0, 200, 255), 1)
            title = "AI-VISTA STEP 5A: BASELINE DETECTION RESULT"
            cv2.putText(annotated, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

            # 5. Bottom detection metrics banner
            cv2.rectangle(annotated, (0, h - 50), (w, h), (12, 12, 18), -1)
            cv2.line(annotated, (0, h - 50), (w, h - 50), (60, 60, 80), 1)

            hud1 = f"Detected Centroid: ({res.center_x:.2f}, {res.center_y:.2f}) | Bounding Box: {res.bbox}"
            hud2 = f"Confidence: {res.confidence:.2f} ({res.confidence*100:.1f}%) | Latency: {res.processing_time_ms:.2f} ms | Spot Area: {res.metadata.get('area_pixels', 0):.0f} px"

            cv2.putText(annotated, hud1, (14, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(annotated, hud2, (14, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 120), 1, cv2.LINE_AA)

            sample_viz_image = annotated

    print("-" * 95)
    print("All detection scenarios executed successfully.")
    print("=" * 95)

    # 1. Save JSON report
    json_path = os.path.join(output_dir, "step5_detection_baseline.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "step": "5A",
                "title": "Baseline Beacon Detection Report",
                "detector": detector.name,
                "scenarios": report_entries,
            },
            f,
            indent=2,
        )
    print(f"\n[Artifact Saved] Detection JSON report -> {json_path}")

    # 2. Save Visual validation image
    if sample_viz_image is not None:
        png_path = os.path.join(output_dir, "step5_detection_baseline.png")
        cv2.imwrite(png_path, sample_viz_image)
        print(f"[Artifact Saved] Detection Visual frame -> {png_path}\n")


if __name__ == "__main__":
    test_beacon_near_center()
    print("PASS: test_beacon_near_center")
    test_beacon_clearly_visible_displaced()
    print("PASS: test_beacon_clearly_visible_displaced")
    test_beacon_near_edge()
    print("PASS: test_beacon_near_edge")
    test_beacon_outside_fov()
    print("PASS: test_beacon_outside_fov")
    test_image_containing_no_beacon()
    print("PASS: test_image_containing_no_beacon")
    test_ground_truth_isolation()
    print("PASS: test_ground_truth_isolation")

    print("\nRunning full detection report generation...")
    run_full_detection_suite()
