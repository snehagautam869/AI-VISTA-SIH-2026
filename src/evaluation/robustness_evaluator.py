"""
AI-VISTA: Detection Robustness Evaluator
Problem Statement: SIH26169 (Smart India Hackathon 2026)
Step 5B: Detection Robustness Evaluation.

This module benchmarks the existing BaselineBeaconDetector (Step 5A) against
a controlled set of geometric and disturbance scenarios.

UNLIKE the detector itself, this evaluation/benchmarking layer IS permitted
to know ground-truth beacon world/sensor positions, camera state, and
simulation parameters -- that knowledge is required to score detector output
against the truth. The detector under test never receives any of this; it is
only ever given a rendered/disturbed sensor image, exactly as in Step 5A.

Responsibilities:
  1. Render or receive controlled sensor test images (clean + disturbed).
  2. Run BaselineBeaconDetector on each image.
  3. Compare detections against ground truth (when a beacon is expected).
  4. Aggregate detection rate, false-positive rate, centroid error
     statistics, confidence, and latency.
  5. Persist a JSON report and a PNG summary visualization.

No tracking, Kalman filtering, YOLO/deep-learning, or camera-control logic
is introduced here -- this module strictly measures Step 5A's behavior.
"""

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt

from src.simulation.environment import VirtualEnvironment
from src.simulation.target import BeaconTarget
from src.simulation.renderer import EnvironmentRenderer
from src.camera.virtual_camera import VirtualCamera
from src.detection.baseline_detector import BaselineBeaconDetector

from src.disturbances.image_disturbances import (
    add_gaussian_noise,
    adjust_brightness,
    adjust_contrast,
    apply_gaussian_blur,
)


# ---------------------------------------------------------------------------
# Pinned, reproducible disturbance parameters (per project specification)
# ---------------------------------------------------------------------------
NOISE_SIGMA_LOW = 5.0
NOISE_SIGMA_MEDIUM = 15.0
NOISE_SIGMA_HIGH = 30.0

BRIGHTNESS_DIM_DELTA = -50.0
BRIGHTNESS_BRIGHT_DELTA = 50.0

CONTRAST_REDUCED_FACTOR = 0.6
CONTRAST_INCREASED_FACTOR = 1.4

BLUR_KSIZE = 5
BLUR_SIGMA = 1.5

BASE_SEED = 42


@dataclass
class CaseDefinition:
    """Definition of a single controlled robustness test case."""
    case_id: str
    name: str
    group: str
    cam_pos: Optional[Tuple[float, float]]
    pan: Optional[float]
    tilt: Optional[float]
    beacon_pos: Optional[Tuple[float, float]]
    expected_center: Optional[Tuple[float, float]]
    expects_detection: bool
    disturbance: Optional[Dict[str, Any]] = field(default_factory=lambda: None)


def _render_clean_sensor_frame(
    cam_pos: Tuple[float, float],
    pan: float,
    tilt: float,
    beacon_pos: Tuple[float, float],
) -> np.ndarray:
    """
    Render a clean 640x480 sensor frame using the existing (unmodified)
    simulation/camera stack. Mirrors the helper used in Step 5A's
    tests/test_detection.py.
    """
    env = VirtualEnvironment(2000, 2000)
    target = BeaconTarget(initial_position=beacon_pos, size=10, shape="square")
    cam = VirtualCamera(
        world_size=(2000, 2000),
        initial_position=cam_pos,
        output_resolution=(640, 480),
        pan=pan,
        tilt=tilt,
    )
    renderer = EnvironmentRenderer(env)
    world_canvas = renderer.render_frame(target, cam, "step5b_eval", 1, 30.0)
    return cam.get_camera_view(world_canvas)


def _blank_sensor_frame() -> np.ndarray:
    """Synthetic dark sensor image containing no beacon."""
    return np.full((480, 640, 3), 15, dtype=np.uint8)


def _apply_disturbance(image: np.ndarray, disturbance: Optional[Dict[str, Any]]) -> np.ndarray:
    """Apply the named disturbance (if any) to an image using pinned parameters."""
    if disturbance is None:
        return image

    kind = disturbance["type"]
    if kind == "gaussian_noise":
        return add_gaussian_noise(image, sigma=disturbance["sigma"], seed=disturbance["seed"])
    if kind == "brightness":
        return adjust_brightness(image, delta=disturbance["delta"])
    if kind == "contrast":
        return adjust_contrast(image, factor=disturbance["factor"])
    if kind == "gaussian_blur":
        return apply_gaussian_blur(image, ksize=disturbance["ksize"], sigma=disturbance["sigma"])

    raise ValueError(f"Unknown disturbance type: {kind}")


def build_case_definitions() -> List[CaseDefinition]:
    """
    Build the fixed, reproducible list of Step 5B robustness test cases.

    Geometry for the geometric cases mirrors Step 5A's verified scenarios
    (tests/test_detection.py) so expected centers are already known-correct.
    """
    center_geom = dict(cam_pos=(1000.0, 1000.0), pan=0.0, tilt=0.0, beacon_pos=(1000.0, 1000.0))
    center_expected = (320.0, 240.0)

    cases: List[CaseDefinition] = [
        CaseDefinition(
            case_id="1",
            name="Clean - beacon near center",
            group="clean",
            expects_detection=True,
            expected_center=center_expected,
            disturbance=None,
            **center_geom,
        ),
        CaseDefinition(
            case_id="2",
            name="Clean - beacon displaced",
            group="clean",
            cam_pos=(1050.0, 970.0),
            pan=0.0,
            tilt=0.0,
            beacon_pos=(1000.0, 1000.0),
            expected_center=(270.0, 270.0),
            expects_detection=True,
            disturbance=None,
        ),
        CaseDefinition(
            case_id="3",
            name="Beacon near FOV edge",
            group="geometry",
            cam_pos=(1000.0, 1000.0),
            pan=1.85,
            tilt=-1.35,
            beacon_pos=(1000.0, 1000.0),
            expected_center=(24.0, 24.0),
            expects_detection=True,
            disturbance=None,
        ),
        CaseDefinition(
            case_id="4",
            name="Beacon outside FOV",
            group="negative",
            cam_pos=(1500.0, 1500.0),
            pan=0.0,
            tilt=0.0,
            beacon_pos=(1000.0, 1000.0),
            expected_center=None,
            expects_detection=False,
            disturbance=None,
        ),
        CaseDefinition(
            case_id="5",
            name="No-beacon (blank) image",
            group="negative",
            cam_pos=None,
            pan=None,
            tilt=None,
            beacon_pos=None,
            expected_center=None,
            expects_detection=False,
            disturbance=None,
        ),
        CaseDefinition(
            case_id="6",
            name="Gaussian noise - low (sigma=5)",
            group="noise",
            expects_detection=True,
            expected_center=center_expected,
            disturbance={"type": "gaussian_noise", "sigma": NOISE_SIGMA_LOW, "seed": BASE_SEED},
            **center_geom,
        ),
        CaseDefinition(
            case_id="7",
            name="Gaussian noise - medium (sigma=15)",
            group="noise",
            expects_detection=True,
            expected_center=center_expected,
            disturbance={"type": "gaussian_noise", "sigma": NOISE_SIGMA_MEDIUM, "seed": BASE_SEED + 1},
            **center_geom,
        ),
        CaseDefinition(
            case_id="8",
            name="Gaussian noise - high (sigma=30)",
            group="noise",
            expects_detection=True,
            expected_center=center_expected,
            disturbance={"type": "gaussian_noise", "sigma": NOISE_SIGMA_HIGH, "seed": BASE_SEED + 2},
            **center_geom,
        ),
        CaseDefinition(
            case_id="9",
            name="Brightness - dimmer (delta=-50)",
            group="brightness",
            expects_detection=True,
            expected_center=center_expected,
            disturbance={"type": "brightness", "delta": BRIGHTNESS_DIM_DELTA},
            **center_geom,
        ),
        CaseDefinition(
            case_id="10",
            name="Brightness - brighter (delta=+50)",
            group="brightness",
            expects_detection=True,
            expected_center=center_expected,
            disturbance={"type": "brightness", "delta": BRIGHTNESS_BRIGHT_DELTA},
            **center_geom,
        ),
        CaseDefinition(
            case_id="11",
            name="Contrast - reduced (factor=0.6)",
            group="contrast",
            expects_detection=True,
            expected_center=center_expected,
            disturbance={"type": "contrast", "factor": CONTRAST_REDUCED_FACTOR},
            **center_geom,
        ),
        CaseDefinition(
            case_id="12",
            name="Contrast - increased (factor=1.4)",
            group="contrast",
            expects_detection=True,
            expected_center=center_expected,
            disturbance={"type": "contrast", "factor": CONTRAST_INCREASED_FACTOR},
            **center_geom,
        ),
        CaseDefinition(
            case_id="13",
            name="Gaussian blur (ksize=5, sigma=1.5)",
            group="blur",
            expects_detection=True,
            expected_center=center_expected,
            disturbance={"type": "gaussian_blur", "ksize": BLUR_KSIZE, "sigma": BLUR_SIGMA},
            **center_geom,
        ),
    ]
    return cases


def _euclidean(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class DetectionRobustnessEvaluator:
    """
    Runs the fixed Step 5B case suite against BaselineBeaconDetector and
    produces aggregate robustness metrics plus a per-case report.
    """

    def __init__(self, detector: Optional[BaselineBeaconDetector] = None):
        self.detector = detector if detector is not None else BaselineBeaconDetector()

    def render_case_image(self, case: CaseDefinition) -> np.ndarray:
        """Render (or synthesize) the raw sensor image for a case, then disturb it."""
        if case.cam_pos is not None:
            image = _render_clean_sensor_frame(case.cam_pos, case.pan, case.tilt, case.beacon_pos)
        else:
            image = _blank_sensor_frame()
        return _apply_disturbance(image, case.disturbance)

    def evaluate_case(self, case: CaseDefinition) -> Dict[str, Any]:
        """Render, detect, and score a single case against ground truth."""
        image = self.render_case_image(case)
        result = self.detector.detect(image)

        centroid_error_px: Optional[float] = None
        outcome: str

        if case.expects_detection:
            # Ground truth exists: a beacon is genuinely present and expected in-FOV.
            if result.detected:
                outcome = "true_positive"
                centroid_error_px = _euclidean(
                    (result.center_x, result.center_y), case.expected_center
                )
            else:
                outcome = "false_negative"  # missed detection
        else:
            # No ground-truth target expected (outside FOV / no-beacon image).
            if result.detected:
                outcome = "false_positive"
            else:
                outcome = "true_negative"  # correct rejection

        return {
            "case_id": case.case_id,
            "case_name": case.name,
            "group": case.group,
            "expects_detection": case.expects_detection,
            "expected_center": list(case.expected_center) if case.expected_center else None,
            "disturbance": case.disturbance,
            "result": result.to_dict(),
            "outcome": outcome,
            "centroid_error_px": (
                round(centroid_error_px, 3) if centroid_error_px is not None else None
            ),
        }

    def run(self, cases: Optional[List[CaseDefinition]] = None) -> Dict[str, Any]:
        """Run the full case suite and compute aggregate robustness metrics."""
        if cases is None:
            cases = build_case_definitions()

        per_case_results = [self.evaluate_case(c) for c in cases]

        positive_cases = [r for r in per_case_results if r["expects_detection"]]
        negative_cases = [r for r in per_case_results if not r["expects_detection"]]

        true_positives = [r for r in positive_cases if r["outcome"] == "true_positive"]
        false_negatives = [r for r in positive_cases if r["outcome"] == "false_negative"]
        false_positives = [r for r in negative_cases if r["outcome"] == "false_positive"]
        true_negatives = [r for r in negative_cases if r["outcome"] == "true_negative"]

        centroid_errors = [
            r["centroid_error_px"] for r in true_positives if r["centroid_error_px"] is not None
        ]
        all_detected = [r for r in per_case_results if r["result"]["detected"]]
        confidences = [r["result"]["confidence"] for r in all_detected]
        latencies = [r["result"]["processing_time_ms"] for r in per_case_results]

        detection_rate = (
            len(true_positives) / len(positive_cases) if positive_cases else None
        )
        false_positive_rate = (
            len(false_positives) / len(negative_cases) if negative_cases else None
        )
        mean_error = float(np.mean(centroid_errors)) if centroid_errors else None
        max_error = float(np.max(centroid_errors)) if centroid_errors else None
        mean_confidence = float(np.mean(confidences)) if confidences else None
        mean_latency_ms = float(np.mean(latencies)) if latencies else None

        summary = {
            "total_cases": len(per_case_results),
            "positive_cases": len(positive_cases),
            "negative_cases": len(negative_cases),
            "true_positives": len(true_positives),
            "false_negatives_missed_detections": len(false_negatives),
            "false_positives": len(false_positives),
            "true_negatives_correct_rejections": len(true_negatives),
            "detection_rate": round(detection_rate, 4) if detection_rate is not None else None,
            "false_positive_rate": (
                round(false_positive_rate, 4) if false_positive_rate is not None else None
            ),
            "mean_centroid_error_px": round(mean_error, 3) if mean_error is not None else None,
            "max_centroid_error_px": round(max_error, 3) if max_error is not None else None,
            "mean_confidence": round(mean_confidence, 4) if mean_confidence is not None else None,
            "mean_latency_ms": round(mean_latency_ms, 3) if mean_latency_ms is not None else None,
        }

        return {
            "step": "5B",
            "title": "Baseline Detector Robustness Evaluation Report",
            "detector": self.detector.name,
            "seed": BASE_SEED,
            "pinned_parameters": {
                "gaussian_noise": {
                    "low_sigma": NOISE_SIGMA_LOW,
                    "medium_sigma": NOISE_SIGMA_MEDIUM,
                    "high_sigma": NOISE_SIGMA_HIGH,
                },
                "brightness": {
                    "dimmer_delta": BRIGHTNESS_DIM_DELTA,
                    "brighter_delta": BRIGHTNESS_BRIGHT_DELTA,
                },
                "contrast": {
                    "reduced_factor": CONTRAST_REDUCED_FACTOR,
                    "increased_factor": CONTRAST_INCREASED_FACTOR,
                },
                "gaussian_blur": {
                    "ksize": BLUR_KSIZE,
                    "sigma": BLUR_SIGMA,
                },
            },
            "summary": summary,
            "cases": per_case_results,
        }


_OUTCOME_COLORS = {
    "true_positive": "#2ecc71",   # green
    "false_negative": "#e67e22",  # orange - missed detection
    "false_positive": "#e74c3c",  # red - false positive
    "true_negative": "#3498db",   # blue - true negative (correct rejection)
}
_OUTCOME_TAGS = {
    "true_positive": "TP",
    "false_negative": "MISS",
    "false_positive": "FP",
    "true_negative": "TN",
}


def _plot_summary(report: Dict[str, Any], png_path: str) -> None:
    """
    Build a summary visualization of the robustness results.

    Centroid error alone is not a useful axis here: the baseline detector is
    sub-pixel accurate on every case it actually fires on, so the meaningful
    signal is (a) whether it detected at all, (b) how confident it was when
    it did, and (c) latency. The chart below shows confidence per case
    (0 for a non-detection), colored/labelled by outcome, plus a compact
    text panel with the aggregate metrics and the exact centroid errors.
    """
    cases = report["cases"]
    summary = report["summary"]

    case_labels = [f"{c['case_id']}\n{c['group']}" for c in cases]
    confidences = [c["result"]["confidence"] for c in cases]
    colors = [_OUTCOME_COLORS[c["outcome"]] for c in cases]

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), gridspec_kw={"height_ratios": [3, 1.6, 1.2]})

    # --- Panel 1: confidence per case, colored/labelled by outcome ---
    ax1 = axes[0]
    bars = ax1.bar(case_labels, confidences, color=colors)
    ax1.axhline(
        0.35, color="black", linestyle="--", linewidth=1, label="Detector min_confidence (0.35)",
    )
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title(
        "AI-VISTA Step 5B: Baseline Detector Robustness - Confidence & Outcome by Case",
        fontsize=12,
    )
    ax1.set_xlabel("Case ID / Group")
    ax1.set_ylabel("Detection Confidence")
    ax1.legend(loc="upper right", fontsize=9)

    for bar, c in zip(bars, cases):
        tag = _OUTCOME_TAGS[c["outcome"]]
        err = c["centroid_error_px"]
        label = tag if err is None else f"{tag}\n{err:.2f}px"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.02,
            label,
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    # --- Panel 2: latency per case ---
    ax2 = axes[1]
    latencies = [c["result"]["processing_time_ms"] for c in cases]
    ax2.bar(case_labels, latencies, color="#7f8c8d")
    ax2.set_ylabel("Latency (ms)")
    ax2.set_xlabel("Case ID / Group")

    # --- Panel 3: aggregate summary text ---
    ax3 = axes[2]
    ax3.axis("off")
    legend_line = "  ".join(f"{tag}={color}" for tag, color in [
        ("TP", "green"), ("MISS(FN)", "orange"), ("FP", "red"), ("TN", "blue"),
    ])
    summary_text = (
        f"Detection Rate: {summary['detection_rate']}   |   "
        f"False Positive Rate: {summary['false_positive_rate']}\n"
        f"Mean Centroid Error: {summary['mean_centroid_error_px']} px   |   "
        f"Max Centroid Error: {summary['max_centroid_error_px']} px\n"
        f"Mean Confidence: {summary['mean_confidence']}   |   "
        f"Mean Latency: {summary['mean_latency_ms']} ms\n"
        f"TP: {summary['true_positives']}  |  "
        f"Missed (FN): {summary['false_negatives_missed_detections']}  |  "
        f"FP: {summary['false_positives']}  |  "
        f"TN: {summary['true_negatives_correct_rejections']}\n"
        f"Colors -> {legend_line}"
    )
    ax3.text(0.01, 0.5, summary_text, fontsize=10.5, va="center", family="monospace")

    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def run_robustness_suite(
    output_dir: str = "data/output",
    json_filename: str = "step5b_detection_robustness.json",
    png_filename: str = "step5b_detection_robustness.png",
) -> Dict[str, Any]:
    """
    Run the complete Step 5B robustness suite and persist JSON + PNG artifacts.

    Returns:
        The full report dict (same content written to the JSON file).
    """
    os.makedirs(output_dir, exist_ok=True)

    evaluator = DetectionRobustnessEvaluator()
    report = evaluator.run()

    json_path = os.path.join(output_dir, json_filename)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    png_path = os.path.join(output_dir, png_filename)
    _plot_summary(report, png_path)

    report["_artifacts"] = {"json_path": json_path, "png_path": png_path}
    return report


if __name__ == "__main__":
    result = run_robustness_suite()
    print(json.dumps(result["summary"], indent=2))
