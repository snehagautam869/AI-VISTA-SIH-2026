"""
AI-VISTA: Baseline vs YOLO Detector Comparison Report (Additive, Optional)
Problem Statement: SIH26169 (Smart India Hackathon 2026)

Judge-facing report that runs the SAME, EXISTING, already-tested Step 8
telemetry harness (`src.evaluation.telemetry.run_telemetry_evaluation`)
once with the baseline detector and once with the YOLO detector, over the
identical scenario (mode, geometry, frame count), and puts the resulting
`PerformanceMetrics` side by side.

CRITICAL HONESTY RULE:
  If YOLO weights/dependency are unavailable, this module does NOT run a
  "yolo" pass at all (it never lets the detector_factory's silent
  baseline-fallback masquerade as YOLO numbers). It reports YOLO as
  "not evaluated" with a clear reason, and only ever presents baseline
  numbers as YOLO if YOLO genuinely ran.

This module does not modify BaselineBeaconDetector, KalmanTracker,
ServoController, VirtualCamera, or the Step 8/Step 9A evaluation code --
it only calls their existing public APIs.
"""

import csv
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from src.detection.yolo_detector import YOLODetector
from src.detection.baseline_detector import BaselineBeaconDetector
from src.evaluation.telemetry import run_telemetry_evaluation
from src.evaluation.performance_metrics import compute_metrics


def _run_one(detector, mode, max_frames, horizontal_fov, vertical_fov, dt) -> Dict[str, Any]:
    recorder = run_telemetry_evaluation(
        mode=mode,
        max_frames=max_frames,
        horizontal_fov=horizontal_fov,
        vertical_fov=vertical_fov,
        dt=dt,
        detector=detector,
    )
    metrics = compute_metrics(recorder.records)
    return metrics.to_dict()


def _fmt(value, suffix="", nd=None):
    if value is None:
        return "N/A"
    if nd is not None and isinstance(value, float):
        value = round(value, nd)
    return f"{value}{suffix}"


def _build_markdown(report: Dict[str, Any]) -> str:
    lines = []
    lines.append("# AI-VISTA: Baseline vs YOLO Detector Comparison Report")
    lines.append("")
    lines.append(f"Generated: {report['generated_at_utc']}")
    lines.append(f"Scenario: mode={report['configuration']['trajectory_mode']}, "
                 f"frames={report['configuration']['max_frames']}, "
                 f"hfov={report['configuration']['horizontal_fov_deg']}, "
                 f"vfov={report['configuration']['vertical_fov_deg']}")
    lines.append("")

    b = report["baseline"]["metrics"]
    lines.append("## Baseline (BaselineCVDetector) -- MEASURED")
    lines.append(f"- Detection rate (locked frames): {_fmt(b['lock_retention_rate_percent'], '%')}")
    lines.append(f"- Target loss rate: {_fmt(b['target_loss_rate_percent'], '%')}")
    lines.append(f"- Avg tracking error: {_fmt(b['average_tracking_error_px'], ' px')}")
    lines.append(f"- RMSE tracking error: {_fmt(b['rmse_tracking_error_px'], ' px')}")
    lines.append(f"- Max tracking error: {_fmt(b['max_tracking_error_px'], ' px')}")
    lines.append(f"- Acquisition time: {_fmt(b['acquisition_time_s'], ' s')}")
    lines.append(f"- Re-acquisition time (avg): {_fmt(b['reacquisition_time_s'], ' s')}")
    lines.append(f"- Target loss events: {b['num_target_loss_events']}")
    lines.append(f"- Average FPS (pipeline only): {_fmt(b['average_fps'])}")
    lines.append(f"- Average frame latency: {_fmt(b['average_frame_time_ms'], ' ms')}")
    lines.append("")

    lines.append("## YOLO (YOLODetector)")
    if report["yolo"]["evaluated"]:
        y = report["yolo"]["metrics"]
        lines.append(f"- Backend: {report['yolo']['backend']}  |  Weights: {report['yolo']['weights_path']}")
        lines.append(f"- Detection rate (locked frames): {_fmt(y['lock_retention_rate_percent'], '%')}")
        lines.append(f"- Target loss rate: {_fmt(y['target_loss_rate_percent'], '%')}")
        lines.append(f"- Avg tracking error: {_fmt(y['average_tracking_error_px'], ' px')}")
        lines.append(f"- RMSE tracking error: {_fmt(y['rmse_tracking_error_px'], ' px')}")
        lines.append(f"- Max tracking error: {_fmt(y['max_tracking_error_px'], ' px')}")
        lines.append(f"- Acquisition time: {_fmt(y['acquisition_time_s'], ' s')}")
        lines.append(f"- Re-acquisition time (avg): {_fmt(y['reacquisition_time_s'], ' s')}")
        lines.append(f"- Target loss events: {y['num_target_loss_events']}")
        lines.append(f"- Average FPS (pipeline only): {_fmt(y['average_fps'])}")
        lines.append(f"- Average frame latency: {_fmt(y['average_frame_time_ms'], ' ms')}")
        lines.append("")
        lines.append("_These are MEASURED numbers from an actual local YOLO backend run "
                     "against the simulator -- not fabricated._")
    else:
        lines.append("**NOT EVALUATED** -- YOLO weights/dependency were unavailable in this "
                     "environment, so no YOLO numbers are reported (none were fabricated).")
        lines.append("")
        lines.append(f"Reason: {report['yolo']['unavailable_reason']}")
    lines.append("")
    lines.append("## Notes")
    lines.append("- Both passes reuse the identical, unmodified Step 7B/Step 8 pipeline "
                 "wiring (VirtualEnvironment -> VirtualCamera -> Detector -> KalmanTracker "
                 "-> ServoController), swapping ONLY the detector stage.")
    lines.append("- Ground truth is used exclusively by the evaluation layer to score "
                 "already-produced tracker output; it is never fed into detection, "
                 "tracking, or control.")
    return "\n".join(lines)


def run_comparison_report(
    mode: str = "circular",
    max_frames: int = 300,
    horizontal_fov: float = 4.0,
    vertical_fov: float = 3.0,
    dt: float = 1.0 / 30.0,
    yolo_weights: Optional[str] = None,
    yolo_conf: float = 0.25,
    output_dir: str = "data/output",
    json_filename: str = "detector_comparison_report.json",
    md_filename: str = "detector_comparison_report.md",
    csv_filename: str = "detector_comparison_summary.csv",
) -> Dict[str, Any]:
    """
    Run the baseline detector, and (only if genuinely available) the YOLO
    detector, through the identical Step 8 telemetry harness, and write a
    JSON + Markdown + CSV comparison report.

    Returns the full report dict, plus `_artifacts` (written file paths)
    and `_markdown` (the rendered markdown, for CLI printing).
    """
    baseline_detector = BaselineBeaconDetector()
    baseline_metrics = _run_one(
        baseline_detector, mode, max_frames, horizontal_fov, vertical_fov, dt
    )

    yolo_detector = YOLODetector(weights_path=yolo_weights, conf_threshold=yolo_conf)
    yolo_section: Dict[str, Any] = {
        "evaluated": False,
        "backend": None,
        "weights_path": yolo_detector.weights_path,
        "unavailable_reason": yolo_detector.unavailable_reason,
        "metrics": None,
    }
    if yolo_detector.is_available:
        yolo_metrics = _run_one(
            yolo_detector, mode, max_frames, horizontal_fov, vertical_fov, dt
        )
        yolo_section.update(
            {
                "evaluated": True,
                "backend": yolo_detector.backend_kind,
                "metrics": yolo_metrics,
            }
        )

    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "trajectory_mode": mode,
            "max_frames": max_frames,
            "horizontal_fov_deg": horizontal_fov,
            "vertical_fov_deg": vertical_fov,
            "nominal_dt_s": dt,
        },
        "baseline": {
            "detector_name": baseline_detector.name,
            "metrics": baseline_metrics,
        },
        "yolo": yolo_section,
    }

    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, json_filename)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    markdown = _build_markdown(report)
    md_path = os.path.join(output_dir, md_filename)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown)

    csv_path = os.path.join(output_dir, csv_filename)
    fieldnames = [
        "detector",
        "evaluated",
        "lock_retention_rate_percent",
        "target_loss_rate_percent",
        "average_tracking_error_px",
        "rmse_tracking_error_px",
        "max_tracking_error_px",
        "acquisition_time_s",
        "reacquisition_time_s",
        "num_target_loss_events",
        "average_fps",
        "average_frame_time_ms",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        row = {"detector": "baseline", "evaluated": True}
        row.update({k: baseline_metrics.get(k) for k in fieldnames if k not in ("detector", "evaluated")})
        writer.writerow(row)
        row = {"detector": "yolo", "evaluated": yolo_section["evaluated"]}
        if yolo_section["evaluated"]:
            row.update({k: yolo_section["metrics"].get(k) for k in fieldnames if k not in ("detector", "evaluated")})
        else:
            row.update({k: None for k in fieldnames if k not in ("detector", "evaluated")})
        writer.writerow(row)

    report["_artifacts"] = {
        "json_path": json_path,
        "md_path": md_path,
        "csv_path": csv_path,
    }
    report["_markdown"] = markdown
    return report


if __name__ == "__main__":
    result = run_comparison_report()
    print(result["_markdown"])
