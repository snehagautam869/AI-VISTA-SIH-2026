"""
AI-VISTA: Detector Factory (Optional YOLO Branch)
Problem Statement: SIH26169 (Smart India Hackathon 2026)

Single, additive entry point used by `main.py` (CLI `--detector`) and the
evaluation/comparison harnesses to select between the two available
`BaseDetector` implementations:

    "baseline"  -> BaselineBeaconDetector   (STABLE, PROTECTED, default)
    "yolo"      -> YOLODetector             (OPTIONAL)

This module contains NO detection, tracking, or control logic of its own.
It exists purely so callers get one obvious, testable place that:
  - defaults to the baseline detector (per the stable-baseline requirement),
  - gracefully falls back to the baseline detector -- printing a clear,
    non-fatal message -- if YOLO is requested but its weights/dependency
    are unavailable, and
  - never raises just because YOLO isn't installed/available.
"""

from dataclasses import dataclass
from typing import Optional

from src.detection.base_detector import BaseDetector
from src.detection.baseline_detector import BaselineBeaconDetector
from src.detection.yolo_detector import YOLODetector

VALID_DETECTOR_KINDS = ("baseline", "yolo")
DEFAULT_DETECTOR_KIND = "baseline"


@dataclass
class DetectorSelection:
    """Result of `create_detector()`: the detector instance plus provenance."""

    detector: BaseDetector
    requested_kind: str
    active_kind: str
    fell_back: bool
    message: Optional[str] = None

    @property
    def label(self) -> str:
        """Judge-friendly telemetry label, e.g. 'BASELINE' or 'YOLO'."""
        return self.active_kind.upper()


def create_detector(
    kind: str = DEFAULT_DETECTOR_KIND,
    yolo_weights: Optional[str] = None,
    yolo_conf: float = 0.25,
    print_messages: bool = True,
) -> DetectorSelection:
    """
    Build the requested detector, with graceful fallback to baseline.

    Args:
        kind: "baseline" (default) or "yolo".
        yolo_weights: Optional explicit path to YOLO weights (.onnx/.pt).
            Ignored when kind == "baseline".
        yolo_conf: Confidence threshold passed to YOLODetector.
        print_messages: If True, prints the fallback / status message to
            stdout (judge-friendly CLI feedback). Tests typically pass
            False to keep output quiet.

    Returns:
        DetectorSelection: never raises purely because YOLO is
        unavailable -- worst case, `active_kind` silently becomes
        "baseline" with `fell_back=True` and an explanatory `message`.
    """
    kind = (kind or DEFAULT_DETECTOR_KIND).lower()
    if kind not in VALID_DETECTOR_KINDS:
        raise ValueError(
            f"Unknown detector kind '{kind}'. Valid options: {VALID_DETECTOR_KINDS}"
        )

    if kind == "baseline":
        return DetectorSelection(
            detector=BaselineBeaconDetector(),
            requested_kind="baseline",
            active_kind="baseline",
            fell_back=False,
            message=None,
        )

    # kind == "yolo"
    yolo = YOLODetector(weights_path=yolo_weights, conf_threshold=yolo_conf)
    if yolo.is_available:
        return DetectorSelection(
            detector=yolo,
            requested_kind="yolo",
            active_kind="yolo",
            fell_back=False,
            message=(
                f"YOLO detector active (backend={yolo.backend_kind}, "
                f"weights={yolo.weights_path})."
            ),
        )

    message = (
        "[AI-VISTA] --detector yolo requested, but YOLO is unavailable:\n"
        f"    {yolo.unavailable_reason}\n"
        "[AI-VISTA] Falling back to --detector baseline "
        "(BaselineBeaconDetector). The tracking/control pipeline is "
        "unaffected -- only the detector stage changed."
    )
    if print_messages:
        print(message)

    return DetectorSelection(
        detector=BaselineBeaconDetector(),
        requested_kind="yolo",
        active_kind="baseline",
        fell_back=True,
        message=message,
    )
