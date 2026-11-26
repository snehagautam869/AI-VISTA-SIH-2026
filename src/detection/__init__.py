"""
AI-VISTA: Detection Package
Standardized beacon detection interfaces and baseline implementations.
"""

from src.detection.detection_result import DetectionResult
from src.detection.base_detector import BaseDetector
from src.detection.baseline_detector import BaselineBeaconDetector
from src.detection.yolo_detector import YOLODetector
from src.detection.detector_factory import (
    create_detector,
    DetectorSelection,
    VALID_DETECTOR_KINDS,
    DEFAULT_DETECTOR_KIND,
)

__all__ = [
    "DetectionResult",
    "BaseDetector",
    "BaselineBeaconDetector",
    "YOLODetector",
    "create_detector",
    "DetectorSelection",
    "VALID_DETECTOR_KINDS",
    "DEFAULT_DETECTOR_KIND",
]
