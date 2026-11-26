"""
AI-VISTA: Standardized Detection Result
Problem Statement: SIH26169 (Smart India Hackathon 2026)

Defines the universal data structure returned by all beacon detectors
(baseline computer vision, morphological, and future AI/ML models).
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any


@dataclass
class DetectionResult:
    """
    Standardized result emitted by any AI-VISTA beacon detector.
    
    Attributes:
        detected: True if a beacon candidate was identified in the image, False otherwise.
        center_x: Horizontal pixel coordinate of detected beacon centroid in sensor frame (0 to W-1).
        center_y: Vertical pixel coordinate of detected beacon centroid in sensor frame (0 to H-1).
        bbox: Bounding box as (xmin, ymin, xmax, ymax) in integer pixel coordinates.
        confidence: Detection confidence score between 0.0 and 1.0.
        processing_time_ms: Inference / processing execution time in milliseconds.
        metadata: Optional dictionary with auxiliary diagnostic information
                  (e.g., spot area, peak intensity, contour metrics).
    """
    detected: bool
    center_x: Optional[float] = None
    center_y: Optional[float] = None
    bbox: Optional[Tuple[int, int, int, int]] = None
    confidence: float = 0.0
    processing_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def center(self) -> Optional[Tuple[float, float]]:
        """Return (center_x, center_y) if detected, else None."""
        if self.detected and self.center_x is not None and self.center_y is not None:
            return (self.center_x, self.center_y)
        return None

    @property
    def width(self) -> Optional[int]:
        """Width of detected bounding box in pixels."""
        if self.bbox is not None:
            return self.bbox[2] - self.bbox[0]
        return None

    @property
    def height(self) -> Optional[int]:
        """Height of detected bounding box in pixels."""
        if self.bbox is not None:
            return self.bbox[3] - self.bbox[1]
        return None

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to a JSON-serializable dictionary."""
        return {
            "detected": self.detected,
            "center_x": round(self.center_x, 3) if self.center_x is not None else None,
            "center_y": round(self.center_y, 3) if self.center_y is not None else None,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "confidence": round(self.confidence, 4),
            "processing_time_ms": round(self.processing_time_ms, 3),
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        if self.detected:
            return (
                f"DetectionResult(detected=True, center=({self.center_x:.1f}, {self.center_y:.1f}), "
                f"bbox={self.bbox}, conf={self.confidence:.2f}, time={self.processing_time_ms:.2f}ms)"
            )
        return f"DetectionResult(detected=False, conf=0.0, time={self.processing_time_ms:.2f}ms)"
