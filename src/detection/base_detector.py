"""
AI-VISTA: Base Detector Interface
Problem Statement: SIH26169 (Smart India Hackathon 2026)

Abstract base class defining the universal contract for all optical beacon
detectors in AI-VISTA. Decouples detection algorithms from camera, ground truth,
and tracking control systems.
"""

from abc import ABC, abstractmethod
import time
from typing import Optional
import numpy as np

from src.detection.detection_result import DetectionResult


class BaseDetector(ABC):
    """
    Abstract interface for optical beacon spot detectors.
    
    CRITICAL ARCHITECTURE CONTRACT:
      - Accepts ONLY a 2D/3D sensor image (e.g. 640 x 480).
      - Has NO access to ground-truth beacon world coordinates.
      - Has NO access to camera position, pan, or tilt state.
      - Operates strictly by inspecting image pixel values.
    """

    def __init__(self, name: str = "BaseDetector"):
        self.name = name

    def detect(self, image: np.ndarray) -> DetectionResult:
        """
        Public entrypoint for beacon detection.
        Validates input, records execution time, and delegates to subclass implementation.

        Args:
            image: Sensor image as numpy array (typically 640 x 480 x 3 uint8 or 640 x 480 grayscale).

        Returns:
            DetectionResult: Standardized detection result.
        """
        if image is None or not isinstance(image, np.ndarray):
            return DetectionResult(
                detected=False,
                confidence=0.0,
                processing_time_ms=0.0,
                metadata={"error": "Invalid or empty image input"},
            )

        t_start = time.perf_counter()
        result = self._detect_impl(image)
        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        # Ensure processing time is captured accurately
        result.processing_time_ms = t_elapsed_ms
        return result

    @abstractmethod
    def _detect_impl(self, image: np.ndarray) -> DetectionResult:
        """
        Subclass-specific beacon detection logic.

        Args:
            image: Validated numpy array sensor image.

        Returns:
            DetectionResult: Detected bounding box, center, and confidence.
        """
        raise NotImplementedError("Subclasses must implement _detect_impl()")

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
