"""
AI-VISTA: Baseline Computer Vision Beacon Detector
Problem Statement: SIH26169 (Smart India Hackathon 2026)

Classical computer vision detector for the synthetic optical beacon target.
Operates exclusively on the 640 x 480 sensor pixel array without access
to ground-truth, camera kinematics, or world state.

Serves as the deterministic baseline for future AI/ML detection models.
"""

from typing import Tuple, Optional, Dict, Any
import cv2
import numpy as np

from src.detection.base_detector import BaseDetector
from src.detection.detection_result import DetectionResult


class BaselineBeaconDetector(BaseDetector):
    """
    Classical intensity and morphological contour detector for synthetic optical beacon spots.
    
    Processing Pipeline:
      1. Grayscale luminance extraction.
      2. High-dynamic-range optical spot thresholding.
      3. Connected component / external contour extraction.
      4. Geometric filtering (spot area, aspect ratio, peak brightness).
      5. Sub-pixel spatial moment centroiding (m10/m00, m01/m00).
      6. Confidence scoring based on spot geometry and optical intensity.
    """

    def __init__(
        self,
        intensity_threshold: int = 220,
        expected_size: int = 10,
        min_area: float = 12.0,
        max_area: float = 900.0,
        min_confidence: float = 0.35,
        name: str = "BaselineCVDetector",
    ):
        """
        Args:
            intensity_threshold: Minimum brightness threshold for spot detection (default: 220).
            expected_size: Nominal target size in pixels (default: 10x10 square).
            min_area: Minimum bounding/contour area in pixels (default: 12.0).
            max_area: Maximum allowed area in pixels (default: 900.0).
            min_confidence: Minimum score threshold to declare detection (default: 0.35).
            name: Diagnostic detector label.
        """
        super().__init__(name=name)
        self.threshold = intensity_threshold
        self.expected_size = expected_size
        self.expected_area = float(expected_size * expected_size)  # 100 px
        self.min_area = min_area
        self.max_area = max_area
        self.min_confidence = min_confidence

    def _detect_impl(self, image: np.ndarray) -> DetectionResult:
        """
        Perform beacon spot detection by inspecting image pixels.
        """
        # 1. Grayscale luminance extraction
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # 2. Binary intensity thresholding
        _, binary = cv2.threshold(gray, self.threshold, 255, cv2.THRESH_BINARY)

        # 3. Connected component / contour analysis
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return DetectionResult(
                detected=False,
                confidence=0.0,
                metadata={"reason": "No high-intensity contours found above threshold"},
            )

        best_candidate: Optional[Dict[str, Any]] = None
        best_score = -1.0

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = float(w * h)

            # Geometric area filter
            if area < self.min_area or area > self.max_area:
                continue

            # Aspect ratio filter (synthetic square spot should be near 1.0)
            aspect_ratio = float(w) / max(1.0, float(h))
            if aspect_ratio < 0.35 or aspect_ratio > 2.8:
                continue

            # Sub-pixel spatial moment centroiding
            M = cv2.moments(cnt)
            if M["m00"] > 1e-4:
                cx = float(M["m10"] / M["m00"])
                cy = float(M["m01"] / M["m00"])
            else:
                cx = float(x + (w / 2.0))
                cy = float(y + (h / 2.0))

            # Sample spot peak intensity
            roi = gray[y : y + h, x : x + w]
            peak_val = float(np.max(roi)) if roi.size > 0 else 0.0

            # Confidence scoring components
            intensity_score = peak_val / 255.0
            area_match_score = np.exp(-abs(area - self.expected_area) / max(1.0, self.expected_area))
            aspect_match_score = np.exp(-abs(aspect_ratio - 1.0))

            confidence = (
                0.50 * intensity_score
                + 0.30 * float(area_match_score)
                + 0.20 * float(aspect_match_score)
            )
            confidence = max(0.0, min(1.0, confidence))

            if confidence > best_score:
                best_score = confidence
                best_candidate = {
                    "cx": cx,
                    "cy": cy,
                    "bbox": (int(x), int(y), int(x + w), int(y + h)),
                    "confidence": confidence,
                    "area": area,
                    "aspect_ratio": round(aspect_ratio, 2),
                    "peak_intensity": int(peak_val),
                }

        if best_candidate is not None and best_candidate["confidence"] >= self.min_confidence:
            return DetectionResult(
                detected=True,
                center_x=best_candidate["cx"],
                center_y=best_candidate["cy"],
                bbox=best_candidate["bbox"],
                confidence=best_candidate["confidence"],
                metadata={
                    "area_pixels": best_candidate["area"],
                    "aspect_ratio": best_candidate["aspect_ratio"],
                    "peak_intensity": best_candidate["peak_intensity"],
                    "contours_evaluated": len(contours),
                },
            )

        return DetectionResult(
            detected=False,
            confidence=0.0,
            metadata={"reason": "No candidate contour satisfied geometric/confidence filters"},
        )
