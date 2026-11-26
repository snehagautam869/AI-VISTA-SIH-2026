"""
AI-VISTA: Tracking Package
Problem Statement: SIH26169 (Smart India Hackathon 2026)

Step 6A -- Continuous tracking / state estimation.

Exposes the constant-velocity Kalman filter tracker and its associated
state snapshot dataclass. This package is strictly downstream of
`src.detection`: it consumes `DetectionResult` objects only, and has no
access to world coordinates, camera state, or simulation ground truth.
"""

from src.tracking.track_state import TrackState
from src.tracking.kalman_tracker import KalmanTracker

__all__ = ["TrackState", "KalmanTracker"]
