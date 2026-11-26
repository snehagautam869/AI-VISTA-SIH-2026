"""
AI-VISTA: Tracking State Representation
Problem Statement: SIH26169 (Smart India Hackathon 2026)

Defines the standardized, explainable snapshot of a tracker's belief about
the target's kinematic state at a single point in time.

This module is intentionally decoupled from DetectionResult: tracking is a
downstream consumer of detections, never the other way around. No fields
here reference world coordinates, camera state, or ground truth -- only the
tracker's own internal estimate.
"""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class TrackState:
    """
    Standardized snapshot of the tracker's current belief about the target.

    Attributes:
        locked: True if the tracker currently considers the target acquired
                (i.e. has a valid, trusted position/velocity estimate).
        x: Estimated horizontal image-plane position (pixels).
        y: Estimated vertical image-plane position (pixels).
        vx: Estimated horizontal velocity (pixels / second).
        vy: Estimated vertical velocity (pixels / second).
        consecutive_misses: Number of consecutive frames with no accepted
                             measurement update since the last successful update.
        frames_tracked: Total number of successful measurement updates since
                         the current lock was acquired (0 while unlocked).
        age: Total number of predict() calls processed since track creation
             (or since the last full reset), regardless of lock state.
    """

    locked: bool = False
    x: Optional[float] = None
    y: Optional[float] = None
    vx: float = 0.0
    vy: float = 0.0
    consecutive_misses: int = 0
    frames_tracked: int = 0
    age: int = 0

    @property
    def position(self) -> Optional[Tuple[float, float]]:
        """Return (x, y) if the tracker has a valid position estimate, else None."""
        if self.x is None or self.y is None:
            return None
        return (self.x, self.y)

    @property
    def velocity(self) -> Tuple[float, float]:
        """Return (vx, vy) estimate. Always defined (0.0 default when unlocked)."""
        return (self.vx, self.vy)

    def __repr__(self) -> str:
        if self.locked and self.x is not None and self.y is not None:
            return (
                f"TrackState(locked=True, pos=({self.x:.1f}, {self.y:.1f}), "
                f"vel=({self.vx:.1f}, {self.vy:.1f}), misses={self.consecutive_misses})"
            )
        return f"TrackState(locked=False, misses={self.consecutive_misses}, age={self.age})"
