"""
AI-VISTA: Beacon Target Module
Problem Statement: SIH26169 (Smart India Hackathon 2026)

Defines the optical beacon target emitter with configurable position,
size, and shape (default: 10 x 10 pixel square).
"""

from typing import Tuple, Optional


class BeaconTarget:
    """
    Represents an optical beacon target spot in the FSOC simulation.
    
    Default SIH parameters:
    - Shape: Square
    - Size: 10 x 10 pixels
    - Initial position: configurable (default center: 1000, 1000)
    """

    def __init__(
        self,
        initial_position: Optional[Tuple[float, float]] = None,
        size: int = 10,
        shape: str = "square",
        color: Tuple[int, int, int] = (255, 255, 255),
        intensity: float = 1.0,
    ):
        """
        Initialize the beacon target.

        Args:
            initial_position: (x, y) initial coordinates in pixels (default: (1000.0, 1000.0)).
            size: Width and height of the beacon spot in pixels (default: 10).
            shape: Geometric spot shape (default: "square").
            color: Spot color in BGR format (default: pure white (255, 255, 255)).
            intensity: Normalized optical emission intensity between 0.0 and 1.0 (default: 1.0).
        """
        if initial_position is None:
            self.x = 1000.0
            self.y = 1000.0
        else:
            self.x = float(initial_position[0])
            self.y = float(initial_position[1])

        self.initial_position = (self.x, self.y)
        self.size = size
        self.shape = shape.lower()
        self.color = color
        self.intensity = max(0.0, min(1.0, intensity))

    def update_position(self, x: float, y: float) -> None:
        """Update current beacon centroid coordinates."""
        self.x = float(x)
        self.y = float(y)

    def get_position(self) -> Tuple[float, float]:
        """Get current beacon centroid as (x, y)."""
        return self.x, self.y

    def get_bounding_box(self) -> Tuple[int, int, int, int]:
        """
        Get integer pixel bounding box (xmin, ymin, xmax, ymax) centered on (x, y).
        """
        half = self.size / 2.0
        xmin = int(round(self.x - half))
        ymin = int(round(self.y - half))
        xmax = xmin + self.size
        ymax = ymin + self.size
        return xmin, ymin, xmax, ymax

    def reset(self, position: Optional[Tuple[float, float]] = None) -> None:
        """Reset the beacon back to initial or specified position."""
        target_pos = position if position is not None else self.initial_position
        self.update_position(target_pos[0], target_pos[1])

    def __repr__(self) -> str:
        return (
            f"BeaconTarget(pos=({self.x:.1f}, {self.y:.1f}), "
            f"size={self.size}x{self.size}, shape='{self.shape}')"
        )
