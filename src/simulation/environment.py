"""
AI-VISTA: Virtual Environment Module
Problem Statement: SIH26169 (Smart India Hackathon 2026)

Defines the 2000 x 2000 pixel virtual simulation canvas representing
the wide-area search space for FSOC beacon coarse alignment.
"""

from typing import Tuple
import numpy as np


class VirtualEnvironment:
    """
    Represents the simulated 2D optical communication environment.
    
    Default dimensions: 2000 x 2000 pixels as specified by SIH requirements.
    """

    def __init__(self, width: int = 2000, height: int = 2000, background_color: Tuple[int, int, int] = (15, 15, 20)):
        """
        Initialize the virtual environment.

        Args:
            width: Width of the virtual world in pixels (default: 2000).
            height: Height of the virtual world in pixels (default: 2000).
            background_color: BGR color for the canvas background (default: dark space tone).
        """
        self.width = width
        self.height = height
        self.background_color = background_color

    def get_dimensions(self) -> Tuple[int, int]:
        """Return (width, height) in pixels."""
        return self.width, self.height

    def is_within_bounds(self, x: float, y: float, margin: float = 0.0) -> bool:
        """
        Check whether a given coordinate (x, y) is inside the world boundary.

        Args:
            x: X-coordinate in pixels.
            y: Y-coordinate in pixels.
            margin: Optional inset margin from the borders.
        """
        return (margin <= x < self.width - margin) and (margin <= y < self.height - margin)

    def clamp_coordinates(self, x: float, y: float, margin: float = 0.0) -> Tuple[float, float]:
        """
        Clamp coordinate (x, y) to remain strictly within the world bounds.
        """
        clamped_x = max(margin, min(float(self.width - 1 - margin), float(x)))
        clamped_y = max(margin, min(float(self.height - 1 - margin), float(y)))
        return clamped_x, clamped_y

    def create_canvas(self) -> np.ndarray:
        """
        Create a fresh numpy image canvas for the current simulation frame.
        
        Returns:
            np.ndarray: uint8 image of shape (height, width, 3) initialized to background_color.
        """
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        canvas[:] = self.background_color
        return canvas

    def __repr__(self) -> str:
        return f"VirtualEnvironment(width={self.width}, height={self.height})"
