"""
AI-VISTA: Beacon Motion Models
Problem Statement: SIH26169 (Smart India Hackathon 2026)

Modular trajectory generators for the optical beacon target.
Supports four mandatory SIH motion profiles:
  1. Straight line (with boundary reflection)
  2. Circular trajectory
  3. Figure-8 trajectory (Lissajous / Lemniscate)
  4. Random walk (Brownian motion with inertia)
"""

import math
from typing import Tuple, Optional
import numpy as np


class BaseMotion:
    """Base class for all beacon motion models."""

    def update(self, current_pos: Tuple[float, float], dt: float = 1.0 / 30.0) -> Tuple[float, float]:
        """
        Compute the new beacon position (x, y).

        Args:
            current_pos: Current (x, y) coordinates of the beacon.
            dt: Time elapsed since the last update in seconds (default: 1/30 s).

        Returns:
            Tuple[float, float]: New (x, y) coordinates.
        """
        raise NotImplementedError("Subclasses must implement update()")

    def reset(self) -> None:
        """Reset internal timers or state variables."""
        pass


class StraightLineMotion(BaseMotion):
    """
    Linear motion with constant speed and specular boundary reflection.
    """

    def __init__(
        self,
        speed: float = 120.0,
        angle_degrees: float = 35.0,
        world_size: Tuple[int, int] = (2000, 2000),
        margin: float = 30.0,
    ):
        """
        Args:
            speed: Velocity magnitude in pixels per second.
            angle_degrees: Initial heading angle in degrees (0 = right, 90 = down).
            world_size: (width, height) of the virtual environment.
            margin: Boundary offset before reflecting.
        """
        self.speed = speed
        self.world_w, self.world_h = world_size
        self.margin = margin

        rad = math.radians(angle_degrees)
        self.vx = self.speed * math.cos(rad)
        self.vy = self.speed * math.sin(rad)

    def update(self, current_pos: Tuple[float, float], dt: float = 1.0 / 30.0) -> Tuple[float, float]:
        x, y = current_pos
        new_x = x + self.vx * dt
        new_y = y + self.vy * dt

        # Reflect off horizontal boundaries
        if new_x <= self.margin:
            new_x = self.margin
            self.vx = abs(self.vx)
        elif new_x >= self.world_w - self.margin:
            new_x = self.world_w - self.margin
            self.vx = -abs(self.vx)

        # Reflect off vertical boundaries
        if new_y <= self.margin:
            new_y = self.margin
            self.vy = abs(self.vy)
        elif new_y >= self.world_h - self.margin:
            new_y = self.world_h - self.margin
            self.vy = -abs(self.vy)

        return new_x, new_y

    def reset(self) -> None:
        pass


class CircularMotion(BaseMotion):
    """
    Smooth circular orbit around a configurable center point.
    """

    def __init__(
        self,
        center: Tuple[float, float] = (1000.0, 1000.0),
        radius: float = 350.0,
        angular_speed: float = 0.5,
        initial_phase: float = 0.0,
    ):
        """
        Args:
            center: (cx, cy) orbit center in pixels.
            radius: Radius of the orbit in pixels.
            angular_speed: Angular velocity in radians per second.
            initial_phase: Initial angle offset in radians.
        """
        self.cx, self.cy = center
        self.radius = radius
        self.angular_speed = angular_speed
        self.time = initial_phase / (angular_speed if angular_speed != 0 else 1.0)

    def update(self, current_pos: Tuple[float, float], dt: float = 1.0 / 30.0) -> Tuple[float, float]:
        self.time += dt
        theta = self.angular_speed * self.time
        new_x = self.cx + self.radius * math.cos(theta)
        new_y = self.cy + self.radius * math.sin(theta)
        return new_x, new_y

    def reset(self) -> None:
        self.time = 0.0


class Figure8Motion(BaseMotion):
    """
    Smooth Figure-8 (Lemniscate / Lissajous) trajectory.
    x(t) = cx + Ax * sin(omega * t)
    y(t) = cy + Ay * sin(2 * omega * t) / 2
    """

    def __init__(
        self,
        center: Tuple[float, float] = (1000.0, 1000.0),
        amplitude_x: float = 400.0,
        amplitude_y: float = 250.0,
        frequency: float = 0.35,
    ):
        """
        Args:
            center: (cx, cy) center of the figure-8 pattern.
            amplitude_x: Horizontal span in pixels.
            amplitude_y: Vertical span in pixels.
            frequency: Frequency multiplier in cycles per second.
        """
        self.cx, self.cy = center
        self.ax = amplitude_x
        self.ay = amplitude_y
        self.omega = 2.0 * math.pi * frequency
        self.time = 0.0

    def update(self, current_pos: Tuple[float, float], dt: float = 1.0 / 30.0) -> Tuple[float, float]:
        self.time += dt
        new_x = self.cx + self.ax * math.sin(self.omega * self.time)
        new_y = self.cy + (self.ay / 2.0) * math.sin(2.0 * self.omega * self.time)
        return new_x, new_y

    def reset(self) -> None:
        self.time = 0.0


class RandomMotion(BaseMotion):
    """
    Random walk model with inertia/momentum and boundary containment.
    """

    def __init__(
        self,
        max_speed: float = 150.0,
        inertia: float = 0.92,
        world_size: Tuple[int, int] = (2000, 2000),
        margin: float = 50.0,
        seed: Optional[int] = 42,
    ):
        """
        Args:
            max_speed: Maximum velocity limit in pixels per second.
            inertia: Velocity smoothing factor in [0.0, 1.0] (higher = smoother flight).
            world_size: (width, height) of the virtual environment.
            margin: Inset margin from world boundaries.
            seed: Optional random seed for deterministic reproduction.
        """
        self.max_speed = max_speed
        self.inertia = inertia
        self.world_w, self.world_h = world_size
        self.margin = margin
        self.rng = np.random.default_rng(seed)

        self.vx = 0.0
        self.vy = 0.0

    def update(self, current_pos: Tuple[float, float], dt: float = 1.0 / 30.0) -> Tuple[float, float]:
        x, y = current_pos

        # Generate a small random acceleration kick
        accel_x = self.rng.normal(0.0, self.max_speed * 1.5)
        accel_y = self.rng.normal(0.0, self.max_speed * 1.5)

        # Update smoothed velocity
        self.vx = self.inertia * self.vx + (1.0 - self.inertia) * accel_x
        self.vy = self.inertia * self.vy + (1.0 - self.inertia) * accel_y

        # Clamp speed
        speed = math.hypot(self.vx, self.vy)
        if speed > self.max_speed:
            scale = self.max_speed / speed
            self.vx *= scale
            self.vy *= scale

        new_x = x + self.vx * dt
        new_y = y + self.vy * dt

        # Soft bounce if hitting margins
        if new_x <= self.margin:
            new_x = self.margin
            self.vx = abs(self.vx)
        elif new_x >= self.world_w - self.margin:
            new_x = self.world_w - self.margin
            self.vx = -abs(self.vx)

        if new_y <= self.margin:
            new_y = self.margin
            self.vy = abs(self.vy)
        elif new_y >= self.world_h - self.margin:
            new_y = self.world_h - self.margin
            self.vy = -abs(self.vy)

        return new_x, new_y

    def reset(self) -> None:
        self.vx = 0.0
        self.vy = 0.0


def create_motion_model(mode: str = "straight", **kwargs) -> BaseMotion:
    """
    Factory function to instantiate a motion model by name.

    Args:
        mode: Motion profile ('straight', 'circular', 'figure8', 'random').
        kwargs: Configuration arguments passed to the specific motion class.

    Returns:
        BaseMotion: Configured motion model instance.
    """
    import inspect

    normalized = mode.strip().lower().replace("-", "").replace("_", "")

    mapping = {
        "straight": StraightLineMotion,
        "line": StraightLineMotion,
        "straightline": StraightLineMotion,
        "circular": CircularMotion,
        "circle": CircularMotion,
        "figure8": Figure8Motion,
        "fig8": Figure8Motion,
        "lemniscate": Figure8Motion,
        "random": RandomMotion,
        "brownian": RandomMotion,
    }

    cls = mapping.get(normalized)
    if cls is None:
        raise ValueError(
            f"Unknown motion mode: '{mode}'. "
            f"Supported modes: 'straight', 'circular', 'figure8', 'random'."
        )

    sig = inspect.signature(cls.__init__)
    valid_params = set(sig.parameters.keys()) - {"self"}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_params}

    return cls(**filtered_kwargs)

