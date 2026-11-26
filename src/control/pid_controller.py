"""
AI-VISTA: PID Controller
Problem Statement: SIH26169 (Smart India Hackathon 2026)
Step 7A: Closed-Loop Automatic Camera Control -- Generic PID.

A minimal, deterministic, unit-testable PID controller with optional
output and integral clamping.

CRITICAL ARCHITECTURE CONTRACT:
  - This module has NO dependency on camera, detection, tracking,
    simulation, disturbance, evaluation, or validation packages.
  - It operates purely on scalar error/dt values supplied by the
    caller; it has no notion of pixels, degrees, world coordinates,
    or ground truth.
"""

from typing import Optional, Tuple


class PIDController:
    """
    Standard discrete PID controller:

        output = Kp * e + Ki * integral(e dt) + Kd * de/dt

    Safe against dt <= 0: integral accumulation and the derivative
    term are skipped for that call (only the proportional term
    reacts), so the controller never divides by zero or produces a
    spurious derivative spike from a zero/negative timestep.
    """

    def __init__(
        self,
        kp: float = 1.0,
        ki: float = 0.0,
        kd: float = 0.0,
        output_limits: Optional[Tuple[Optional[float], Optional[float]]] = None,
        integral_limits: Optional[Tuple[Optional[float], Optional[float]]] = None,
    ):
        """
        Args:
            kp: Proportional gain.
            ki: Integral gain.
            kd: Derivative gain.
            output_limits: Optional (min, max) clamp applied to the
                final combined output. Either bound may be None to
                leave that side unclamped.
            integral_limits: Optional (min, max) clamp applied to the
                accumulated integral term (anti-windup). Either bound
                may be None to leave that side unclamped.
        """
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.output_limits = output_limits
        self.integral_limits = integral_limits

        self._integral = 0.0
        self._prev_error: Optional[float] = None

    def reset(self) -> None:
        """Clear integral accumulation and derivative history."""
        self._integral = 0.0
        self._prev_error = None

    @staticmethod
    def _clamp(value: float, limits: Optional[Tuple[Optional[float], Optional[float]]]) -> float:
        if limits is None:
            return value
        lo, hi = limits
        if lo is not None:
            value = max(lo, value)
        if hi is not None:
            value = min(hi, value)
        return value

    def update(self, error: float, dt: float) -> float:
        """
        Compute the next PID output for the given instantaneous error.

        Args:
            error: Current error signal. The caller defines the sign
                convention (e.g. measurement - setpoint); this class
                is agnostic to what the error physically represents.
            dt: Elapsed time in seconds since the previous update. If
                dt <= 0 (or None), the integral and derivative terms
                are held unchanged for this call -- only the
                proportional term contributes -- so a degenerate
                timestep never causes a division by zero or an
                artificial derivative spike.

        Returns:
            float: The combined, clamped controller output.
        """
        error = float(error)
        proportional = self.kp * error

        if dt is not None and dt > 0.0:
            self._integral += error * dt
            self._integral = self._clamp(self._integral, self.integral_limits)

            if self._prev_error is None:
                derivative = 0.0
            else:
                derivative = (error - self._prev_error) / dt
            self._prev_error = error
        else:
            derivative = 0.0

        integral_term = self.ki * self._integral
        derivative_term = self.kd * derivative

        output = proportional + integral_term + derivative_term
        return self._clamp(output, self.output_limits)

    def __repr__(self) -> str:
        return (
            f"PIDController(kp={self.kp}, ki={self.ki}, kd={self.kd}, "
            f"integral={self._integral:.4f})"
        )
