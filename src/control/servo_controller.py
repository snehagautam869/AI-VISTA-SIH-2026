"""
AI-VISTA: Visual Servo Controller
Problem Statement: SIH26169 (Smart India Hackathon 2026)
Step 7A: Closed-Loop Automatic Camera Control.

Converts a tracked beacon position in SENSOR image coordinates into
pan/tilt angular correction commands for the VirtualCamera gimbal.

Desired pipeline (this module implements the last two stages):

    Virtual camera frame
           |
    BaselineBeaconDetector
           |
    KalmanTracker
           |
    TrackState (x, y)
           |
    pixel error from sensor center      <-- this module
           |
    PID / visual-servo controller        <-- this module
           |
    pan/tilt command
           |
    VirtualCamera (caller applies it)

CRITICAL ARCHITECTURE CONTRACT:
  - This module NEVER imports or accesses BeaconTarget,
    VirtualEnvironment, world coordinates, or any other ground truth.
  - It NEVER imports VirtualCamera (or any of src.camera/src.simulation)
    directly. Sensor geometry (width, height, pixels-per-degree) and
    the physical rate limit are supplied explicitly by the caller
    through the constructor -- mirroring the values VirtualCamera
    already exposes as `out_w`, `out_h`, `ppd_x`, `ppd_y`, and
    `max_pan_tilt_rate` -- so this module stays decoupled and
    independently testable.
  - It consumes only a plain `(locked, position)` pair -- i.e. exactly
    the information already present on a `TrackState` snapshot
    (`state.locked`, `state.position`) -- without importing the
    `TrackState` class itself, so it has no coupling to the tracking
    package either.
  - The returned pan/tilt deltas are already rate-limited to the
    supplied `max_pan_tilt_rate` for the given `dt`. The caller
    applies them via `VirtualCamera.change_pan()` / `change_tilt()`,
    which independently re-clamps to the gimbal's absolute travel
    limits (+/-45 deg) -- so physical limits are enforced twice,
    defensively, and never bypassed.

SIGN CONVENTION (derived directly from src/camera/projection.py --
NOT assumed):

    compute_boresight_center():
        cx = x_base + pan_deg * ppd_x
        cy = y_base - tilt_deg * ppd_y

    world_to_sensor_coordinates():
        u = (xw - cx) + out_w / 2
        v = (yw - cy) + out_h / 2

  => Increasing PAN increases cx  (boresight moves RIGHT in world).
  => Increasing TILT decreases cy (boresight moves UP    in world).

  If the beacon appears RIGHT of sensor center (u > out_w/2), then
  xw > cx, so cx must INCREASE to close the gap -> PAN must INCREASE.
  Pan correction is therefore DIRECTLY proportional to the horizontal
  pixel error (u - out_w/2): no sign flip.

  If the beacon appears BELOW sensor center (v > out_h/2), then
  yw > cy, so cy must INCREASE to close the gap. Since increasing tilt
  DECREASES cy, cy is increased by DECREASING tilt -> tilt correction
  is INVERSELY proportional to the vertical pixel error (v - out_h/2):
  a sign flip is required before feeding it to the tilt PID axis.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

from src.control.pid_controller import PIDController


@dataclass
class ServoCommand:
    """
    Result of a single ServoController.compute() call.

    Attributes:
        pan_delta_deg: Angular pan correction (degrees) to apply via
            VirtualCamera.change_pan(). Positive = pan right.
        tilt_delta_deg: Angular tilt correction (degrees) to apply via
            VirtualCamera.change_tilt(). Positive = tilt up.
        error_x_px: Horizontal pixel error actually used (post-
            deadband) relative to sensor center.
        error_y_px: Vertical pixel error actually used (post-
            deadband) relative to sensor center.
        in_deadband: True if both axes fell within the deadband and
            were treated as zero error.
        active: False when the tracker is unlocked/lost -- in that
            case both deltas are guaranteed to be exactly 0.0.
    """
    pan_delta_deg: float = 0.0
    tilt_delta_deg: float = 0.0
    error_x_px: float = 0.0
    error_y_px: float = 0.0
    in_deadband: bool = False
    active: bool = False


class ServoController:
    """
    Visual-servo controller: sensor-space pixel error -> pan/tilt
    angular correction, respecting the camera's own physical pan/tilt
    rate limit.
    """

    def __init__(
        self,
        sensor_width: int,
        sensor_height: int,
        pixels_per_degree: Tuple[float, float],
        max_pan_tilt_rate: float = 5.0,
        deadband_px: float = 0.0,
        pan_pid: Optional[PIDController] = None,
        tilt_pid: Optional[PIDController] = None,
        max_correction_deg: Optional[float] = None,
    ):
        """
        Args:
            sensor_width: Camera sensor width in pixels (e.g. 640).
            sensor_height: Camera sensor height in pixels (e.g. 480).
            pixels_per_degree: (ppd_x, ppd_y) explicit pixel-to-angle
                conversion, supplied by the caller (mirrors
                VirtualCamera.ppd_x / ppd_y). This controller never
                imports or instantiates VirtualCamera itself.
            max_pan_tilt_rate: Physical gimbal rate limit in deg/s,
                mirroring VirtualCamera's own `max_pan_tilt_rate`
                (SIH spec default: 5.0 deg/s).
            deadband_px: Pixel error radius (per axis) inside which no
                correction is issued, to avoid dithering on detector /
                centroid noise.
            pan_pid / tilt_pid: Optional pre-configured PIDController
                instances (one per axis, since pan and tilt may need
                different tuning). If omitted, simple proportional-
                only controllers (Kp=1.0) are created.
            max_correction_deg: Optional absolute cap (degrees) applied
                to a single correction, independent of the rate limit.
        """
        if sensor_width <= 0 or sensor_height <= 0:
            raise ValueError("sensor_width and sensor_height must be > 0")

        self.sensor_width = int(sensor_width)
        self.sensor_height = int(sensor_height)
        self.center_x = self.sensor_width / 2.0
        self.center_y = self.sensor_height / 2.0

        ppd_x, ppd_y = pixels_per_degree
        if ppd_x <= 0 or ppd_y <= 0:
            raise ValueError("pixels_per_degree components must be > 0")
        self.ppd_x = float(ppd_x)
        self.ppd_y = float(ppd_y)

        self.max_pan_tilt_rate = float(max_pan_tilt_rate)
        self.deadband_px = float(max(0.0, deadband_px))
        self.max_correction_deg = max_correction_deg

        self.pan_pid = pan_pid if pan_pid is not None else PIDController(kp=1.0)
        self.tilt_pid = tilt_pid if tilt_pid is not None else PIDController(kp=1.0)

    def reset(self) -> None:
        """Reset both axis PID controllers (clears integral/derivative history)."""
        self.pan_pid.reset()
        self.tilt_pid.reset()

    def _apply_deadband(self, error_px: float) -> float:
        if abs(error_px) < self.deadband_px:
            return 0.0
        return error_px

    def _rate_limit(self, delta_deg: float, dt: float) -> float:
        if dt is None or dt <= 0.0:
            return 0.0
        max_step = self.max_pan_tilt_rate * dt
        return max(-max_step, min(max_step, delta_deg))

    def compute(
        self,
        locked: bool,
        position: Optional[Tuple[float, float]],
        dt: float,
    ) -> ServoCommand:
        """
        Compute one pan/tilt correction step.

        Args:
            locked: Whether the upstream tracker currently has a valid
                lock (mirrors `TrackState.locked`).
            position: (x, y) tracked beacon position in SENSOR pixel
                coordinates (mirrors `TrackState.position`), or None.
            dt: Elapsed time in seconds since the previous compute()
                call.

        Returns:
            ServoCommand: pan/tilt deltas (degrees) to apply via
            VirtualCamera.change_pan() / change_tilt(), already
            clamped to the configured max angular rate for this dt.
            Returns an all-zero, inactive command when unlocked/lost,
            and resets both PID axes so no stale correction or
            integral windup carries over into the next acquisition.
        """
        if not locked or position is None:
            self.reset()
            return ServoCommand(active=False)

        x_px, y_px = position
        error_x_px = float(x_px) - self.center_x
        error_y_px = float(y_px) - self.center_y

        error_x_px = self._apply_deadband(error_x_px)
        error_y_px = self._apply_deadband(error_y_px)

        in_deadband = (error_x_px == 0.0 and error_y_px == 0.0)

        # Convert pixel error to angular (degree) error using the
        # supplied pixels-per-degree scale.
        error_x_deg = error_x_px / self.ppd_x
        error_y_deg = error_y_px / self.ppd_y

        # PAN: direct relationship (see module docstring derivation).
        raw_pan = self.pan_pid.update(error_x_deg, dt)

        # TILT: inverse relationship -- sign-flip the error before the
        # PID axis so a positive tilt_pid output always means
        # "increase tilt" (move boresight up), consistent with
        # VirtualCamera.change_tilt()'s own convention.
        raw_tilt = self.tilt_pid.update(-error_y_deg, dt)

        if self.max_correction_deg is not None:
            raw_pan = max(-self.max_correction_deg, min(self.max_correction_deg, raw_pan))
            raw_tilt = max(-self.max_correction_deg, min(self.max_correction_deg, raw_tilt))

        pan_delta = self._rate_limit(raw_pan, dt)
        tilt_delta = self._rate_limit(raw_tilt, dt)

        return ServoCommand(
            pan_delta_deg=pan_delta,
            tilt_delta_deg=tilt_delta,
            error_x_px=error_x_px,
            error_y_px=error_y_px,
            in_deadband=in_deadband,
            active=True,
        )

    def __repr__(self) -> str:
        return (
            f"ServoController(sensor={self.sensor_width}x{self.sensor_height}, "
            f"ppd=({self.ppd_x:.1f},{self.ppd_y:.1f}), "
            f"max_rate={self.max_pan_tilt_rate}deg/s)"
        )
