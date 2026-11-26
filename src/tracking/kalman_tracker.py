"""
AI-VISTA: Continuous Tracking / State Estimation
Problem Statement: SIH26169 (Smart India Hackathon 2026)

Step 6A -- Constant-velocity Kalman filter for beacon tracking.

CRITICAL ARCHITECTURE CONTRACT:
  - The tracker is strictly DOWNSTREAM of detection.
  - It consumes ONLY `src.detection.detection_result.DetectionResult` objects
    (specifically: `detected`, `center_x`, `center_y`).
  - It has NO access to, and never imports, any simulation ground-truth or
    camera-kinematics state (e.g. simulated world layout, synthetic target
    definitions, or pan/tilt/position of the sensing device).
  - It does NOT modify DetectionResult. Tracking state lives entirely in the
    separate `TrackState` dataclass (see track_state.py).

State vector:  [x, y, vx, vy]
  x, y   : estimated beacon position in the image / sensor plane (pixels)
  vx, vy : estimated beacon velocity (pixels / second)

Model: standard discrete constant-velocity Kalman filter.
  Prediction:
      x_k = F(dt) @ x_{k-1}
      P_k = F(dt) @ P_{k-1} @ F(dt).T + Q(dt)
  Update (only when a detection is accepted):
      y   = z - H @ x_k                (innovation)
      S   = H @ P_k @ H.T + R          (innovation covariance)
      K   = P_k @ H.T @ inv(S)         (Kalman gain)
      x_k = x_k + K @ y
      P_k = (I - K@H) @ P_k @ (I - K@H).T + K @ R @ K.T   (Joseph form, numerically stable)
"""

import copy
from typing import Optional

import numpy as np

from src.detection.detection_result import DetectionResult
from src.tracking.track_state import TrackState


class KalmanTracker:
    """
    Simple, explainable constant-velocity Kalman filter for continuous
    single-target tracking downstream of a beacon detector.
    """

    STATE_DIM = 4  # [x, y, vx, vy]
    MEAS_DIM = 2   # [x, y]

    def __init__(
        self,
        process_noise_std: float = 5.0,
        measurement_noise_std: float = 3.0,
        max_consecutive_misses: int = 5,
        initial_position_variance: float = 50.0 ** 2,
        initial_velocity_variance: float = 200.0 ** 2,
        min_dt: float = 1e-6,
    ):
        """
        Args:
            process_noise_std: Standard deviation of the assumed random
                acceleration disturbance (pixels/s^2). Governs how quickly
                the filter trusts new measurements over its own prediction.
            measurement_noise_std: Standard deviation of detector centroid
                noise (pixels). Governs how much a single measurement is
                trusted.
            max_consecutive_misses: Number of consecutive missed detections
                tolerated before the lock is dropped.
            initial_position_variance: Initial uncertainty (pixels^2)
                assigned to position on acquisition.
            initial_velocity_variance: Initial uncertainty ((pixels/s)^2)
                assigned to velocity on acquisition (velocity is unknown
                at first detection, so this starts large).
            min_dt: Smallest allowed timestep used in predict() to avoid
                degenerate / singular matrices when dt <= 0.
        """
        if max_consecutive_misses < 1:
            raise ValueError("max_consecutive_misses must be >= 1")

        self.process_noise_std = float(process_noise_std)
        self.measurement_noise_std = float(measurement_noise_std)
        self.max_consecutive_misses = int(max_consecutive_misses)
        self.initial_position_variance = float(initial_position_variance)
        self.initial_velocity_variance = float(initial_velocity_variance)
        self.min_dt = float(min_dt)

        # Measurement matrix: observes position only.
        self._H = np.array(
            [[1.0, 0.0, 0.0, 0.0],
             [0.0, 1.0, 0.0, 0.0]]
        )

        # Fixed measurement noise covariance.
        self._R = np.eye(self.MEAS_DIM) * (self.measurement_noise_std ** 2)

        self._x: Optional[np.ndarray] = None  # (4,) state vector
        self._P: Optional[np.ndarray] = None  # (4,4) covariance

        self._state = TrackState()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _transition_matrix(dt: float) -> np.ndarray:
        """Constant-velocity state transition matrix F(dt)."""
        return np.array(
            [[1.0, 0.0, dt, 0.0],
             [0.0, 1.0, 0.0, dt],
             [0.0, 0.0, 1.0, 0.0],
             [0.0, 0.0, 0.0, 1.0]]
        )

    def _process_noise_matrix(self, dt: float) -> np.ndarray:
        """
        Discretized white-noise-acceleration process noise Q(dt), for a
        random acceleration disturbance with std `process_noise_std`.
        Decoupled identically between x and y axes.
        """
        q = self.process_noise_std ** 2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt

        # Standard discretized constant-velocity / white-noise-acceleration
        # blocks for a single axis:
        #   [[dt^4/4, dt^3/2], [dt^3/2, dt^2]] * q
        block = np.array(
            [[dt4 / 4.0, dt3 / 2.0],
             [dt3 / 2.0, dt2]]
        ) * q

        Q = np.zeros((self.STATE_DIM, self.STATE_DIM))
        # x, vx occupy indices 0, 2 ; y, vy occupy indices 1, 3
        Q[0, 0] = block[0, 0]
        Q[0, 2] = block[0, 1]
        Q[2, 0] = block[1, 0]
        Q[2, 2] = block[1, 1]

        Q[1, 1] = block[0, 0]
        Q[1, 3] = block[0, 1]
        Q[3, 1] = block[1, 0]
        Q[3, 3] = block[1, 1]

        return Q

    def _sync_public_state(self) -> None:
        """Refresh the externally-visible TrackState snapshot from internals."""
        if self._x is not None:
            self._state.x = float(self._x[0])
            self._state.y = float(self._x[1])
            self._state.vx = float(self._x[2])
            self._state.vy = float(self._x[3])

    def _initialize(self, cx: float, cy: float) -> None:
        """Acquire the target: (re)initialize the filter from a fresh detection."""
        self._x = np.array([cx, cy, 0.0, 0.0])
        self._P = np.diag(
            [
                self.initial_position_variance,
                self.initial_position_variance,
                self.initial_velocity_variance,
                self.initial_velocity_variance,
            ]
        )
        self._state = TrackState(
            locked=True,
            x=cx,
            y=cy,
            vx=0.0,
            vy=0.0,
            consecutive_misses=0,
            frames_tracked=1,
            age=self._state.age,
        )

    def _drop_lock(self) -> None:
        """Lose the lock after too many consecutive misses; ready for re-acquisition."""
        self._x = None
        self._P = None
        age = self._state.age
        self._state = TrackState(
            locked=False,
            x=None,
            y=None,
            vx=0.0,
            vy=0.0,
            consecutive_misses=self._state.consecutive_misses,
            frames_tracked=0,
            age=age,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Fully reset the tracker to its initial, unlocked state."""
        self._x = None
        self._P = None
        self._state = TrackState()

    @property
    def locked(self) -> bool:
        return self._state.locked

    @property
    def position(self):
        """Current estimated (x, y) position, or None if unlocked."""
        return self._state.position

    @property
    def velocity(self):
        """Current estimated (vx, vy) velocity."""
        return self._state.velocity

    def get_state(self) -> TrackState:
        """Return a copy of the current tracking state snapshot."""
        return copy.copy(self._state)

    def predict(self, dt: float) -> TrackState:
        """
        Propagate the internal state estimate forward by `dt` seconds using
        the constant-velocity motion model. Safe to call even while
        unlocked (no-op on the filter state in that case).

        Args:
            dt: Elapsed time since the previous predict/update, in seconds.

        Returns:
            TrackState: Snapshot of the tracker state after prediction.
        """
        dt = max(float(dt), self.min_dt)
        self._state.age += 1

        if self._x is not None and self._P is not None:
            F = self._transition_matrix(dt)
            Q = self._process_noise_matrix(dt)
            self._x = F @ self._x
            self._P = F @ self._P @ F.T + Q
            self._sync_public_state()

        return self.get_state()

    def update(self, detection: DetectionResult) -> TrackState:
        """
        Incorporate a new detector measurement (or a missed detection).

        Args:
            detection: A `DetectionResult` from an upstream detector.
                Only `detected`, `center_x`, and `center_y` are consulted.

        Returns:
            TrackState: Snapshot of the tracker state after the update.
        """
        has_measurement = bool(getattr(detection, "detected", False))
        cx = getattr(detection, "center_x", None)
        cy = getattr(detection, "center_y", None)
        has_measurement = has_measurement and cx is not None and cy is not None

        if has_measurement:
            if not self._state.locked or self._x is None:
                # Target acquisition (first detection, or re-acquisition
                # after a prior lock loss).
                self._initialize(float(cx), float(cy))
            else:
                # Standard Kalman measurement update.
                z = np.array([float(cx), float(cy)])
                y = z - (self._H @ self._x)
                S = self._H @ self._P @ self._H.T + self._R
                K = self._P @ self._H.T @ np.linalg.inv(S)

                self._x = self._x + K @ y

                I = np.eye(self.STATE_DIM)
                IKH = I - K @ self._H
                # Joseph form covariance update: stays symmetric positive
                # semi-definite even under numerical roundoff, so the
                # filter remains stable over long runs.
                self._P = IKH @ self._P @ IKH.T + K @ self._R @ K.T

                self._state.consecutive_misses = 0
                self._state.frames_tracked += 1
                self._sync_public_state()
        else:
            if self._state.locked:
                self._state.consecutive_misses += 1
                if self._state.consecutive_misses > self.max_consecutive_misses:
                    self._drop_lock()
            # If already unlocked, a missed detection is simply a no-op:
            # nothing to lose, and re-acquisition waits for a real detection.

        return self.get_state()

    def step(self, detection: DetectionResult, dt: float) -> TrackState:
        """
        Convenience method: predict forward by `dt`, then incorporate
        `detection`. Equivalent to calling `predict(dt)` followed by
        `update(detection)`.

        Args:
            detection: A `DetectionResult` from an upstream detector.
            dt: Elapsed time since the previous step, in seconds.

        Returns:
            TrackState: Snapshot of the tracker state after predict+update.
        """
        self.predict(dt)
        return self.update(detection)

    def __repr__(self) -> str:
        return f"KalmanTracker(state={self._state!r})"
