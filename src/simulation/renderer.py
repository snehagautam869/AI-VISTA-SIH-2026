"""
AI-VISTA: Simulation & Camera Renderer
Problem Statement: SIH26169 (Smart India Hackathon 2026)

Handles visualization of:
  A. The complete 2000 x 2000 virtual simulation world.
  B. The camera footprint (FOV bounding box, boresight crosshair, and pan/tilt state).
  C. The isolated 640 x 480 camera sensor view with optical reticle and telemetry.
"""

from typing import Tuple, Optional
import math
import cv2
import numpy as np

from src.simulation.environment import VirtualEnvironment
from src.simulation.target import BeaconTarget
from src.camera.virtual_camera import VirtualCamera


class EnvironmentRenderer:
    """
    Renders both the full virtual simulation canvas and the isolated camera view.
    """

    def __init__(
        self,
        environment: VirtualEnvironment,
        world_window_name: str = "AI-VISTA: Virtual World (2000x2000)",
        camera_window_name: str = "AI-VISTA: Camera Sensor View (640x480)",
        display_size: Optional[Tuple[int, int]] = (800, 800),
    ):
        """
        Args:
            environment: VirtualEnvironment instance (2000 x 2000).
            world_window_name: Title of the full world visualization window.
            camera_window_name: Title of the 640 x 480 camera sensor window.
            display_size: Scaled display size for world canvas (default: 800x800).
        """
        self.env = environment
        self.world_window_name = world_window_name
        self.camera_window_name = camera_window_name
        self.display_size = display_size

    def render_frame(
        self,
        target: BeaconTarget,
        camera: Optional[VirtualCamera] = None,
        motion_mode: str = "",
        frame_idx: int = 0,
        fps: float = 0.0,
    ) -> np.ndarray:
        """
        Render the 2000 x 2000 virtual world canvas showing:
          1. Spatial grid and world center
          2. The moving 10 x 10 beacon spot
          3. The camera's FOV bounding box and optical boresight (if camera provided)
          4. Top telemetry HUD
        """
        canvas = self.env.create_canvas()

        # 1. Spatial reference grid lines every 200 pixels
        grid_color = (25, 25, 35)
        for x in range(200, self.env.width, 200):
            cv2.line(canvas, (x, 0), (x, self.env.height), grid_color, 1)
        for y in range(200, self.env.height, 200):
            cv2.line(canvas, (0, y), (self.env.width, y), grid_color, 1)

        # World origin / center crosshair
        cx_w, cy_w = self.env.width // 2, self.env.height // 2
        cv2.drawMarker(canvas, (cx_w, cy_w), (40, 40, 60), cv2.MARKER_CROSS, markerSize=30, thickness=1)

        # 2. Render Virtual Camera FOV and Boresight if camera provided
        if camera is not None:
            # 4 corners of the camera FOV footprint in world coordinates
            corners = camera.get_fov_corners()
            pts = corners.astype(np.int32).reshape((-1, 1, 2))

            # Draw camera FOV bounding box (bright green)
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 255, 120), thickness=2)

            # Draw transparent fill inside the camera FOV
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [pts], (0, 50, 20))
            cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, canvas)

            # Camera boresight center (where optical axis points)
            bs_x, bs_y = camera.get_boresight()
            bs_pt = (int(round(bs_x)), int(round(bs_y)))
            cv2.drawMarker(canvas, bs_pt, (0, 255, 120), cv2.MARKER_CROSS, markerSize=20, thickness=2)

            # Camera base platform position marker (orange dot)
            base_pt = (int(round(camera.x)), int(round(camera.y)))
            cv2.circle(canvas, base_pt, 6, (0, 165, 255), thickness=-1)
            cv2.putText(canvas, "Cam Base", (base_pt[0] + 8, base_pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

            # FOV label
            lbl_pos = (int(corners[0][0]), max(20, int(corners[0][1]) - 10))
            cv2.putText(canvas, f"FOV: {camera.h_fov}°x{camera.v_fov}° (640x480)", lbl_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 120), 1, cv2.LINE_AA)

        # 3. Render Optical Beacon Target (10 x 10 square)
        xmin, ymin, xmax, ymax = target.get_bounding_box()
        xmin_c = max(0, min(self.env.width - 1, xmin))
        ymin_c = max(0, min(self.env.height - 1, ymin))
        xmax_c = max(0, min(self.env.width, xmax))
        ymax_c = max(0, min(self.env.height, ymax))

        if xmax_c > xmin_c and ymax_c > ymin_c:
            cv2.rectangle(canvas, (xmin_c, ymin_c), (xmax_c, ymax_c), target.color, thickness=-1)
            # Subtle optical glow ring around beacon for human eye tracking
            target_pt = (int(round(target.x)), int(round(target.y)))
            cv2.circle(canvas, target_pt, target.size + 4, (80, 200, 255), thickness=1)

        # 4. Telemetry HUD bar
        hud_bg = (10, 10, 15)
        cv2.rectangle(canvas, (0, 0), (self.env.width, 70), hud_bg, thickness=-1)
        cv2.line(canvas, (0, 70), (self.env.width, 70), (0, 150, 255), thickness=2)

        info_left = (
            f"AI-VISTA (SIH26169) | World: {self.env.width}x{self.env.height} | "
            f"Frame: {frame_idx:05d} | FPS: {fps:4.1f} | Motion: {motion_mode.upper()}"
        )
        if camera is not None:
            bs_x, bs_y = camera.get_boresight()
            in_fov_str = "YES" if camera.is_target_in_fov((target.x, target.y)) else "NO"
            info_right = (
                f"Cam Pos: ({camera.x:.0f}, {camera.y:.0f}) | Pan: {camera.pan:+.2f}° | "
                f"Tilt: {camera.tilt:+.2f}° | Target in FOV: {in_fov_str}"
            )
        else:
            info_right = f"Beacon: ({target.x:.1f}, {target.y:.1f})"

        cv2.putText(canvas, info_left, (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (220, 220, 220), 2, cv2.LINE_AA)
        cv2.putText(canvas, info_right, (950, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 220, 255), 2, cv2.LINE_AA)

        return canvas

    def render_camera_view(
        self,
        raw_sensor_view: np.ndarray,
        camera: VirtualCamera,
        target: Optional[BeaconTarget] = None,
    ) -> np.ndarray:
        """
        Enhance the 640 x 480 raw sensor view with optical alignment reticles,
        crosshairs, and status telemetry.

        Args:
            raw_sensor_view: 640 x 480 x 3 sensor frame.
            camera: VirtualCamera instance.
            target: Optional BeaconTarget for ground-truth visibility annotation.

        Returns:
            np.ndarray: 640 x 480 x 3 annotated camera view.
        """
        frame = raw_sensor_view.copy()
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2  # (320, 240) = optical boresight

        # 1. Optical receiver alignment reticles
        reticle_color = (0, 180, 80)
        # Concentric circles: 50 px, 100 px, 150 px radius
        for r in (50, 100, 150):
            cv2.circle(frame, (cx, cy), r, (35, 75, 45), thickness=1, lineType=cv2.LINE_AA)

        # Center crosshair at optical boresight (320, 240)
        cv2.line(frame, (cx - 25, cy), (cx + 25, cy), reticle_color, 1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - 25), (cx, cy + 25), reticle_color, 1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 4, reticle_color, 1, cv2.LINE_AA)

        # 2. Check beacon visibility and annotate
        target_in_fov = False
        sensor_u, sensor_v = 0.0, 0.0
        error_pixels = 0.0

        if target is not None:
            target_in_fov = camera.is_target_in_fov((target.x, target.y))
            if target_in_fov:
                sensor_u, sensor_v = camera.target_sensor_coordinates((target.x, target.y))
                # Boresight alignment error in pixels
                du = sensor_u - cx
                dv = sensor_v - cy
                error_pixels = math.hypot(du, dv)

                # Draw green tracking reticle around beacon spot on sensor
                u_int, v_int = int(round(sensor_u)), int(round(sensor_v))
                cv2.rectangle(
                    frame,
                    (u_int - 12, v_int - 12),
                    (u_int + 12, v_int + 12),
                    (0, 255, 100),
                    1,
                    cv2.LINE_AA,
                )
                # Dotted line connecting beacon to boresight center
                cv2.line(frame, (cx, cy), (u_int, v_int), (0, 200, 255), 1, cv2.LINE_AA)

        # 3. Top HUD overlay on camera view
        cv2.rectangle(frame, (0, 0), (w, 36), (12, 12, 18), -1)
        cv2.line(frame, (0, 36), (w, 36), (0, 160, 240), 1)

        hud_title = f"AI-VISTA SENSOR | {w}x{h} | FOV: {camera.h_fov:.1f}°x{camera.v_fov:.1f}°"
        hud_angles = f"Pan: {camera.pan:+.2f}° | Tilt: {camera.tilt:+.2f}°"
        cv2.putText(frame, hud_title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(frame, hud_angles, (w - 220, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)

        # 4. Bottom status banner
        cv2.rectangle(frame, (0, h - 34), (w, h), (12, 12, 18), -1)
        cv2.line(frame, (0, h - 34), (w, h - 34), (60, 60, 80), 1)

        if target_in_fov:
            status_text = f"LOCK STATUS: BEACON IN FOV | Pos: ({sensor_u:.1f}, {sensor_v:.1f}) | Error: {error_pixels:.1f} px"
            status_color = (0, 255, 120)
        else:
            status_text = "LOCK STATUS: SEARCHING (BEACON OUTSIDE FOV) | Use W/A/S/D to move, Q/E pan, Z/X tilt"
            status_color = (0, 165, 255)

        cv2.putText(frame, status_text, (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 1, cv2.LINE_AA)

        return frame

    def show(
        self,
        world_canvas: np.ndarray,
        camera_view: Optional[np.ndarray] = None,
        wait_ms: int = 1,
    ) -> int:
        """
        Display the world canvas and optional camera sensor view.

        Returns:
            int: Keycode returned by cv2.waitKey().
        """
        # World window display (scaled down for desktop screen viewing)
        if self.display_size is not None:
            world_display = cv2.resize(world_canvas, self.display_size, interpolation=cv2.INTER_AREA)
        else:
            world_display = world_canvas

        cv2.imshow(self.world_window_name, world_display)

        if camera_view is not None:
            cv2.imshow(self.camera_window_name, camera_view)

        return cv2.waitKey(wait_ms) & 0xFF

    def close(self) -> None:
        """Close all display windows."""
        cv2.destroyAllWindows()
