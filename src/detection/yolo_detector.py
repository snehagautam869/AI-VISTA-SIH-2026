"""
AI-VISTA: Optional YOLO Beacon Detector Adapter
Problem Statement: SIH26169 (Smart India Hackathon 2026)

OPTIONAL, ADDITIVE detector branch on top of the stable, protected
baseline. This module does NOT modify BaselineBeaconDetector, BaseDetector,
DetectionResult, KalmanTracker, PIDController, ServoController, or
VirtualCamera in any way -- it only implements a second, drop-in
`BaseDetector` subclass that speaks the exact same contract.

CRITICAL ARCHITECTURE CONTRACT (identical to BaselineBeaconDetector):
  - Accepts ONLY a 2D/3D sensor image (e.g. 640 x 480).
  - Has NO access to ground-truth beacon world coordinates.
  - Has NO access to camera position, pan, or tilt state.
  - Operates strictly by inspecting image pixel values.
  - Returns a standard `DetectionResult` -- nothing more, nothing less --
    so it plugs directly into the EXISTING `KalmanTracker.step()` and
    `ServoController.compute()` without either of those modules changing
    by a single line.

WEIGHTS FILE (must be supplied locally -- never fetched at runtime):
  This adapter never downloads anything. It looks for a local weights
  file and, if it is missing or a required dependency is not installed,
  it reports itself as unavailable and lets the caller fall back to the
  baseline detector (see `src/detection/detector_factory.py`).

  Recommended lightweight, CPU-friendly model: YOLOv8n ("nano", ~3.2M
  parameters), which is small enough to run in real time on a normal
  student laptop with no GPU.

  Two interchangeable backends are supported, in this preference order:

    1) OpenCV DNN + ONNX  (no torch / ultralytics install required)
       Expected file : models/yolov8n.onnx
       How to obtain :
           pip install ultralytics
           yolo export model=yolov8n.pt format=onnx opset=12
           # copy the exported yolov8n.onnx to AI-VISTA/models/yolov8n.onnx
       This is the backend used in this project's own sandbox test/CI
       runs, since it needs only `opencv-python` (already a required
       dependency) and no `torch`.

    2) Ultralytics + PyTorch (.pt)
       Expected file : models/yolov8n.pt
       How to obtain :
           pip install ultralytics
           python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
           # copy the downloaded yolov8n.pt to AI-VISTA/models/yolov8n.pt
       Used automatically instead of the ONNX backend if `ultralytics`
       is importable AND a .pt weights file is found.

  If neither backend/weights combination is available, `is_available`
  is False and `_detect_impl()` ALWAYS returns a safe "not detected"
  `DetectionResult` (never raises), so `--detector yolo` can gracefully
  fall back to `--detector baseline` (see detector_factory.py / main.py).

HONEST LIMITATION (disclosed, not hidden): the synthetic beacon in this
simulator is a small bright square with no COCO-style object semantics.
A stock COCO-pretrained YOLOv8n has not been trained to recognize it as
a class, so out of the box it may detect zero objects on most frames.
This adapter is therefore intentionally class-agnostic: it accepts the
single highest-confidence detection from the model regardless of its
COCO class id, on the theory that in this single-target simulated scene
any confident detection is the most likely beacon candidate. For a
fielded system, the correct fix is to fine-tune/train YOLO on frames
captured from this simulator (or a custom small detector head) rather
than rely on a COCO-pretrained network -- this adapter does not
pretend otherwise, and the Step-16 comparison report reports whatever
is actually measured, including near-zero YOLO detection rates if the
supplied weights are stock COCO weights.
"""

from typing import Any, Optional, Tuple
import os

import numpy as np

from src.detection.base_detector import BaseDetector
from src.detection.detection_result import DetectionResult


DEFAULT_ONNX_WEIGHTS = os.path.join("models", "yolov8n.onnx")
DEFAULT_PT_WEIGHTS = os.path.join("models", "yolov8n.pt")

# YOLOv8-style ONNX export input size (must match how the .onnx was
# exported; 640x640 is the ultralytics default for yolov8n).
DEFAULT_INPUT_SIZE = 640


class _OpenCVDnnBackend:
    """
    Loads a YOLO model exported to ONNX and runs inference via OpenCV's
    DNN module. Requires only `opencv-python` (already a project
    dependency) -- no torch / ultralytics install needed.
    """

    def __init__(self, weights_path: str, input_size: int = DEFAULT_INPUT_SIZE):
        import cv2  # local import: keep cv2 optional-path isolated

        self._cv2 = cv2
        self.weights_path = weights_path
        self.input_size = int(input_size)
        self.net = cv2.dnn.readNetFromONNX(weights_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def predict(self, image: np.ndarray):
        """
        Run one YOLOv8-ONNX forward pass.

        Returns a list of (x1, y1, x2, y2, confidence) tuples in the
        ORIGINAL image's pixel coordinates (already rescaled back from
        the model's letterboxed input size, class-agnostic).
        """
        cv2 = self._cv2
        h0, w0 = image.shape[:2]

        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )
        self.net.setInput(blob)
        raw = self.net.forward()

        # Standard ultralytics YOLOv8 ONNX export output shape:
        # (1, 4 + num_classes, num_boxes) -- transpose to (num_boxes, 4+num_classes).
        preds = np.squeeze(raw)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes = []
        if preds.size == 0:
            return boxes

        scale_x = w0 / float(self.input_size)
        scale_y = h0 / float(self.input_size)

        for row in preds:
            cx, cy, w, h = row[0], row[1], row[2], row[3]
            class_scores = row[4:]
            if class_scores.size == 0:
                continue
            conf = float(np.max(class_scores))
            if conf <= 0.0:
                continue

            x1 = (cx - w / 2.0) * scale_x
            y1 = (cy - h / 2.0) * scale_y
            x2 = (cx + w / 2.0) * scale_x
            y2 = (cy + h / 2.0) * scale_y
            boxes.append((float(x1), float(y1), float(x2), float(y2), conf))

        return boxes


class _UltralyticsBackend:
    """Loads a YOLO model via the `ultralytics` package (.pt weights)."""

    def __init__(self, weights_path: str):
        from ultralytics import YOLO  # local import: optional dependency

        self.model = YOLO(weights_path)

    def predict(self, image: np.ndarray):
        results = self.model.predict(source=image, verbose=False)
        boxes = []
        if not results:
            return boxes
        result = results[0]
        if result.boxes is None:
            return boxes
        for box in result.boxes:
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            conf = float(box.conf[0].item())
            boxes.append((x1, y1, x2, y2, conf))
        return boxes


class YOLODetector(BaseDetector):
    """
    Optional YOLO-based beacon detector. Implements the exact same
    `BaseDetector` contract as `BaselineBeaconDetector`, so it is a
    drop-in replacement wherever a detector is consumed (KalmanTracker,
    ServoController, the Step 8/9 evaluation harnesses, etc.).
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        conf_threshold: float = 0.25,
        input_size: int = DEFAULT_INPUT_SIZE,
        model_backend: Optional[Any] = None,
        name: str = "YOLODetector",
    ):
        """
        Args:
            weights_path: Path to a local YOLO weights file (.onnx or
                .pt). If None, tries the default locations
                `models/yolov8n.onnx` then `models/yolov8n.pt`.
            conf_threshold: Minimum confidence to accept a detection.
            input_size: Square input resolution used by the ONNX
                backend (must match how the model was exported).
            model_backend: Dependency-injection hook for tests -- an
                object exposing `.predict(image) -> list[(x1,y1,x2,y2,conf)]`.
                When supplied, no file/dependency probing happens at
                all and `is_available` is forced True. Production code
                should leave this as None.
            name: Diagnostic detector label.
        """
        super().__init__(name=name)
        self.conf_threshold = float(conf_threshold)
        self.input_size = int(input_size)
        self.unavailable_reason: Optional[str] = None
        self._backend = None
        self.weights_path: Optional[str] = weights_path
        self.backend_kind: Optional[str] = None

        if model_backend is not None:
            # Test / dependency-injection path: skip all file & import probing.
            self._backend = model_backend
            self.backend_kind = "injected"
            self.weights_path = weights_path or "<injected-backend>"
            return

        resolved_path, backend_kind, error = self._resolve_backend(weights_path)
        if error is not None:
            self.unavailable_reason = error
            return

        self.weights_path = resolved_path
        self.backend_kind = backend_kind
        try:
            if backend_kind == "opencv_dnn_onnx":
                self._backend = _OpenCVDnnBackend(resolved_path, input_size=self.input_size)
            elif backend_kind == "ultralytics_pt":
                self._backend = _UltralyticsBackend(resolved_path)
        except Exception as exc:  # pragma: no cover - depends on local env
            self._backend = None
            self.unavailable_reason = (
                f"Failed to initialize YOLO backend '{backend_kind}' from "
                f"'{resolved_path}': {exc!r}"
            )

    # ------------------------------------------------------------------
    # Backend / weights resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_backend(
        weights_path: Optional[str],
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        Decide which backend to use and whether it is actually usable
        right now, WITHOUT raising. Returns (path, backend_kind, error).
        Exactly one of (backend_kind, error) will be non-None.
        """
        candidates = []
        if weights_path is not None:
            if weights_path.lower().endswith(".onnx"):
                candidates.append((weights_path, "opencv_dnn_onnx"))
            elif weights_path.lower().endswith(".pt"):
                candidates.append((weights_path, "ultralytics_pt"))
            else:
                return (
                    None,
                    None,
                    f"Unsupported YOLO weights extension for '{weights_path}' "
                    "(expected .onnx or .pt).",
                )
        else:
            candidates.append((DEFAULT_ONNX_WEIGHTS, "opencv_dnn_onnx"))
            candidates.append((DEFAULT_PT_WEIGHTS, "ultralytics_pt"))

        missing = []
        for path, kind in candidates:
            if not os.path.isfile(path):
                missing.append(f"{path} (not found)")
                continue

            if kind == "opencv_dnn_onnx":
                try:
                    import cv2  # noqa: F401
                except ImportError:
                    missing.append(f"{path} (opencv-python not importable)")
                    continue
                return path, kind, None

            if kind == "ultralytics_pt":
                try:
                    import ultralytics  # noqa: F401
                except ImportError:
                    missing.append(
                        f"{path} (found, but the 'ultralytics' package is "
                        "not installed -- run: pip install ultralytics)"
                    )
                    continue
                return path, kind, None

        reason = (
            "YOLO detector unavailable -- no usable weights/dependency found. "
            "Tried: " + "; ".join(missing) + ". "
            f"Place a lightweight CPU model at '{DEFAULT_ONNX_WEIGHTS}' "
            "(exported from yolov8n.pt via `yolo export model=yolov8n.pt "
            "format=onnx opset=12`) or '{}' (requires `pip install "
            "ultralytics`), or pass --yolo-weights <path>. "
            "Falling back to --detector baseline.".format(DEFAULT_PT_WEIGHTS)
        )
        return None, None, reason

    @property
    def is_available(self) -> bool:
        """True if a working YOLO backend was loaded successfully."""
        return self._backend is not None

    # ------------------------------------------------------------------
    # BaseDetector contract
    # ------------------------------------------------------------------

    def _detect_impl(self, image: np.ndarray) -> DetectionResult:
        if not self.is_available:
            return DetectionResult(
                detected=False,
                confidence=0.0,
                metadata={
                    "error": "yolo_unavailable",
                    "reason": self.unavailable_reason
                    or "YOLO backend not initialized.",
                },
            )

        try:
            raw_boxes = self._backend.predict(image)
        except Exception as exc:  # pragma: no cover - defensive, never crash the loop
            return DetectionResult(
                detected=False,
                confidence=0.0,
                metadata={"error": "yolo_inference_failed", "reason": repr(exc)},
            )

        if not raw_boxes:
            return DetectionResult(
                detected=False,
                confidence=0.0,
                metadata={
                    "reason": "YOLO produced no candidate boxes above 0 confidence.",
                    "backend": self.backend_kind,
                },
            )

        h, w = image.shape[:2]
        best = max(raw_boxes, key=lambda b: b[4])
        x1, y1, x2, y2, conf = best

        if conf < self.conf_threshold:
            return DetectionResult(
                detected=False,
                confidence=float(conf),
                metadata={
                    "reason": "Best YOLO detection below confidence threshold.",
                    "conf_threshold": self.conf_threshold,
                    "backend": self.backend_kind,
                },
            )

        # Clamp to sensor bounds -- YOLO boxes can slightly overshoot at edges.
        x1c = float(max(0.0, min(w - 1.0, x1)))
        x2c = float(max(0.0, min(w - 1.0, x2)))
        y1c = float(max(0.0, min(h - 1.0, y1)))
        y2c = float(max(0.0, min(h - 1.0, y2)))

        cx = (x1c + x2c) / 2.0
        cy = (y1c + y2c) / 2.0

        return DetectionResult(
            detected=True,
            center_x=cx,
            center_y=cy,
            bbox=(int(x1c), int(y1c), int(x2c), int(y2c)),
            confidence=float(conf),
            metadata={
                "backend": self.backend_kind,
                "num_candidate_boxes": len(raw_boxes),
                "weights_path": self.weights_path,
            },
        )

    def __repr__(self) -> str:
        status = "available" if self.is_available else "UNAVAILABLE"
        return (
            f"YOLODetector(name='{self.name}', backend={self.backend_kind!r}, "
            f"weights={self.weights_path!r}, status={status})"
        )
