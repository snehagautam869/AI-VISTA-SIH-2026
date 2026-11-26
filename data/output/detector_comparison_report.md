# AI-VISTA: Baseline vs YOLO Detector Comparison Report

Generated: 2026-09-13T03:51:55.513566+00:00
Scenario: mode=circular, frames=15, hfov=4.0, vfov=3.0

## Baseline (BaselineCVDetector) -- MEASURED
- Detection rate (locked frames): 0.0%
- Target loss rate: 100.0%
- Avg tracking error: N/A
- RMSE tracking error: N/A
- Max tracking error: N/A
- Acquisition time: N/A
- Re-acquisition time (avg): N/A
- Target loss events: 0
- Average FPS (pipeline only): 3710.1979
- Average frame latency: 0.2695 ms

## YOLO (YOLODetector)
**NOT EVALUATED** -- YOLO weights/dependency were unavailable in this environment, so no YOLO numbers are reported (none were fabricated).

Reason: YOLO detector unavailable -- no usable weights/dependency found. Tried: models/yolov8n.onnx (not found); models/yolov8n.pt (not found). Place a lightweight CPU model at 'models/yolov8n.onnx' (exported from yolov8n.pt via `yolo export model=yolov8n.pt format=onnx opset=12`) or 'models/yolov8n.pt' (requires `pip install ultralytics`), or pass --yolo-weights <path>. Falling back to --detector baseline.

## Notes
- Both passes reuse the identical, unmodified Step 7B/Step 8 pipeline wiring (VirtualEnvironment -> VirtualCamera -> Detector -> KalmanTracker -> ServoController), swapping ONLY the detector stage.
- Ground truth is used exclusively by the evaluation layer to score already-produced tracker output; it is never fed into detection, tracking, or control.