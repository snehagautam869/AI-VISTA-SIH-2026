# AI-VISTA: AI-Based Virtual Camera Tracking System for Coarse Alignment of Mobile FSOC Terminals

**Smart India Hackathon (SIH) 2026**  
**Problem Statement ID:** SIH26169  
**Domain:** Free Space Optical Communication (FSOC) / AI & Computer Vision / Autonomous Pointing, Acquisition, and Tracking (PAT)

---

## 1. Problem Statement

Free Space Optical Communication (FSOC) is a high-bandwidth, license-free, and secure optical wireless communication technology. Operating across line-of-sight laser beams, FSOC terminals require extreme pointing precision due to narrow beam divergences (often in the order of milliradians or micro-radians).

When optical communication terminals are deployed on dynamic mobile platforms (such as Unmanned Aerial Vehicles (UAVs), high-altitude platforms, aircraft, naval vessels, or moving ground vehicles), continuous angular misalignment occurs due to platform motion, mechanical vibrations, wind buffeting, and atmospheric turbulence.

Before establishing an optical link with fine tracking and fiber coupling, the terminals must perform **Coarse Alignment**:
1. Detecting an incoming optical beacon across an uncertain spatial sector.
2. Continuously tracking the beacon despite sensor noise and environmental degradation.
3. Actuating a virtual camera / gimbal to center the beacon within the receiver's boresight.

Because real-world physical FSOC testing on mobile terminals is resource-intensive and difficult to replicate under controlled settings, the goal of this problem statement is to develop **AI-VISTA**: a software-based virtual camera tracking system that simulates the optical environment, beacon motion, platform disturbances, and closed-loop visual tracking for coarse alignment.

---

## 2. Project Objectives

The core objectives of AI-VISTA are:
* **High-Fidelity Virtual Simulation:** Model a scalable $2000 \times 2000$ pixel coordinate space representing the broad angular search sector with dynamic beacon motion (linear, circular, figure-8, and pseudo-random drift).
* **Virtual PTZ Camera Dynamics:** Implement a movable $640 \times 480$ pixel sensor window with a constrained $4^\circ \times 3^\circ$ Field of View (FOV) and realistic angular pan/tilt rate limitations ($5^\circ/\text{s}$).
* **Realistic Optical & Channel Disturbances:** Emulate real-world channel challenges, including photodetector sensor noise (Gaussian, Poisson, salt-and-pepper), mechanical platform jitter (up to $\pm 20\text{ pixels/frame}$), and atmospheric visibility degradation (clear, haze, fog, rain, low light).
* **Autonomous Beacon Detection:** Identify optical beacon spots rapidly without reliance on pre-annotated static datasets, using adaptive thresholding, morphological extraction, and computer vision / AI filtering.
* **Continuous State Estimation & Tracking:** Estimate beacon trajectory, smooth velocity vectors, and maintain target lock through intermittent dropouts or high-noise frames using Kalman filtering and visual tracking.
* **Closed-Loop Visual Servoing:** Compute boresight tracking errors and generate real-time pan/tilt repositioning commands to align the virtual camera center with the target.
* **Dual Ingestion & SIH Benchmark Validation:** Support both real-time procedural simulation and external pre-recorded `.mp4` video files (30 FPS) for official SIH evaluation.
* **Comprehensive Telemetry & Logging:** Automatically record tracking error, acquisition time, re-acquisition latency, frame rates, and export structured CSV/JSON logs.

---

## 3. Mandatory SIH System Requirements & Parameters

| Parameter / Requirement | Specification / Value | Description |
| :--- | :--- | :--- |
| **Virtual Screen / Space** | $2000 \times 2000\text{ pixels}$ | Extended coordinate space representing wide-area angular search sector |
| **Virtual Camera Resolution** | $640 \times 480\text{ pixels}$ | Focal plane detector resolution of the coarse receiver terminal |
| **Camera Field of View (FOV)** | $4^\circ \times 3^\circ$ | Angular observation cone of the coarse alignment camera |
| **Camera Update Rate** | $\ge 30\text{ Hz}$ | Frame generation rate of the virtual sensor |
| **Processing Speed Target** | $\ge 20\text{ FPS}$ | Real-time AI/CV inference and tracking pipeline throughput |
| **Target Count & Geometry** | 1 target mandatory, $10 \times 10\text{ pixels}$ | Optical beacon emitter spot |
| **Target Motion Profiles** | Straight line, circular, figure-8, and random | Realistic platform trajectories and unpredictable drifts |
| **Platform Motion** | Linear mandatory (rotational/accelerated optional) | Mobile carrier terminal movement |
| **Max Pan/Tilt Speed** | $5^\circ/\text{s}$ (default configurable) | Gimbal physical angular velocity limit |
| **Update Interval** | $\ge 20\text{ Hz}$ | Control loop update frequency |
| **Acquisition Time Target** | $\le 2.0\text{ seconds}$ | Time from beacon appearance in FOV to initial stable lock |
| **Re-acquisition Time Target**| $\le 1.0\text{ second}$ | Recovery time following signal occlusion or loss |
| **Tracking Error Target** | $\le 10\text{ pixels}$ (RMS) | Centroid spatial offset relative to sensor boresight |
| **Target Loss Rate** | $< 5\%$ | Dropout tolerance under extreme conditions |
| **Sensor Noise Models** | Salt-and-pepper, Gaussian, and Poisson | Emulating detector shot noise, thermal noise, and readout noise |
| **Camera Mechanical Jitter** | Up to $\pm 20\text{ pixels/frame}$ | Emulating platform vibration, motor harmonics, and wind gusts |
| **Atmospheric Disturbances** | Clear, haze, fog, rain, low light | Optical extinction, scattering, and illumination loss |
| **Input Support** | Live simulation + `.mp4` video (30 FPS) | SIH evaluation benchmark ingestion |
| **Performance Logging** | Automatic CSV / JSON logging | Full telemetry, error timestamps, latencies, and metrics |

---

## 4. High-Level Architecture

The system follows a modular, pipeline-driven architecture:

```
+-----------------------------------------------------------------------------------+
|                           1. Virtual Environment & Physics                        |
|   - 2000 x 2000 coordinate space                                                  |
|   - Beacon trajectory generator (Linear, Circular, Figure-8, Random)             |
|   - Mobile terminal platform kinematics                                           |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                        2. Disturbance & Optical Channel Engine                    |
|   - Atmospheric extinction & scattering (Clear, Haze, Fog, Rain, Low Light)      |
|   - Sensor noise models (Gaussian, Poisson, Salt-and-Pepper)                      |
|   - Mechanical platform jitter (high-frequency displacement up to +/-20 px)       |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+------------------------------------+    |
|   3b. Offline Video Ingestion      |    |
|   - Pre-recorded .mp4 (30 FPS)     |    |
|   - SIH benchmark frame extractor  |    |
+-----------------+------------------+    |
                  |                       v
                  |     +-----------------------------------------------------------+
                  |     |               3a. Virtual Camera Subsystem                |
                  |     |   - 640 x 480 viewport extraction (4° x 3° FOV)           |
                  |     |   - Gimbal pan/tilt actuation limits (<= 5°/s)            |
                  |     +-----------------------------+-----------------------------+
                  |                                   |
                  +-----------------+-----------------+
                                    |
                                    v (Sensor Frame Stream >= 30 Hz)
+-----------------------------------------------------------------------------------+
|                          4. Detection & Filtering Engine                          |
|   - Preprocessing: Adaptive background subtraction, bilateral/Gaussian filtering   |
|   - Detection: Dynamic thresholding, contour extraction, sub-pixel centroiding    |
|   - False-positive rejection based on optical beacon geometry                     |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v (Candidate Beacon Centroid)
+-----------------------------------------------------------------------------------+
|                     5. Continuous Tracking & State Estimation                     |
|   - Kalman Filter (Constant Velocity / Constant Acceleration models)              |
|   - State propagation, measurement update, and covariance estimation              |
|   - Target loss detection and occlusion handling (re-acquisition logic)           |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v (Filtered Beacon State & Boresight Error)
+-----------------------------------------------------------------------------------+
|                         6. Closed-Loop Camera Control (PTZ)                       |
|   - Proportional-Integral-Derivative (PID) visual servo controller                |
|   - Pan/Tilt angular rate commands constrained to physical limits (<= 5°/s)       |
|   - Feedback actuation loop to maintain target within <= 10 px of boresight       |
+-----------------------------------------+-----------------------------------------+
                                          |
             +----------------------------+----------------------------+
             |                                                         |
             v                                                         v
+-----------------------------------------+   +-----------------------------------------+
|          7. Real-Time Dashboard         |   |       8. Automated Telemetry Logger     |
| - Live 640x480 camera display           |   | - Per-frame timestamped tracking error  |
| - Global 2000x2000 situational view     |   | - Acquisition and re-acquisition logs   |
| - Boresight error & latency HUD         |   | - Target loss count & FPS statistics    |
| - Interactive disturbance controls      |   | - Export to CSV / JSON benchmark reports|
+-----------------------------------------+   +-----------------------------------------+
```

---

## 5. Development Phases & Current Implementation Status

AI-VISTA was built systematically through progressive phases. This is the
**stable, non-YOLO baseline release** — all phases below use classical
computer vision (thresholding / contour / centroid detection), not deep
learning.

| Phase | Scope | Status |
| :--- | :--- | :--- |
| 1 | Project setup, core architecture, dependency spec | **Done** |
| 2 | Virtual environment & beacon target simulation (2000x2000, 4 motion profiles) | **Done** |
| 3 | Virtual camera & gimbal kinematics (640x480, 4°x3° FOV, pan/tilt) | **Done** |
| 4 | Sensor noise & disturbances (Gaussian, Poisson, salt-and-pepper, brightness, contrast, blur) | **Done** |
| 5A | Baseline beacon detection engine (classical CV, no ML) | **Done** |
| 5B | Detection robustness evaluation (13 pinned cases, JSON+PNG report) | **Done** |
| 6 | Kalman tracking, lock acquisition/loss/re-acquisition | **Done** |
| 7A | PID visual servo controller | **Done** |
| 7B | Full closed-loop autonomous tracking (`--autotrack`) | **Done** |
| 8 | Performance telemetry (acquisition/re-acquisition/RMS error/FPS, JSON+CSV) | **Done** |
| 9A | Closed-loop robustness/disturbance evaluation across all motion profiles (`--evaluate-robustness`) | **Done** |
| 9B | Dedicated failure/recovery (injected occlusion / drop-out) evaluation harness | **Not yet implemented** — no module found in this codebase at time of this release. The underlying capability (missed-detection handling, lock loss, and re-acquisition) is exercised and covered by the Step 6/7B tests and by the Step 9A scenarios, but there is no separate Step 9B report generator yet. |
| Final experiment runner | A single command aggregating Step 8 + Step 9A (+ 9B) into one end-to-end experiment report | **Not yet implemented** — not found in this codebase at time of this release. Step 8 and Step 9A currently run as two separate commands (see Section 7). |
| Offline `.mp4` video ingestion | Pre-recorded video file input | **Not yet implemented** — this release only supports live procedural simulation as beacon/frame source. |
| Atmospheric disturbances (haze/fog/rain/low light) | Optical extinction/scattering models | **Not yet implemented** — the implemented disturbance layer (Step 4/9A) covers sensor noise, brightness, and contrast; atmospheric-specific models are not present in this codebase. |
| Interactive UI dashboard (Phase 10) | Live telemetry graphs, disturbance toggles | **Not yet implemented** — the live demo (Section 10) provides an OpenCV window + on-screen telemetry overlay and a judge-friendly console readout, but not a separate graphing dashboard. |

The items marked "Not yet implemented" are documented here rather than
silently omitted, per this release's requirement to report actual status
without fabrication. None of them were added in this baseline release —
this release intentionally limits itself to stabilizing and verifying what
was already built (see Section 12, "Baseline Release Scope").

---

## 6. Directory Structure

```
AI-VISTA/
│
├── src/                          # Core source code modules
│   ├── simulation/               # Virtual world, beacon dynamics, and platform kinematics
│   ├── detection/                # Optical spot extraction and candidate detection
│   ├── tracking/                 # Kalman filtering and continuous temporal tracking
│   ├── camera/                   # Virtual camera projection and PTZ gimbal models
│   ├── disturbances/             # Sensor noise, atmospheric attenuation, and jitter
│   ├── evaluation/               # Metrics computation, benchmarks, and logging
│   └── utils/                    # Geometry, math helpers, and coordinate transforms
│
├── app/                          # Application interface, dashboard, and visualization
├── configs/                      # Simulation, camera, and algorithm configuration YAMLs
├── tests/                        # Unit tests and component verification scripts
├── data/                         # Data storage
│   ├── input/                    # Pre-recorded .mp4 test videos and synthetic inputs
│   └── output/                   # Session logs, exported CSVs, and performance graphs
│
├── logs/                         # Runtime execution and diagnostic logs
├── notebooks/                    # Prototyping and experimental analysis notebooks
├── models/                       # Model weights and feature descriptors (if needed)
├── main.py                       # Project entrypoint
├── requirements.txt              # Project dependencies
└── README.md                     # Comprehensive project documentation
```

---

## 7. Getting Started

### Prerequisites
* Python 3.10 or higher
* Recommended: Virtual environment (`venv` or `conda`)

### Environment Setup
```bash
# Navigate to the project directory
cd AI-VISTA

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running the System
All commands below are run from the project root, with the virtual
environment activated, and have been verified against this release.

```bash
# Manual / keyboard-controlled simulation (default mode)
python main.py

# Manual mode with a specific beacon trajectory and custom FOV
python main.py --mode circular --hfov 4.0 --vfov 3.0

# Autonomous closed-loop demo (Step 7B) -- opens display windows
python main.py --autotrack

# Autonomous closed-loop demo, headless (no GUI windows; for servers/CI)
python main.py --autotrack --headless --max-frames 300 --mode figure8

# Step 8: performance telemetry evaluation -> JSON + CSV report
python main.py --evaluate --max-frames 300

# Step 9A: closed-loop robustness / disturbance evaluation -> JSON + CSV report
python main.py --evaluate-robustness
```

| Command flag | Purpose | Output |
| :--- | :--- | :--- |
| *(none)* | Manual keyboard-controlled simulation | Live display windows |
| `--autotrack` | Autonomous closed-loop tracking demo (Step 7B) | Live display windows + console telemetry |
| `--autotrack --headless` | Same as above, no GUI (CI/server-safe) | Console telemetry only |
| `--evaluate` | Step 8 performance telemetry harness | `data/output/step8_performance_report.json`, `data/output/step8_performance_log.csv` |
| `--evaluate-robustness` | Step 9A closed-loop robustness/disturbance suite | `data/output/step9_robustness_report.json`, `data/output/step9_robustness_results.csv` |
| `--mode {straight,circular,figure8,random}` | Select beacon motion profile | — |
| `--hfov`, `--vfov` | Override camera field of view (degrees) | — |
| `--max-frames N` | Stop after N frames (0 = continuous) | — |

Step 9B (dedicated failure/recovery evaluation) and a unified "final
experiment" command are **not implemented** in this release — see Section 5.

---

## 8. Current 2D Coarse-Alignment Model & Camera Semantics

### Optical Camera Model (Step 3 Implementation)
The virtual camera simulates the coarse alignment optical receiver terminal using a 2D planar angular search model:
* **Fixed Sensor Resolution:** $640 \times 480\text{ pixels}$ focal plane detector.
* **FOV-to-PPD Mapping:** The $4.0^\circ \times 3.0^\circ$ Field of View maps linearly to spatial density ($\frac{640}{4.0} = 160\text{ px/deg}$, $\frac{480}{3.0} = 160\text{ px/deg}$).
* **Planar Approximation:** No depth/range dimension is modeled (the $2000 \times 2000$ canvas directly represents the angular uncertainty plane).
* **Orthographic Window Extraction:** No 3D perspective distortion is applied; the camera extracts an affine sub-pixel window aligned with optical boresight.

### Camera Control Semantics
The simulation cleanly separates platform base movement from gimbal actuation:
* **`WASD` (Terminal Base Position):** Translates the mobile platform base position $(x, y)$ across the $2000 \times 2000$ world space.
* **`QE` (Gimbal Azimuth / Pan):** Rotates the gimbal azimuth angle ($\pm 45.0^\circ$ physical travel limit, rate limited to $\le 5.0^\circ/\text{s}$).
* **`ZX` (Gimbal Elevation / Tilt):** Rotates the gimbal elevation angle ($\pm 45.0^\circ$ physical travel limit, rate limited to $\le 5.0^\circ/\text{s}$).

---

## 9. Dependency Roadmap

To maintain clean architecture and prevent unnecessary bloat, libraries are introduced incrementally:
* **`numpy`** *(Active)*: Array computing, coordinate geometry, bounding box calculations.
* **`opencv-python`** *(Active)*: High-speed frame rendering, affine sensor extraction, live display windows.
* **`scipy`** *(Phase 5/6)*: Statistical signal filtering, optimization routines, and Kalman state estimation.
* **`matplotlib`** *(Phase 9/10)*: Offline trajectory plots, RMS error convergence curves, and benchmark reports.
* **`pyyaml`** *(Phase 4+)*: Structured configuration loading for environmental presets, disturbances, and test suites.

---

## 10. Judge-Friendly Live Demo Telemetry

Both the display-mode and headless autonomous demo (`--autotrack`) print
the following per-frame telemetry, sourced only from data the pipeline
itself produces (the "in-FOV" field is the only judge-facing value that
additionally cross-checks against ground truth, purely for display — it is
never fed back into the detector/tracker/servo pipeline):

* **Detection** (YES/NO) and **Confidence** (0.0-1.0, from the detector)
* **Tracking status** (LOCKED / SEARCHING)
* **Pan** and **Tilt** (current gimbal angles, degrees)
* **Tracking error** (pixels from boresight; N/A while unlocked)
* **FPS** (measured, updated every 15 frames)
* **Target in FOV** (YES/NO)
* **Trajectory** (active motion profile: straight / circular / figure8 / random)

Example console line (headless mode):
```
Frame: 00030 | FPS: 25.9 | Detect: YES (Conf: 0.95) | Track: LOCKED    | Pan: +2.07 deg | Tilt: +0.84 deg | Error:  28.7px | InFOV: YES | Traj: FIGURE8
```

Disturbance/recovery status is shown by the Step 9A evaluation report
(per-scenario `disturbance_type`, `num_target_loss_events`, and
`reacquisition_time_s` fields), not on the live demo overlay itself, since
the live `--autotrack` demo does not inject disturbances.

---

## 11. Actual Measured Results (This Release)

These are real, freshly measured values captured during finalization of
this baseline release, using the exact commands in Section 7. They are
**not** placeholders or estimates.

### Test Suite
* **150 test cases collected, 150 passed, 0 failed.**
* Note: earlier project notes referenced "177 tests" — that number does not
  match this codebase's actual current test count. 150 is the real,
  verified count (144 test functions plus 6 additional cases from two
  `@pytest.mark.parametrize` tests run across all 4 motion profiles). This
  is reported as-is rather than adjusted to match the expected figure.

### Step 8: Performance Telemetry (`--evaluate --max-frames 300`, circular motion)
| Metric | Value |
| :--- | :--- |
| Total frames | 300 |
| Average tracking error | 18.10 px |
| RMS tracking error | 23.38 px |
| Max tracking error | 56.56 px |
| Acquisition time | 0.83 s |
| Target loss rate | 8.0% |
| Lock retention rate | 92.0% |
| Target loss events | 0 |

Full report: `data/output/step8_performance_report.json`, per-frame log:
`data/output/step8_performance_log.csv`.

*Note on FPS:* the headless harness does not throttle to real time (no
per-frame `sleep`/vsync), so its reported `average_fps` reflects raw
Python/OpenCV processing throughput on this machine, not a real-time
display frame rate. The display-mode `--autotrack` demo, which is paced by
the render loop, measured 20-55 FPS in verification runs here, consistent
with the SIH processing-speed target of &ge;20 FPS.

### Step 9A: Closed-Loop Robustness / Disturbance Evaluation (`--evaluate-robustness`)
| Metric | Value |
| :--- | :--- |
| Total scenarios | 9 |
| Operational scenarios | 9 / 9 |
| Scenarios that ever acquired lock | 9 / 9 |
| Scenarios that never acquired lock | 0 |

Scenarios cover the clean baseline plus Gaussian, salt-and-pepper, and
Poisson sensor noise, and brightness/contrast disturbances, against the
mandatory motion profiles. Full per-scenario report:
`data/output/step9_robustness_report.json`, results table:
`data/output/step9_robustness_results.csv`.

### Step 5B: Detection Robustness (pre-existing, re-verified by the test suite)
13 pinned clean/geometry/noise/brightness/contrast/blur/negative cases;
report artifacts: `data/output/step5b_detection_robustness.json` /
`.png`.

---

## 12. Baseline Release Scope

This is the **AI-VISTA-STABLE-NON-YOLO** baseline release: the classical
computer-vision pipeline (`BaselineBeaconDetector`, no deep learning) is
frozen here as a protected reference point before any YOLO-based detector
work begins in a separate copy of the project. Per that goal, this release
intentionally:

* Does **not** add YOLO or any deep-learning detector.
* Does **not** redesign the pipeline architecture (Section 4 is unchanged).
* Does **not** rewrite or restart any already-completed module.
* Does **not** remove or weaken any existing test.
* Does **not** introduce new third-party dependencies (`requirements.txt`
  is unchanged).

The only changes made to reach this stable state were: verifying and
re-running the full test suite and both existing evaluation harnesses,
adding a CLI entry point for the already-implemented Step 9A evaluation
(`--evaluate-robustness`), adding judge-facing telemetry fields (Confidence,
In-FOV, Trajectory) to the existing console/overlay output using data the
pipeline already computes, and this README update.

## 13. Limitations

* **Step 9B (dedicated failure/recovery harness) and a unified "final
  experiment" runner are not implemented** in this codebase (see Section 5).
* **No offline `.mp4` video ingestion** — only live procedural simulation.
* **No atmospheric disturbance models** (haze/fog/rain/low light) — only
  sensor noise, brightness, and contrast disturbances are implemented.
* **No interactive graphing dashboard** — telemetry is shown via the
  OpenCV display overlay and console output, not a separate live-graph UI.
* **2D planar approximation only** — no 3D perspective/depth modeling
  (documented in Section 8).
* The bundled `.venv` in the project folder was created on Windows and is
  not portable to other operating systems; recreate it per Section 7 on
  each new machine.

---

## 14. Optional YOLO Upgrade Path (Additive, On Top Of The Stable Baseline)

This release adds an **optional** second detector branch on top of the
frozen `AI-VISTA-STABLE-NON-YOLO` baseline described in Section 12. Nothing
in Sections 1-13 above was rewritten to add this — `BaselineBeaconDetector`,
`KalmanTracker`, `PIDController`, `ServoController`, `VirtualCamera`, the
simulation stack, and the Step 8/9A evaluation code are byte-for-byte the
same tracking/control logic; only a second, swappable detector and a
selection layer were added around them.

### 14.1 What was added
| File | Purpose |
| :--- | :--- |
| `src/detection/yolo_detector.py` | `YOLODetector(BaseDetector)` — optional YOLO adapter. Same `detect(image) -> DetectionResult` contract as the baseline detector. |
| `src/detection/detector_factory.py` | `create_detector("baseline"\|"yolo", ...)` — single selection point with graceful, non-fatal fallback to baseline. |
| `src/evaluation/comparison_report.py` | Runs the *same* Step 8 telemetry harness once per detector and writes an honest baseline-vs-YOLO report. |
| `main.py` (extended, not rewritten) | New flags: `--detector {baseline,yolo}` (default `baseline`), `--yolo-weights`, `--yolo-conf`, `--compare-detectors`. |
| `src/evaluation/telemetry.py` (extended, not rewritten) | `run_step8_evaluation(...)` gained optional `detector_kind` / `yolo_weights` / `yolo_conf` parameters, defaulting to the exact original baseline-only behavior. |
| `tests/test_yolo_branch.py` | New tests for the branch above (see 14.4). |

`KalmanTracker` and `ServoController` were **not** touched, duplicated, or
subclassed — `YOLODetector.detect()` produces the identical `DetectionResult`
shape the baseline detector does, so it feeds the existing tracker/servo
loop with zero code changes downstream of detection.

### 14.2 How detector selection works
```
--detector baseline   (default)  -> BaselineBeaconDetector, always available
--detector yolo                  -> YOLODetector, IF weights + a backend are found
```
If `--detector yolo` is requested but no usable weights/backend are found,
`detector_factory.create_detector()` prints a clear message and
**silently substitutes `BaselineBeaconDetector`** so the run still
completes — it never raises and never leaves the camera undriven. The
live telemetry line always reports the detector that is *actually*
running (`Detector: BASELINE` in that case), not the one requested.

### 14.3 Getting a real YOLO backend running (optional)
No weights are bundled (none were downloaded — this sandbox/environment
has no network access), so out of the box `--detector yolo` will fall
back to baseline, by design. To actually exercise YOLO on a machine with
internet access:
```bash
pip install ultralytics

# Option A (recommended, CPU-only, no torch dependency at inference time):
yolo export model=yolov8n.pt format=onnx opset=12
# copy the resulting yolov8n.onnx to:
#   AI-VISTA/models/yolov8n.onnx

# Option B (requires ultralytics + torch installed at runtime):
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
# copy the downloaded yolov8n.pt to:
#   AI-VISTA/models/yolov8n.pt
```
Then run `python main.py --autotrack --detector yolo` (or pass
`--yolo-weights <path>` to use a different location/model). YOLOv8n
("nano") was chosen because it is small enough (~3.2M parameters) to run
in real time on a CPU-only student laptop, per the SIH lightweight-model
requirement.

**Honest limitation, stated up front:** the beacon in this simulator is a
synthetic bright square with no COCO-style semantic class. A stock
COCO-pretrained YOLOv8n was not trained to recognize it, so out of the box
it may detect it rarely or not at all — the adapter is intentionally
class-agnostic (it accepts the single highest-confidence box on the frame,
regardless of predicted class) to give it the best realistic chance, but a
fielded system would fine-tune YOLO on frames captured from this simulator
instead of relying on COCO weights. This limitation is reported, not hidden.

### 14.4 New tests (`tests/test_yolo_branch.py`)
48 new tests, none duplicating the existing suite, covering:
* `BaseDetector` interface compatibility of `YOLODetector`
* YOLO adapter conversion logic (bbox/centroid/confidence, multi-box
  best-of selection, out-of-bounds clamping, backend-exception safety) —
  exercised via an injected fake backend, so no real weights are required
  to test the adapter logic itself
* Graceful fallback when weights/dependency are unavailable
* `detector_factory.create_detector()` (default, explicit, fallback,
  invalid-kind rejection, case-insensitivity)
* Integration: YOLO detections driving the **existing, unmodified**
  `KalmanTracker` (lock acquisition, missed-detection handling)
* Integration: tracked YOLO positions driving the **existing, unmodified**
  `ServoController` (correct pan/tilt sign, safe zero-command when
  unlocked)
* CLI: `--detector`, `--yolo-weights`, `--yolo-conf`, `--compare-detectors`
  wiring, including real subprocess runs of `main.py --autotrack` for both
  detector choices and `--compare-detectors`
* A lightweight baseline-regression guard scoped to the additive changes
  (the authoritative baseline regression suite remains
  `test_detection.py` / `test_tracking.py` / `test_control.py` /
  `test_autotrack.py` / `test_telemetry.py`, entirely unmodified)
* Comparison report generation, including an explicit guard that the
  report never mislabels a silent baseline-fallback as "YOLO" results

### 14.5 Test suite total
```
150 original baseline tests  +  48 new YOLO-branch tests  =  198 total
198 collected, 198 passed, 0 failed, 0 skipped
```
(No real `pytest` package could be installed in the environment this was
built/verified in — no network access was available. A small,
project-local, pytest-API-compatible test runner
(`tools/run_tests.py` + a `pytest` shim) was used instead to actually
execute every test in both suites; it is not part of the shipped product
and can be deleted once a real `pytest` is available in your environment
— at that point the exact same test files run unmodified under real
`pytest`.)

### 14.6 Measured comparison results (`--compare-detectors --mode circular --max-frames 300`)
| Metric | Baseline (measured) | YOLO |
| :--- | :--- | :--- |
| Lock retention rate | 92.0% | **NOT EVALUATED** |
| Target loss rate | 8.0% | **NOT EVALUATED** |
| Avg tracking error | 18.10 px | **NOT EVALUATED** |
| RMSE tracking error | 23.38 px | **NOT EVALUATED** |
| Acquisition time | 0.83 s | **NOT EVALUATED** |

YOLO is marked **NOT EVALUATED** rather than given fabricated numbers,
because no YOLO weights/dependency were available in the build
environment (no network access to fetch `ultralytics`/`yolov8n.pt`/
`torch`). This is the honest, measured state of this release. Full
artifacts: `data/output/detector_comparison_report.json` / `.md` / `.csv`.

### 14.7 What could not be tested in this environment
* **Actual YOLO inference / accuracy / FPS / mAP** — no weights file and
  no `ultralytics`/`torch` package could be obtained (no network access
  in the build sandbox). The adapter's *conversion logic* (box → centroid
  → `DetectionResult`) is fully unit-tested via an injected fake backend
  (see 14.4), but genuine detection quality on real YOLO inference is
  unverified pending a machine with either internet access or a
  pre-supplied `models/yolov8n.onnx` / `models/yolov8n.pt` file.
* Everything else in this section (CLI wiring, fallback behavior,
  tracker/servo integration, comparison report honesty) **was** actually
  run and verified, not just written.

---

## 15. Future Work
* Fine-tune YOLO (or a small custom detector head) directly on frames
  captured from this simulator, since COCO-pretrained weights have no
  beacon-specific class (see 14.3).
* Add an automated Step 9B failure/recovery harness that also sweeps the
  YOLO detector through the same disturbance matrix as Step 9A, once real
  YOLO weights are available to evaluate.
* Extend `--compare-detectors` to sweep all four motion profiles and the
  Step 9A disturbance matrix in one run, producing a single combined
  baseline-vs-YOLO robustness report.
* Real `.mp4` video ingestion for the SIH benchmark videos (still not
  implemented, per Section 13).

LIVE DEMO -- https://github.com/user-attachments/assets/1daac360-ca72-4989-9b68-1d9a2e6edde2




