"""AI-VISTA CSV-to-Matplotlib plots.

Run after an evaluation: python plot_results.py
No invented data: every plotted value comes from data/output/*.csv.
Missing/unavailable values and unevaluated detectors are skipped.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save PNGs without opening GUI windows.
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "output"
PLOTS = DATA / "graphs"
PLOTS.mkdir(parents=True, exist_ok=True)


def read_csv(filename: str) -> list[dict[str, str]]:
    path = DATA / filename
    if not path.exists():
        print(f"SKIP: CSV missing: {path}")
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        print(f"SKIP: CSV empty: {path}")
    return rows


def num(value: object) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def finish(filename: str) -> str:
    plt.tight_layout()
    dest = PLOTS / filename
    plt.savefig(dest, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Created: {dest.relative_to(ROOT)}")
    return str(dest)


def make_tracking_plots(rows: list[dict[str, str]]) -> list[str]:
    if not rows:
        return []
    outputs = []
    time = [num(r.get("sim_time_s")) for r in rows]
    error = [num(r.get("pixel_error")) for r in rows]
    lock = [1 if str(r.get("locked", "")).lower() == "true" else 0 for r in rows]

    if any(math.isfinite(x) for x in error):
        fig, ax = plt.subplots(figsize=(10, 4.4))
        ax.plot(time, error, linewidth=1.6, color="#1565C0", label="Tracking error")
        ax.axhline(10, color="#C85A45", linestyle="--", linewidth=1.3,
                   label="SIH target: 10 px RMS (reference)")
        ax.set(title="Beacon tracking error over simulation time", xlabel="Simulation time (seconds)",
               ylabel="Pixel error (px)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.23)
        ax.legend(loc="upper right", fontsize=8)
        outputs.append(finish("01_tracking_error.png"))

    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.step(time, lock, where="post", color="#238A72", linewidth=2)
    ax.set(title="Target lock throughout the simulation", xlabel="Simulation time (seconds)",
           ylabel="Lock state", yticks=[0, 1], yticklabels=["Unlocked", "Locked"])
    ax.set_ylim(-.2, 1.25)
    ax.grid(alpha=.23)
    outputs.append(finish("02_target_lock.png"))

    true_x = [num(r.get("gt_x")) for r in rows]
    true_y = [num(r.get("gt_y")) for r in rows]
    track_x = [num(r.get("tracked_x")) for r in rows]
    track_y = [num(r.get("tracked_y")) for r in rows]
    if any(math.isfinite(x) for x in track_x):
        fig, ax = plt.subplots(figsize=(7.6, 5.2))
        ax.plot(true_x, true_y, linewidth=1.8, color="#888888", label="True position (simulation)")
        ax.plot(track_x, track_y, linewidth=1.2, color="#C77231", label="Estimated track")
        ax.invert_yaxis()  # Image coordinates use top-left as (0,0).
        ax.set(title="True vs estimated beacon path", xlabel="Camera X (px)", ylabel="Camera Y (px)")
        ax.grid(alpha=.23)
        ax.legend(fontsize=8)
        outputs.append(finish("03_beacon_trajectory.png"))
    return outputs


def make_robustness_plots(rows: list[dict[str, str]]) -> list[str]:
    valid = [r for r in rows if math.isfinite(num(r.get("rmse_tracking_error_px")))]
    if not valid:
        return []
    names = [r.get("scenario_id", "scenario") for r in valid]
    errors = [num(r.get("rmse_tracking_error_px")) for r in valid]
    locks = [num(r.get("lock_retention_rate_percent")) for r in valid]

    fig, ax = plt.subplots(figsize=(10, max(4.4, .48 * len(valid) + 1.4)))
    pos = list(range(len(valid)))
    ax.barh(pos, errors, color="#3A78B6")
    ax.set(yticks=pos, yticklabels=names, xlabel="RMS tracking error (px)",
           title="Tracking accuracy across tested scenarios")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    outputs = [finish("04_robustness_error.png")]

    if any(math.isfinite(x) for x in locks):
        fig, ax = plt.subplots(figsize=(10, max(4.4, .48 * len(valid) + 1.4)))
        ax.barh(pos, locks, color="#238A72")
        ax.set(yticks=pos, yticklabels=names, xlim=(0, 100),
               xlabel="Lock retention (%)", title="How well the tracker holds its lock")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
        outputs.append(finish("05_robustness_lock.png"))
    return outputs


def make_recovery_plot(rows: list[dict[str, str]]) -> list[str]:
    valid = [r for r in rows if math.isfinite(num(r.get("reacquisition_time_s")))]
    if not valid:
        return []
    names = [r.get("case_id", "case") for r in valid]
    vals = [num(r.get("reacquisition_time_s")) for r in valid]
    fig, ax = plt.subplots(figsize=(9, max(3.8, .5 * len(valid) + 1)))
    pos = list(range(len(valid)))
    ax.barh(pos, vals, color="#9862A6")
    ax.set(yticks=pos, yticklabels=names, xlabel="Re-acquisition time (s)",
           title="Time to recover target lock after disturbances")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    return [finish("06_failure_recovery.png")]


def make_comparison_plot(rows: list[dict[str, str]]) -> list[str]:
    # Do not present unavailable YOLO values as zeros or measured results.
    valid = [r for r in rows if str(r.get("evaluated", "")).lower() == "true"
             and math.isfinite(num(r.get("rmse_tracking_error_px")))]
    if len(valid) < 2:
        print("SKIP: detector comparison graph needs 2 genuinely evaluated detectors.")
        return []
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.bar([r["detector"] for r in valid], [num(r["rmse_tracking_error_px"]) for r in valid],
           color="#1565C0")
    ax.set(title="Measured detector comparison", ylabel="RMS tracking error (px)")
    ax.grid(axis="y", alpha=.2)
    return [finish("07_detector_comparison.png")]


def main() -> None:
    created = []
    created += make_tracking_plots(read_csv("step8_performance_log.csv"))
    created += make_robustness_plots(read_csv("step9_robustness_results.csv"))
    created += make_recovery_plot(read_csv("step9b_failure_recovery_results.csv"))
    created += make_comparison_plot(read_csv("detector_comparison_summary.csv"))
    print(f"\nDone: {len(created)} graph(s) saved to {PLOTS.relative_to(ROOT)}/")
    if not created:
        print("Run 'python main.py --evaluate --max-frames 300' and "
              "'python main.py --evaluate-robustness' first.")


if __name__ == "__main__":
    main()
