"""
AI-VISTA: Evaluation Package
Step 5B: Detection robustness evaluation and benchmarking utilities.
Step 8: Performance telemetry & evaluation for the closed-loop tracking
        pipeline (Step 7B).

NOTE: Unlike src/detection/ (or src/tracking/, src/control/), modules in
this package are permitted to know ground-truth beacon/camera/simulation
state, since their purpose is to score detector/tracker output against
that truth after the fact.
"""

from src.evaluation.robustness_evaluator import (
    DetectionRobustnessEvaluator,
    CaseDefinition,
    build_case_definitions,
    run_robustness_suite,
)

from src.evaluation.performance_metrics import (
    FrameRecord,
    PerformanceMetrics,
    compute_metrics,
    build_report,
    write_json_report,
    write_csv_log,
    pixel_error,
    rmse,
    SIH_REFERENCE_THRESHOLDS,
)

from src.evaluation.telemetry import (
    TelemetryRecorder,
    run_telemetry_evaluation,
    run_step8_evaluation,
)

from src.evaluation.robust_tracking_evaluation import (
    ScenarioDefinition,
    build_scenario_definitions,
    apply_disturbance,
    run_scenario,
    run_robustness_evaluation_suite,
    run_step9_evaluation,
    write_csv_results,
)

__all__ = [
    # Step 5B
    "DetectionRobustnessEvaluator",
    "CaseDefinition",
    "build_case_definitions",
    "run_robustness_suite",
    # Step 8
    "FrameRecord",
    "PerformanceMetrics",
    "compute_metrics",
    "build_report",
    "write_json_report",
    "write_csv_log",
    "pixel_error",
    "rmse",
    "SIH_REFERENCE_THRESHOLDS",
    "TelemetryRecorder",
    "run_telemetry_evaluation",
    "run_step8_evaluation",
    # Step 9A
    "ScenarioDefinition",
    "build_scenario_definitions",
    "apply_disturbance",
    "run_scenario",
    "run_robustness_evaluation_suite",
    "run_step9_evaluation",
    "write_csv_results",
]
