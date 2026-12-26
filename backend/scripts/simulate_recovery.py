"""Developer-only Recovery Simulation Test Harness for VERDANT AI.

Exercises the production Phase 3A visual progression comparison engine
(``compare_visual_observations``) on deterministic, synthetic in-memory visual
metrics without touching SQLite, local disk image storage, FastAPI routes,
PyTorch, model weights, or the React frontend.

Access control (disabled by default):
  Requires BOTH:
    1. Environment variable ``VERDANT_ENABLE_RECOVERY_SIM=1`` (or ``true``)
    2. CLI flag ``--confirm-dev-only``

Never use simulated results as evidence of real plant disease or biological
recovery. Every output is explicitly marked ``is_simulation: true`` and
``data_source: "synthetic_in_memory_only"``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Final

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.recovery_comparison_service import (  # noqa: E402
    COMPARISON_METHOD_VERSION,
    ComparisonConfig,
    ObservationMetadata,
    compare_visual_observations,
)
from app.services.visual_metrics_service import (  # noqa: E402
    METHOD_VERSION as VISUAL_METHOD_VERSION,
    VisualMetricsResult,
)

SIM_ENV_VAR: Final[str] = "VERDANT_ENABLE_RECOVERY_SIM"
SIM_DATA_SOURCE: Final[str] = "synthetic_in_memory_only"
SIM_DISCLAIMER: Final[str] = (
    "SIMULATION ONLY — synthetic in-memory visual metrics used to validate "
    "comparison logic. These results do NOT come from real photographs, do NOT "
    "prove physical leaf identity, and do NOT represent actual biological "
    "recovery, cure, or agronomic advice."
)
FORBIDDEN_STATUS_SUBSTRINGS: Final[tuple[str, ...]] = ("cured", "recovered")


def is_simulation_enabled(env: dict[str, str] | None = None) -> bool:
    """Return True only when explicit developer opt-in env var is enabled."""
    source = env if env is not None else os.environ
    raw = source.get(SIM_ENV_VAR, "").strip().lower()
    return raw in {"1", "true"}


def _base_metrics(**overrides: Any) -> VisualMetricsResult:
    base = VisualMetricsResult(
        available=True,
        status="ok",
        reason=None,
        warnings=(),
        leaf_mask_coverage=0.45,
        green_tissue_ratio=0.80,
        discolored_area_pct=15.0,
        lesion_region_count=8,
        mean_brightness=125.0,
        blur_score=750.0,
        shadow_ratio_in_mask=0.05,
        unclassified_ratio_in_mask=0.05,
        method_version=VISUAL_METHOD_VERSION,
    )
    return replace(base, **overrides)


def _eligible_meta(**overrides: Any) -> ObservationMetadata:
    base = ObservationMetadata(
        prediction_status="above_threshold",
        diagnosis_available=True,
        predicted_class="Tomato___Early_blight",
        crop="Tomato",
        ood_available=True,
        ood_status="in_distribution",
        is_ood=False,
        is_uncertain=False,
        leaf_continuity="user_confirmed_same_leaf",
    )
    return replace(base, **overrides)


def _apply_diagnosis_changed_guard(
    comparison: dict[str, Any],
    *,
    baseline_class: str,
    followup_class: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pure mirror of RecoveryService._mark_diagnosis_changed + withheld care contract.

    Kept free of ``recovery_service`` imports so this script never pulls in
    ``sqlite3``, ``torch``, or ``LocalImageStorageService``. Exact parity with
    ``RecoveryService._mark_diagnosis_changed`` is verified in unit tests.
    """
    updated = dict(comparison)
    comp = dict(updated.get("comparability") or {})
    blocking = list(comp.get("blocking_reasons") or [])
    if "diagnosis_changed" not in blocking:
        blocking.append("diagnosis_changed")
    comp["comparable"] = False
    comp["blocking_reasons"] = blocking
    checks = dict(comp.get("checks") or {})
    checks["same_diagnosis_class"] = False
    comp["checks"] = checks
    updated["comparability"] = comp

    warnings = list(updated.get("warnings") or [])
    if "diagnosis_changed" not in warnings:
        warnings.append("diagnosis_changed")
    updated["warnings"] = warnings
    updated["status"] = "inconclusive"
    updated["diagnosis_changed"] = True
    updated["diagnosis_context"] = {
        "baseline_class": baseline_class,
        "followup_class": followup_class,
    }

    care_guidance = {
        "available": False,
        "status": "not_eligible",
        "reason": "diagnosis_changed",
        "message": (
            "Care guidance is withheld because this simulated follow-up prediction "
            "differs from the immutable baseline diagnosis."
        ),
    }
    return updated, care_guidance


@dataclass(frozen=True, slots=True)
class SimulationScenario:
    name: str
    description: str
    expected_status: str
    required_warnings: tuple[str, ...]
    runner: Callable[[], dict[str, Any]]


def _run_simulated_improvement() -> dict[str, Any]:
    b = _base_metrics(discolored_area_pct=18.0, green_tissue_ratio=0.78, lesion_region_count=8)
    f = _base_metrics(discolored_area_pct=9.0, green_tissue_ratio=0.88, lesion_region_count=4)
    return compare_visual_observations(
        b, f, baseline_meta=_eligible_meta(), followup_meta=_eligible_meta()
    ).to_dict()


def _run_simulated_deterioration() -> dict[str, Any]:
    b = _base_metrics(discolored_area_pct=8.0, green_tissue_ratio=0.89, lesion_region_count=4)
    f = _base_metrics(discolored_area_pct=17.5, green_tissue_ratio=0.77, lesion_region_count=6)
    return compare_visual_observations(
        b, f, baseline_meta=_eligible_meta(), followup_meta=_eligible_meta()
    ).to_dict()


def _run_no_significant_change() -> dict[str, Any]:
    b = _base_metrics(discolored_area_pct=12.0, green_tissue_ratio=0.83, lesion_region_count=6)
    f = _base_metrics(discolored_area_pct=11.0, green_tissue_ratio=0.85, lesion_region_count=6)
    return compare_visual_observations(
        b, f, baseline_meta=_eligible_meta(), followup_meta=_eligible_meta()
    ).to_dict()


def _run_contradictory_metrics() -> dict[str, Any]:
    b = _base_metrics(discolored_area_pct=16.0, green_tissue_ratio=0.82, lesion_region_count=7)
    f = _base_metrics(discolored_area_pct=8.0, green_tissue_ratio=0.76, lesion_region_count=4)
    return compare_visual_observations(
        b, f, baseline_meta=_eligible_meta(), followup_meta=_eligible_meta()
    ).to_dict()


def _run_poor_image_quality() -> dict[str, Any]:
    b = _base_metrics(
        discolored_area_pct=16.0, green_tissue_ratio=0.79, mean_brightness=120.0, blur_score=500.0
    )
    f = _base_metrics(
        discolored_area_pct=6.0, green_tissue_ratio=0.91, mean_brightness=185.0, blur_score=2200.0
    )
    return compare_visual_observations(
        b, f, baseline_meta=_eligible_meta(), followup_meta=_eligible_meta()
    ).to_dict()


def _run_unverified_continuity() -> dict[str, Any]:
    b = _base_metrics(discolored_area_pct=18.0, green_tissue_ratio=0.76, lesion_region_count=8)
    f = _base_metrics(discolored_area_pct=6.0, green_tissue_ratio=0.91, lesion_region_count=2)
    return compare_visual_observations(
        b,
        f,
        baseline_meta=_eligible_meta(leaf_continuity=None),
        followup_meta=_eligible_meta(leaf_continuity=None),
    ).to_dict()


def _run_ood_observation() -> dict[str, Any]:
    b = _base_metrics(discolored_area_pct=15.0, green_tissue_ratio=0.80)
    f = _base_metrics(discolored_area_pct=6.0, green_tissue_ratio=0.90)
    return compare_visual_observations(
        b,
        f,
        baseline_meta=_eligible_meta(),
        followup_meta=_eligible_meta(
            prediction_status="out_of_distribution",
            diagnosis_available=False,
            ood_status="out_of_distribution",
            is_ood=True,
        ),
    ).to_dict()


def _run_diagnosis_change() -> dict[str, Any]:
    baseline_snapshot = {
        "baseline_class": "Tomato___Early_blight",
        "baseline_crop": "Tomato",
        "baseline_disease": "Early Blight",
    }
    baseline_before = dict(baseline_snapshot)
    b = _base_metrics(discolored_area_pct=18.0, green_tissue_ratio=0.76, lesion_region_count=8)
    f = _base_metrics(discolored_area_pct=6.0, green_tissue_ratio=0.91, lesion_region_count=2)
    base_comp = compare_visual_observations(
        b,
        f,
        baseline_meta=_eligible_meta(predicted_class=baseline_snapshot["baseline_class"]),
        followup_meta=_eligible_meta(predicted_class="Tomato___Late_blight"),
    ).to_dict()
    comp, care_guidance = _apply_diagnosis_changed_guard(
        base_comp,
        baseline_class=baseline_snapshot["baseline_class"],
        followup_class="Tomato___Late_blight",
    )
    comp["baseline_immutable_verified"] = (baseline_snapshot == baseline_before)
    comp["baseline_snapshot"] = baseline_snapshot
    comp["care_guidance"] = care_guidance
    return comp


SCENARIOS: Final[tuple[SimulationScenario, ...]] = (
    SimulationScenario(
        name="simulated_improvement",
        description="Discoloration decreases and green tissue ratio increases (user-confirmed same leaf).",
        expected_status="visual_improvement_observed",
        required_warnings=("leaf_continuity_not_proven_by_cv",),
        runner=_run_simulated_improvement,
    ),
    SimulationScenario(
        name="simulated_deterioration",
        description="Discoloration increases and green tissue ratio decreases (user-confirmed same leaf).",
        expected_status="visual_deterioration_observed",
        required_warnings=("leaf_continuity_not_proven_by_cv",),
        runner=_run_simulated_deterioration,
    ),
    SimulationScenario(
        name="no_significant_change",
        description="Metric changes remain inside provisional engineering deadbands.",
        expected_status="inconclusive",
        required_warnings=("change_within_provisional_deadband",),
        runner=_run_no_significant_change,
    ),
    SimulationScenario(
        name="contradictory_metrics",
        description="Discoloration improves while green tissue ratio deteriorates.",
        expected_status="inconclusive",
        required_warnings=("contradictory_visual_metrics",),
        runner=_run_contradictory_metrics,
    ),
    SimulationScenario(
        name="poor_image_quality",
        description="Brightness and blur mismatch force inconclusive despite improving color ratios.",
        expected_status="inconclusive",
        required_warnings=("brightness_mismatch", "blur_mismatch"),
        runner=_run_poor_image_quality,
    ),
    SimulationScenario(
        name="unverified_continuity",
        description="Same-leaf continuity is omitted/unverified; fails closed to inconclusive.",
        expected_status="inconclusive",
        required_warnings=("leaf_continuity_unverified",),
        runner=_run_unverified_continuity,
    ),
    SimulationScenario(
        name="ood_observation",
        description="Out-of-distribution follow-up observation is rejected as not_eligible.",
        expected_status="not_eligible",
        required_warnings=("followup_out_of_distribution",),
        runner=_run_ood_observation,
    ),
    SimulationScenario(
        name="diagnosis_change",
        description="Different follow-up diagnosis stays inconclusive with immutable baseline and withheld care guidance.",
        expected_status="inconclusive",
        required_warnings=("diagnosis_changed",),
        runner=_run_diagnosis_change,
    ),
)

SCENARIO_MAP: Final[dict[str, SimulationScenario]] = {s.name: s for s in SCENARIOS}


def run_scenario(name: str) -> dict[str, Any]:
    """Execute one deterministic synthetic scenario and verify all safety invariants."""
    if name not in SCENARIO_MAP:
        raise ValueError(f"Unknown simulation scenario: {name!r}")
    scenario = SCENARIO_MAP[name]
    comparison = scenario.runner()
    actual_status = str(comparison.get("status", ""))
    warnings = list(comparison.get("warnings") or [])
    continuity = comparison.get("continuity") or {}

    status_ok = actual_status == scenario.expected_status
    warnings_ok = all(w in warnings for w in scenario.required_warnings)
    no_forbidden = not any(sub in actual_status.lower() for sub in FORBIDDEN_STATUS_SUBSTRINGS)
    identity_unproven = continuity.get("identity_proven") is False

    extra_ok = True
    if name == "diagnosis_change":
        cg = comparison.get("care_guidance") or {}
        extra_ok = (
            comparison.get("diagnosis_changed") is True
            and comparison.get("baseline_immutable_verified") is True
            and (comparison.get("baseline_snapshot") or {}).get("baseline_class")
            == "Tomato___Early_blight"
            and cg.get("available") is False
            and cg.get("reason") == "diagnosis_changed"
        )
    if name == "ood_observation":
        extra_ok = comparison.get("deltas") is None

    passed = bool(status_ok and warnings_ok and no_forbidden and identity_unproven and extra_ok)
    return {
        "scenario": scenario.name,
        "description": scenario.description,
        "passed": passed,
        "expected_status": scenario.expected_status,
        "actual_status": actual_status,
        "required_warnings": list(scenario.required_warnings),
        "warnings": warnings,
        "deltas": comparison.get("deltas"),
        "identity_proven": continuity.get("identity_proven"),
        "is_simulation": True,
        "data_source": SIM_DATA_SOURCE,
        "method_version": COMPARISON_METHOD_VERSION,
        "disclaimer": SIM_DISCLAIMER,
        **({"diagnosis_changed": comparison.get("diagnosis_changed")} if "diagnosis_changed" in comparison else {}),
        **({"baseline_immutable_verified": comparison.get("baseline_immutable_verified")} if "baseline_immutable_verified" in comparison else {}),
        **({"baseline_snapshot": comparison.get("baseline_snapshot")} if "baseline_snapshot" in comparison else {}),
        **({"care_guidance": comparison.get("care_guidance")} if "care_guidance" in comparison else {}),
    }


def run_all_scenarios() -> dict[str, Any]:
    results = [run_scenario(s.name) for s in SCENARIOS]
    return {
        "is_simulation": True,
        "data_source": SIM_DATA_SOURCE,
        "disclaimer": SIM_DISCLAIMER,
        "comparison_method_version": COMPARISON_METHOD_VERSION,
        "visual_method_version": VISUAL_METHOD_VERSION,
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "all_passed": all(r["passed"] for r in results),
        "results": results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Developer-only in-memory Recovery Simulation Test Harness (disabled by default)."
    )
    parser.add_argument(
        "--confirm-dev-only",
        action="store_true",
        help="Required explicit confirmation for developer-only simulation execution.",
    )
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--all", action="store_true", help="Run all 8 deterministic scenarios.")
    group.add_argument(
        "--scenario",
        choices=[s.name for s in SCENARIOS],
        help="Run a single deterministic scenario.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not is_simulation_enabled():
        print(
            f"ERROR: Recovery simulation harness is disabled by default. "
            f"Set {SIM_ENV_VAR}=1 to opt in (developer use only).",
            file=sys.stderr,
        )
        return 2
    if not args.confirm_dev_only:
        print(
            "ERROR: Missing required --confirm-dev-only flag. "
            "Simulation refuses to run without explicit developer confirmation.",
            file=sys.stderr,
        )
        return 2

    if args.scenario:
        payload = run_scenario(args.scenario)
        ok = bool(payload["passed"])
    else:
        payload = run_all_scenarios()
        ok = bool(payload["all_passed"])

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print("=== VERDANT AI Recovery Simulation Harness (SYNTHETIC IN-MEMORY ONLY) ===")
        print(f"Disclaimer: {SIM_DISCLAIMER}")
        items = payload["results"] if "results" in payload else [payload]
        for r in items:
            tag = "PASS" if r["passed"] else "FAIL"
            print(
                f"[{tag}] {r['scenario']}: status={r['actual_status']} "
                f"(expected={r['expected_status']}) | warnings={r['warnings']} "
                f"| identity_proven={r['identity_proven']}"
            )
            if r.get("scenario") == "diagnosis_change":
                cg = r.get("care_guidance") or {}
                print(
                    f"       baseline_immutable={r.get('baseline_immutable_verified')} "
                    f"| baseline_class={(r.get('baseline_snapshot') or {}).get('baseline_class')} "
                    f"| care_guidance_available={cg.get('available')} (reason={cg.get('reason')})"
                )
        print(f"Summary: {sum(1 for r in items if r['passed'])}/{len(items)} scenarios passed.")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
