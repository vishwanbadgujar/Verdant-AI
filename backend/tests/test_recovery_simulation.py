"""Offline tests for the developer-only Recovery Simulation Test Harness.

Verifies:
  - Double opt-in security guard (disabled by default).
  - All 8 deterministic synthetic scenarios and safety invariants.
  - Diagnosis-change baseline immutability, withheld care guidance, and exact
    parity with production ``RecoveryService._mark_diagnosis_changed``.
  - Zero SQLite/storage/runtime writes, zero simulation imports of persistence,
    and zero simulation routes exposed on the FastAPI app.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPT_PATH = BACKEND_DIR / "scripts" / "simulate_recovery.py"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from scripts import simulate_recovery as sim  # noqa: E402
from app.main import app  # noqa: E402
from app.services.recovery_service import _mark_diagnosis_changed  # noqa: E402


class TestRecoverySimulationHarness(unittest.TestCase):
    def test_disabled_by_default_double_opt_in_guard(self) -> None:
        # Without env var -> disabled.
        self.assertFalse(sim.is_simulation_enabled({}))
        for bad_val in ("", "0", "false", "no", "maybe"):
            self.assertFalse(sim.is_simulation_enabled({sim.SIM_ENV_VAR: bad_val}))
        self.assertTrue(sim.is_simulation_enabled({sim.SIM_ENV_VAR: "1"}))
        self.assertTrue(sim.is_simulation_enabled({sim.SIM_ENV_VAR: "true"}))

        base_env = {k: v for k, v in os.environ.items() if k != sim.SIM_ENV_VAR}
        # Missing env var (even with --confirm-dev-only) -> exit 2.
        r1 = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--confirm-dev-only", "--all"],
            env=base_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(r1.returncode, 2)
        self.assertIn("disabled by default", r1.stderr.lower())

        # Env var set, missing --confirm-dev-only -> exit 2.
        env_on = {**base_env, sim.SIM_ENV_VAR: "1"}
        r2 = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--all"],
            env=env_on,
            capture_output=True,
            text=True,
        )
        self.assertEqual(r2.returncode, 2)
        self.assertIn("--confirm-dev-only", r2.stderr)

    def test_all_eight_scenarios_deterministic_and_explicitly_synthetic(self) -> None:
        run1 = sim.run_all_scenarios()
        run2 = sim.run_all_scenarios()
        self.assertEqual(run1, run2)
        self.assertEqual(run1["total"], 8)
        self.assertTrue(run1["all_passed"])
        self.assertTrue(run1["is_simulation"])
        self.assertEqual(run1["data_source"], "synthetic_in_memory_only")

        by_name = {r["scenario"]: r for r in run1["results"]}
        self.assertEqual(by_name["simulated_improvement"]["actual_status"], "visual_improvement_observed")
        self.assertEqual(by_name["simulated_deterioration"]["actual_status"], "visual_deterioration_observed")
        self.assertEqual(by_name["no_significant_change"]["actual_status"], "inconclusive")
        self.assertIn("change_within_provisional_deadband", by_name["no_significant_change"]["warnings"])
        self.assertEqual(by_name["contradictory_metrics"]["actual_status"], "inconclusive")
        self.assertIn("contradictory_visual_metrics", by_name["contradictory_metrics"]["warnings"])
        self.assertEqual(by_name["poor_image_quality"]["actual_status"], "inconclusive")
        self.assertIn("brightness_mismatch", by_name["poor_image_quality"]["warnings"])
        self.assertIn("blur_mismatch", by_name["poor_image_quality"]["warnings"])
        self.assertEqual(by_name["unverified_continuity"]["actual_status"], "inconclusive")
        self.assertIn("leaf_continuity_unverified", by_name["unverified_continuity"]["warnings"])
        self.assertEqual(by_name["ood_observation"]["actual_status"], "not_eligible")
        self.assertIsNone(by_name["ood_observation"]["deltas"])

        diag = by_name["diagnosis_change"]
        self.assertEqual(diag["actual_status"], "inconclusive")
        self.assertTrue(diag["diagnosis_changed"])
        self.assertTrue(diag["baseline_immutable_verified"])
        self.assertEqual(diag["baseline_snapshot"]["baseline_class"], "Tomato___Early_blight")
        self.assertFalse(diag["care_guidance"]["available"])
        self.assertEqual(diag["care_guidance"]["reason"], "diagnosis_changed")

        for r in run1["results"]:
            self.assertTrue(r["passed"])
            self.assertTrue(r["is_simulation"])
            self.assertEqual(r["data_source"], "synthetic_in_memory_only")
            self.assertFalse(r["identity_proven"])
            self.assertNotIn("cured", r["actual_status"].lower())
            self.assertNotIn("recovered", r["actual_status"].lower())

    def test_diagnosis_changed_guard_matches_production(self) -> None:
        base_comp = {
            "status": "visual_improvement_observed",
            "comparability": {"comparable": True, "blocking_reasons": [], "checks": {}},
            "warnings": ["leaf_continuity_not_proven_by_cv"],
        }
        prod_out = _mark_diagnosis_changed(
            base_comp,
            baseline_class="Tomato___Early_blight",
            followup_class="Tomato___Late_blight",
        )
        sim_out, cg = sim._apply_diagnosis_changed_guard(
            base_comp,
            baseline_class="Tomato___Early_blight",
            followup_class="Tomato___Late_blight",
        )
        self.assertEqual(sim_out, prod_out)
        self.assertFalse(cg["available"])
        self.assertEqual(cg["status"], "not_eligible")
        self.assertEqual(cg["reason"], "diagnosis_changed")

    def test_cli_json_writes_zero_runtime_files_and_no_persistence_imports(self) -> None:
        # Static AST check: script must never import sqlite3, persistence, storage, FastAPI, or torch.
        tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
        forbidden_imports = {
            "sqlite3",
            "fastapi",
            "torch",
            "torchvision",
            "app.services.recovery_repository",
            "app.services.image_storage_service",
            "app.services.inference_service",
            "app.services.recovery_service",
        }
        found_imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found_imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                found_imports.add(node.module)
        self.assertEqual(found_imports & forbidden_imports, set())

        # Execute CLI pointing at an isolated empty runtime dir -> zero files created.
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                **os.environ,
                sim.SIM_ENV_VAR: "1",
                "VERDANT_RUNTIME_DIR": tmp,
            }
            proc = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--confirm-dev-only", "--all", "--json"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            parsed = json.loads(proc.stdout)
            self.assertTrue(parsed["all_passed"])
            self.assertEqual(parsed["passed"], 8)
            self.assertEqual(list(Path(tmp).rglob("*")), [])

    def test_no_simulation_routes_exposed_on_fastapi_app(self) -> None:
        paths = list(app.openapi().get("paths", {}).keys())
        sim_paths = [p for p in paths if "simulat" in p.lower() or "/dev" in p.lower()]
        self.assertEqual(sim_paths, [])


if __name__ == "__main__":
    unittest.main()
