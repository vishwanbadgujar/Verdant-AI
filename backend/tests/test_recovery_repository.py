"""Offline unit tests for RecoveryRepository (SQLite constraints, ownership, WAL, idempotency)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
import uuid

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.recovery_repository import (  # noqa: E402
    DEFAULT_OWNER_ID,
    ConflictError,
    ConsistencyError,
    NotFoundError,
    RecoveryRepository,
)


def _scan_data(plant_id: str, *, owner_id: str = DEFAULT_OWNER_ID, sha: str | None = None, **overrides) -> dict:
    sid = uuid.uuid4().hex
    base = {
        "id": sid,
        "owner_id": owner_id,
        "plant_id": plant_id,
        "image_rel_path": f"2026/12/{sid}.jpg",
        "image_sha256": sha or uuid.uuid4().hex * 2,
        "image_mime_type": "image/jpeg",
        "image_size_bytes": 12345,
        "image_width": 256,
        "image_height": 256,
        "prediction_status": "above_threshold",
        "diagnosis_available": True,
        "predicted_class": "Tomato___Early_blight",
        "plant_name": "Tomato",
        "disease_name": "Early Blight",
        "is_healthy": False,
        "confidence_percent": 95.0,
        "top_k": [],
        "uncertainty": {"status": "above_threshold", "is_uncertain": False, "threshold": 0.7},
        "ood_available": True,
        "ood_status": "in_distribution",
        "ood_is_ood": False,
        "ood_score": -300.0,
        "ood_threshold": -1160.84,
        "ood_method": "relative_mahalanobis",
        "ood_operating_point": "99_id_tpr",
        "care_guidance_available": True,
        "care_guidance_status": "available",
        "care_guidance_reason": None,
        "care_guidance_kb_version": "mvp15_care_v1",
        "visual_metrics": {"available": True, "status": "ok", "discolored_area_pct": 12.0, "green_tissue_ratio": 0.85, "lesion_region_count": 5, "leaf_mask_coverage": 0.45, "mean_brightness": 120.0, "blur_score": 500.0, "method_version": "opencv_hsv_lab_v1"},
        "visual_metrics_version": "opencv_hsv_lab_v1",
        "image_quality": {"valid": True, "width": 256, "height": 256, "blur_score": 500.0, "quality_warning": False},
        "model_arch": "efficientnet_b0",
        "model_num_classes": 15,
        "model_device": "cpu",
        "inference_time_ms": 12.0,
        "captured_at": "2026-12-26T10:00:00Z",
        "created_at": "2026-12-26T10:00:00Z",
    }
    base.update(overrides)
    return base


class TestRecoveryRepository(unittest.TestCase):
    def test_db_enforces_ood_and_healthy_baseline_check_constraints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = RecoveryRepository(db_path=Path(tmp) / "verdant.db")
            repo.initialize()
            plant = repo.create_plant(name="Tomato A", species="Solanum lycopersicum")

            # OOD status and inconsistent ood_score=NULL rejected by repository assertion.
            with self.assertRaises(ConsistencyError):
                repo.create_journey_with_baseline(
                    owner_id=DEFAULT_OWNER_ID,
                    plant_id=plant["id"],
                    scan_data=_scan_data(plant["id"], ood_status="out_of_distribution", ood_is_ood=True),
                    comparison_dict={"status": "baseline_only"},
                )
            with self.assertRaises(ConsistencyError):
                repo.create_journey_with_baseline(
                    owner_id=DEFAULT_OWNER_ID,
                    plant_id=plant["id"],
                    scan_data=_scan_data(plant["id"], ood_available=True, ood_status="in_distribution", ood_is_ood=False, ood_score=None),
                    comparison_dict={"status": "baseline_only"},
                )

            # Healthy baseline class rejected by repository assertion.
            with self.assertRaises(ConsistencyError):
                repo.create_journey_with_baseline(
                    owner_id=DEFAULT_OWNER_ID,
                    plant_id=plant["id"],
                    scan_data=_scan_data(plant["id"], predicted_class="Tomato___healthy", disease_name="Healthy", is_healthy=True),
                    comparison_dict={"status": "baseline_only"},
                )

            # Direct repository attempts with uncertain and OOD-unavailable baselines rejected.
            with self.assertRaises(ConsistencyError):
                repo.create_journey_with_baseline(
                    owner_id=DEFAULT_OWNER_ID,
                    plant_id=plant["id"],
                    scan_data=_scan_data(plant["id"], prediction_status="uncertain"),
                    comparison_dict={"status": "baseline_only"},
                )
            with self.assertRaises(ConsistencyError):
                repo.create_journey_with_baseline(
                    owner_id=DEFAULT_OWNER_ID,
                    plant_id=plant["id"],
                    scan_data=_scan_data(
                        plant["id"],
                        ood_available=False,
                        ood_status="unavailable",
                        ood_is_ood=None,
                        ood_score=None,
                        ood_threshold=None,
                    ),
                    comparison_dict={"status": "baseline_only"},
                )

            # Raw SQLite CHECK constraints still block OOD & healthy rows even bypassing repository checks.
            good_scan = _scan_data(plant["id"])
            with repo._write_tx() as conn:
                with self.assertRaises(sqlite3.IntegrityError):
                    repo._insert_scan_tx(conn, good_scan | {"ood_status": "out_of_distribution", "ood_is_ood": True})
                with self.assertRaises(sqlite3.IntegrityError):
                    repo._insert_scan_tx(conn, good_scan | {"ood_available": True, "ood_status": "in_distribution", "ood_is_ood": False, "ood_score": None})
                repo._insert_scan_tx(conn, good_scan)
                with self.assertRaises(sqlite3.IntegrityError):
                    conn.execute(
                        """
                        INSERT INTO recovery_journeys (
                          id, owner_id, plant_id, baseline_scan_id, baseline_crop,
                          baseline_class, baseline_disease, status, latest_status,
                          started_at, completed_at, updated_at
                        ) VALUES ('jh', ?, ?, ?, 'Tomato', 'Tomato___healthy', 'Healthy', 'active', 'baseline_only', '2026-12-26T10:00:00Z', NULL, '2026-12-26T10:00:00Z');
                        """,
                        (DEFAULT_OWNER_ID, plant["id"], good_scan["id"]),
                    )

    def test_plant_crud_delete_cascades_journeys_and_retains_scans(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "verdant.db"
            repo = RecoveryRepository(db_path=db_path)
            repo.initialize()

            p = repo.create_plant(name="Balcony Tomato", location="Balcony")
            p_upd = repo.update_plant(p["id"], updates={"notes": "Watered morning"})
            self.assertEqual(p_upd["notes"], "Watered morning")

            res, replayed = repo.create_journey_with_baseline(
                owner_id=DEFAULT_OWNER_ID,
                plant_id=p["id"],
                scan_data=_scan_data(p["id"]),
                comparison_dict={"status": "baseline_only"},
            )
            self.assertFalse(replayed)
            self.assertNotIn("image_rel_path", res["scan"])
            self.assertTrue(res["scan"]["image_url"].startswith("/api/recovery/images/"))
            jid = res["journey"]["id"]
            sid = res["scan"]["id"]
            repo.add_care_note(jid, note="Removed lower leaves")

            # Delete plant -> cascades journey & notes, retains scan with plant_id=NULL.
            summary = repo.delete_plant(p["id"])
            self.assertEqual(summary["retained_scans"], 1)
            self.assertEqual(summary["removed_journeys"], 1)
            with self.assertRaises(NotFoundError):
                repo.get_journey_detail(jid)
            with repo._read_conn() as conn:
                scan_row = conn.execute("SELECT plant_id FROM scans WHERE id = ?;", (sid,)).fetchone()
                self.assertIsNotNone(scan_row)
                self.assertIsNone(scan_row["plant_id"])
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM care_notes;").fetchone()[0], 0)

    def test_ownership_and_plant_to_journey_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = RecoveryRepository(db_path=Path(tmp) / "verdant.db")
            repo.initialize()

            p1 = repo.create_plant(name="Plant 1", owner_id="alice")
            p2 = repo.create_plant(name="Plant 2", owner_id="alice")
            created, _ = repo.create_journey_with_baseline(
                owner_id="alice",
                plant_id=p1["id"],
                scan_data=_scan_data(p1["id"], owner_id="alice"),
                comparison_dict={"status": "baseline_only"},
            )
            jid = created["journey"]["id"]

            # Different owner cannot see or modify alice's plant or journey.
            with self.assertRaises(NotFoundError):
                repo.get_plant_detail(p1["id"], owner_id="bob")
            with self.assertRaises(NotFoundError):
                repo.get_journey_detail(jid, owner_id="bob")

            # Scan belonging to Plant 2 cannot enter Plant 1's journey.
            with self.assertRaises(ConsistencyError):
                repo.add_followup_with_observation(
                    owner_id="alice",
                    journey_id=jid,
                    scan_data=_scan_data(p2["id"], owner_id="alice"),
                    eligibility_status="eligible",
                    comparison_vs_baseline={"status": "inconclusive"},
                    comparison_vs_previous=None,
                )

    def test_idempotency_replay_conflict_concurrency_restart_and_backup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "verdant.db"
            repo = RecoveryRepository(db_path=db_path)
            repo.initialize()
            p = repo.create_plant(name="Tomato 1")
            b_res, _ = repo.create_journey_with_baseline(
                owner_id=DEFAULT_OWNER_ID,
                plant_id=p["id"],
                scan_data=_scan_data(p["id"], sha="a" * 64),
                comparison_dict={"status": "baseline_only"},
            )
            jid = b_res["journey"]["id"]

            # Concurrent follow-ups with identical Idempotency-Key & request hash -> exactly 1 insert, rest replay.
            fixed_scan = _scan_data(p["id"], sha="b" * 64)
            def _submit(_):
                return repo.add_followup_with_observation(
                    owner_id=DEFAULT_OWNER_ID,
                    journey_id=jid,
                    scan_data={**fixed_scan, "id": uuid.uuid4().hex, "image_rel_path": f"2026/12/{uuid.uuid4().hex}.jpg"},
                    eligibility_status="eligible",
                    comparison_vs_baseline={"status": "inconclusive"},
                    comparison_vs_previous=None,
                    idempotency_scope=f"followup:{jid}",
                    idempotency_key="idem-123",
                    request_sha256="reqhash-same",
                )

            with ThreadPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(_submit, range(4)))

            replayed_flags = [r[1] for r in results]
            self.assertEqual(replayed_flags.count(False), 1)
            self.assertEqual(replayed_flags.count(True), 3)
            obs_ids = {r[0]["observation"]["id"] for r in results}
            self.assertEqual(len(obs_ids), 1)

            # Same key with different payload hash -> ConflictError.
            with self.assertRaises(ConflictError):
                repo.add_followup_with_observation(
                    owner_id=DEFAULT_OWNER_ID,
                    journey_id=jid,
                    scan_data=_scan_data(p["id"], sha="c" * 64),
                    eligibility_status="eligible",
                    comparison_vs_baseline={"status": "inconclusive"},
                    comparison_vs_previous=None,
                    idempotency_scope=f"followup:{jid}",
                    idempotency_key="idem-123",
                    request_sha256="reqhash-DIFFERENT",
                )

            # Simulate server restart (new repository instance on same DB) + backup integrity.
            repo2 = RecoveryRepository(db_path=db_path)
            self.assertTrue(repo2.integrity_check())
            detail = repo2.get_journey_detail(jid)
            self.assertEqual(len(detail["observations"]), 2)

            backup_file = Path(tmp) / "backup.db"
            repo2.backup_to(backup_file)
            backup_repo = RecoveryRepository(db_path=backup_file)
            self.assertTrue(backup_repo.integrity_check())
            self.assertEqual(len(backup_repo.get_journey_detail(jid)["observations"]), 2)


if __name__ == "__main__":
    unittest.main()
