"""Offline API integration tests for VERDANT AI Phase 3B recovery endpoints.

Uses temporary SQLite databases and temporary upload directories with mocked
inference predictions, real CareKnowledgeService, real Phase 1 visual metrics,
and real Phase 3A visual progression comparison.
"""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException, Response
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.recovery import (  # noqa: E402
    CareNoteCreateBody,
    JourneyStatusBody,
    PlantCreateBody,
    add_care_note,
    create_plant,
    delete_plant,
    get_journey_detail,
    get_scan_image,
    start_recovery_journey,
    update_journey_status,
    upload_followup_observation,
)
from app.api.scan import validate_plant_image  # noqa: E402
from app.main import app, health_check, lifespan  # noqa: E402
from app.services.auth_service import AuthenticatedUser  # noqa: E402
from app.services.care_knowledge_service import CareKnowledgeService  # noqa: E402
from app.services.image_storage_service import LocalImageStorageService  # noqa: E402
from app.services.recovery_repository import RecoveryRepository  # noqa: E402
from app.services.recovery_service import RecoveryService  # noqa: E402
from app.services.visual_metrics_service import VisualMetricsResult  # noqa: E402


def _make_png(color: tuple[int, int, int] = (45, 145, 65), size: tuple[int, int] = (240, 240)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _metrics_ok(disc: float, green: float, lesions: int = 6) -> VisualMetricsResult:
    return VisualMetricsResult(
        available=True,
        status="ok",
        reason=None,
        warnings=(),
        leaf_mask_coverage=0.45,
        green_tissue_ratio=green,
        discolored_area_pct=disc,
        lesion_region_count=lesions,
        mean_brightness=125.0,
        blur_score=700.0,
        shadow_ratio_in_mask=0.05,
        unclassified_ratio_in_mask=0.05,
    )


def _pred(
    *,
    cls_name: str = "Tomato___Early_blight",
    plant: str = "Tomato",
    disease: str = "Early Blight",
    status: str = "above_threshold",
    is_healthy: bool = False,
    ood_available: bool = True,
    ood_status: str = "in_distribution",
    is_ood: bool | None = False,
    is_uncertain: bool = False,
) -> dict:
    if ood_status == "out_of_distribution":
        return {
            "prediction_status": "out_of_distribution",
            "diagnosis_available": False,
            "supported_crops": ["Tomato", "Potato", "Bell Pepper"],
            "predicted_class": None,
            "plant_name": None,
            "disease_name": None,
            "is_healthy": None,
            "confidence_percent": None,
            "top_k": [],
            "uncertainty": {"status": "out_of_distribution", "is_uncertain": True, "threshold": 0.7},
            "ood": {
                "available": True,
                "status": "out_of_distribution",
                "is_ood": True,
                "score": -2000.0,
                "threshold": -1160.84,
                "method": "relative_mahalanobis",
                "calibration_operating_point": "99_id_tpr",
            },
            "inference_time_ms": 10.0,
            "model": {"arch": "efficientnet_b0", "num_classes": 15, "device": "cpu"},
        }
    return {
        "prediction_status": status,
        "diagnosis_available": True,
        "supported_crops": ["Tomato", "Potato", "Bell Pepper"],
        "predicted_class": cls_name,
        "plant_name": plant,
        "disease_name": disease,
        "is_healthy": is_healthy,
        "confidence_percent": 55.0 if is_uncertain else 96.0,
        "top_k": [],
        "uncertainty": {"status": status, "is_uncertain": is_uncertain, "threshold": 0.7},
        "ood": {
            "available": ood_available,
            "status": ood_status,
            "is_ood": is_ood,
            "score": -300.0 if ood_available else None,
            "threshold": -1160.84 if ood_available else None,
            "method": "relative_mahalanobis",
            "calibration_operating_point": "99_id_tpr",
        },
        "inference_time_ms": 10.0,
        "model": {"arch": "efficientnet_b0", "num_classes": 15, "device": "cpu"},
    }


class _FakeUploadFile:
    def __init__(self, data: bytes, filename: str = "leaf.png", content_type: str = "image/png") -> None:
        self._data = data
        self.filename = filename
        self.content_type = content_type

    async def read(self) -> bytes:
        return self._data


class _FakeGemini:
    def __init__(self, payload: dict) -> None:
        self.is_configured = True
        self._payload = payload

    def analyze_image(self, image_bytes: bytes) -> dict:
        raw = self._payload
        ood_status = (raw.get("ood") or {}).get("status")
        if ood_status == "out_of_distribution":
            return {
                "provider": "gemini_vision",
                "assessment_status": "non_plant",
                "prediction_status": "out_of_distribution",
                "diagnosis_available": False,
                "is_plant_leaf": False,
                "plant_name": None,
                "possible_species": None,
                "crop_type": None,
                "visible_symptoms": [],
                "possible_condition": None,
                "disease_name": None,
                "predicted_class": None,
                "matched_kb_class": None,
                "is_healthy": None,
                "certainty": "high",
                "explanation": "Not a plant leaf.",
                "image_quality_sufficient": True,
                "quality_issues": [],
                "inconclusive": False,
                "retake_guidance": None,
                "treatment_text_blocked": False,
                "confidence_percent": None,
                "top_k": [],
                "uncertainty": {"status": "out_of_distribution", "is_uncertain": True, "certainty": "high", "threshold": None, "threshold_type": "qualitative_gemini_certainty", "note": "Non-plant"},
                "inference_time_ms": 10.0,
                "model": {"arch": "gemini_vision (gemini-3.5-flash-lite)", "provider": "gemini_vision", "num_classes": 0, "device": "cloud_api"},
            }
        is_uncertain = (
            raw.get("prediction_status") == "uncertain"
            or (raw.get("uncertainty") or {}).get("is_uncertain") is True
            or ood_status == "unavailable"
        )
        certainty = "low" if is_uncertain else "high"
        return {
            "provider": "gemini_vision",
            "assessment_status": "inconclusive" if is_uncertain else "assessed",
            "prediction_status": "uncertain" if is_uncertain else "above_threshold",
            "diagnosis_available": not is_uncertain,
            "is_plant_leaf": True,
            "plant_name": raw.get("plant_name"),
            "possible_species": None,
            "crop_type": raw.get("plant_name"),
            "visible_symptoms": [],
            "possible_condition": raw.get("disease_name"),
            "disease_name": raw.get("disease_name"),
            "predicted_class": raw.get("predicted_class"),
            "matched_kb_class": raw.get("predicted_class") if not is_uncertain else None,
            "is_healthy": raw.get("is_healthy"),
            "certainty": certainty,
            "explanation": "Mock Gemini assessment.",
            "image_quality_sufficient": True,
            "quality_issues": [],
            "inconclusive": is_uncertain,
            "retake_guidance": "Retake photo." if is_uncertain else None,
            "treatment_text_blocked": False,
            "confidence_percent": None,
            "top_k": [],
            "uncertainty": {
                "status": "uncertain" if is_uncertain else "above_threshold",
                "is_uncertain": is_uncertain,
                "certainty": certainty,
                "threshold": None,
                "threshold_type": "qualitative_gemini_certainty",
                "note": "Qualitative assessment.",
            },
            "inference_time_ms": 12.0,
            "model": {"arch": "gemini_vision (gemini-3.5-flash-lite)", "provider": "gemini_vision", "num_classes": 0, "device": "cloud_api"},
        }


class _FakeRequest:
    def __init__(self, state: SimpleNamespace) -> None:
        self.app = SimpleNamespace(state=state)


_TEST_USER = AuthenticatedUser(id="google:test-rec", email="rec@example.com", name="Rec Test")


class TestRecoveryApiIntegration(unittest.TestCase):
    def _setup_env(self, tmp: str):
        tmp_path = Path(tmp)
        uploads = tmp_path / "uploads"
        storage = LocalImageStorageService(root_dir=uploads)
        repo = RecoveryRepository(db_path=tmp_path / "verdant.db")
        repo.initialize()
        kb = CareKnowledgeService()
        kb.load()
        rec = RecoveryService(repository=repo, storage=storage)
        return tmp_path, uploads, storage, repo, kb, rec

    def _req(self, rec, kb, inf_payload):
        return _FakeRequest(
            SimpleNamespace(
                recovery_service=rec,
                recovery_error=None,
                care_knowledge_service=kb,
                gemini_service=_FakeGemini(inf_payload),
                gemini_error=None,
            )
        )

    def test_baseline_rejects_ood_uncertain_ood_unavailable_and_healthy(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                _, uploads, _, repo, kb, rec = self._setup_env(tmp)
                plant = create_plant(self._req(rec, kb, _pred()), PlantCreateBody(name="Tomato 1"), user=_TEST_USER)

                bad_cases = [
                    _pred(ood_status="out_of_distribution", is_ood=True),
                    _pred(status="uncertain", is_uncertain=True),
                    _pred(ood_available=False, ood_status="unavailable", is_ood=None),
                    _pred(cls_name="Tomato___healthy", disease="Healthy", is_healthy=True),
                ]
                for idx, payload in enumerate(bad_cases):
                    with self.assertRaises(HTTPException) as ctx:
                        await start_recovery_journey(
                            self._req(rec, kb, payload),
                            Response(),
                            _FakeUploadFile(_make_png((40 + idx, 140, 60))),
                            plant["id"],
                            note="",
                            captured_at=None,
                            idempotency_key=None,
                            user=_TEST_USER,
                        )
                    self.assertEqual(ctx.exception.status_code, 422)

                # Zero files persisted and zero journeys/scans created.
                self.assertEqual(list(p for p in uploads.rglob("*") if p.is_file()), [])
                self.assertEqual(repo.list_journeys(), [])
                self.assertEqual(repo.get_all_referenced_image_paths(), set())

        asyncio.run(_run())

    def test_full_journey_lifecycle_comparison_unverified_diagnosis_change_and_idempotency(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path, uploads, storage, repo, kb, rec = self._setup_env(tmp)
                plant = create_plant(self._req(rec, kb, _pred()), PlantCreateBody(name="Patio Tomato"), user=_TEST_USER)
                base_bytes = _make_png((45, 145, 65))
                fu_imp_bytes = _make_png((46, 150, 66))
                fu_unc_bytes = _make_png((47, 142, 62))
                fu_no_ood_bytes = _make_png((48, 140, 60))
                fu_chg_bytes = _make_png((49, 138, 58))
                fu_ood_bytes = _make_png((50, 130, 50))

                # 1. Start eligible disease journey with Idempotency-Key.
                resp1 = Response()
                with patch(
                    "app.services.recovery_service.analyze_leaf_image_bytes",
                    return_value=_metrics_ok(disc=15.0, green=0.80, lesions=8),
                ):
                    started = await start_recovery_journey(
                        self._req(rec, kb, _pred()),
                        resp1,
                        _FakeUploadFile(base_bytes),
                        plant["id"],
                        note="Day 1 baseline",
                        captured_at=None,
                        idempotency_key="start-k1",
                        user=_TEST_USER,
                    )
                jid = started["journey"]["id"]
                base_scan_id = started["scan"]["id"]
                self.assertEqual(started["comparison"]["status"], "baseline_only")
                self.assertTrue(started["care_guidance"]["available"])
                self.assertNotIn(str(tmp_path), str(started))
                self.assertNotIn("image_rel_path", started["scan"])

                # Replay same Idempotency-Key -> same journey ID + replay header.
                resp_replay = Response()
                replayed = await start_recovery_journey(
                    self._req(rec, kb, _pred()),
                    resp_replay,
                    _FakeUploadFile(base_bytes),
                    plant["id"],
                    note="Day 1 baseline",
                    captured_at=None,
                    idempotency_key="start-k1",
                    user=_TEST_USER,
                )
                self.assertEqual(replayed["journey"]["id"], jid)
                self.assertEqual(resp_replay.headers.get("X-Idempotency-Replayed"), "true")

                # Different image with same Idempotency-Key -> 409 conflict.
                with self.assertRaises(HTTPException) as idem_ctx:
                    await start_recovery_journey(
                        self._req(rec, kb, _pred()),
                        Response(),
                        _FakeUploadFile(fu_imp_bytes),
                        plant["id"],
                        note="Day 1 baseline",
                        captured_at=None,
                        idempotency_key="start-k1",
                        user=_TEST_USER,
                    )
                self.assertEqual(idem_ctx.exception.status_code, 409)

                # Safe image streaming header check.
                img_resp = get_scan_image(self._req(rec, kb, _pred()), base_scan_id, user=_TEST_USER)
                self.assertEqual(img_resp.headers.get("X-Content-Type-Options"), "nosniff")
                self.assertEqual(img_resp.media_type, "image/png")

                # 2. Eligible improvement follow-up via real Phase 3A engine.
                with patch(
                    "app.services.recovery_service.analyze_leaf_image_bytes",
                    return_value=_metrics_ok(disc=8.0, green=0.89, lesions=3),
                ):
                    fu1 = await upload_followup_observation(
                        self._req(rec, kb, _pred()),
                        Response(),
                        jid,
                        _FakeUploadFile(fu_imp_bytes),
                        note="Day 5 check",
                        captured_at=None,
                        same_leaf_confirmed=True,
                        idempotency_key=None,
                        user=_TEST_USER,
                    )
                self.assertEqual(fu1["observation"]["eligibility_status"], "eligible")
                self.assertEqual(fu1["comparison_vs_baseline"]["status"], "visual_improvement_observed")
                self.assertFalse(fu1["comparison_vs_baseline"]["continuity"]["identity_proven"])
                self.assertTrue(fu1["care_guidance"]["available"])

                # Exact duplicate image SHA-256 in same journey -> 409 Conflict.
                with self.assertRaises(HTTPException) as dup_ctx:
                    await upload_followup_observation(
                        self._req(rec, kb, _pred()),
                        Response(),
                        jid,
                        _FakeUploadFile(fu_imp_bytes),
                        note="",
                        captured_at=None,
                        same_leaf_confirmed=True,
                        idempotency_key=None,
                        user=_TEST_USER,
                    )
                self.assertEqual(dup_ctx.exception.status_code, 409)

                # 3. OOD follow-up -> HTTP 422, NEVER persisted.
                count_before_ood = len(repo.get_all_referenced_image_paths())
                with self.assertRaises(HTTPException) as ood_ctx:
                    await upload_followup_observation(
                        self._req(rec, kb, _pred(ood_status="out_of_distribution", is_ood=True)),
                        Response(),
                        jid,
                        _FakeUploadFile(fu_ood_bytes),
                        note="",
                        captured_at=None,
                        same_leaf_confirmed=None,
                        idempotency_key=None,
                        user=_TEST_USER,
                    )
                self.assertEqual(ood_ctx.exception.status_code, 422)
                self.assertEqual(len(repo.get_all_referenced_image_paths()), count_before_ood)

                # 4. Uncertain follow-up -> stored unverified, care withheld, inconclusive.
                with patch(
                    "app.services.recovery_service.analyze_leaf_image_bytes",
                    return_value=_metrics_ok(disc=5.0, green=0.92, lesions=1),
                ):
                    fu_unc = await upload_followup_observation(
                        self._req(rec, kb, _pred(status="uncertain", is_uncertain=True)),
                        Response(),
                        jid,
                        _FakeUploadFile(fu_unc_bytes),
                        note="",
                        captured_at=None,
                        same_leaf_confirmed=None,
                        idempotency_key=None,
                        user=_TEST_USER,
                    )
                self.assertEqual(fu_unc["observation"]["eligibility_status"], "unverified_uncertain")
                self.assertEqual(fu_unc["comparison_vs_baseline"]["status"], "inconclusive")
                self.assertFalse(fu_unc["care_guidance"]["available"])

                # 5. Low-certainty / unverified follow-up -> stored unverified, care withheld, inconclusive.
                with patch(
                    "app.services.recovery_service.analyze_leaf_image_bytes",
                    return_value=_metrics_ok(disc=4.0, green=0.93, lesions=1),
                ):
                    fu_no_ood = await upload_followup_observation(
                        self._req(rec, kb, _pred(ood_available=False, ood_status="unavailable", is_ood=None)),
                        Response(),
                        jid,
                        _FakeUploadFile(fu_no_ood_bytes),
                        note="",
                        captured_at=None,
                        same_leaf_confirmed=None,
                        idempotency_key=None,
                        user=_TEST_USER,
                    )
                self.assertEqual(fu_no_ood["observation"]["eligibility_status"], "unverified_uncertain")
                self.assertEqual(fu_no_ood["comparison_vs_baseline"]["status"], "inconclusive")
                self.assertFalse(fu_no_ood["care_guidance"]["available"])

                # 6. Diagnosis change follow-up -> inconclusive diagnosis_changed,
                # baseline preserved, AND care guidance withheld & persisted as unavailable.
                with patch(
                    "app.services.recovery_service.analyze_leaf_image_bytes",
                    return_value=_metrics_ok(disc=6.0, green=0.90, lesions=2),
                ):
                    fu_chg = await upload_followup_observation(
                        self._req(rec, kb, _pred(cls_name="Tomato___Late_blight", disease="Late Blight")),
                        Response(),
                        jid,
                        _FakeUploadFile(fu_chg_bytes),
                        note="",
                        captured_at=None,
                        same_leaf_confirmed=True,
                        idempotency_key=None,
                        user=_TEST_USER,
                    )
                self.assertEqual(fu_chg["comparison_vs_baseline"]["status"], "inconclusive")
                self.assertTrue(fu_chg["comparison_vs_baseline"]["diagnosis_changed"])
                self.assertIn("diagnosis_changed", fu_chg["comparison_vs_baseline"]["warnings"])
                self.assertEqual(fu_chg["journey"]["baseline_class"], "Tomato___Early_blight")
                self.assertFalse(fu_chg["care_guidance"]["available"])
                self.assertEqual(fu_chg["care_guidance"]["status"], "not_eligible")
                self.assertEqual(fu_chg["care_guidance"]["reason"], "diagnosis_changed")
                self.assertFalse(fu_chg["scan"]["care_guidance_summary"]["available"])
                self.assertEqual(fu_chg["scan"]["care_guidance_summary"]["reason"], "diagnosis_changed")

                # 7. Care note + complete/resume + reject follow-up on completed journey.
                add_care_note(self._req(rec, kb, _pred()), jid, CareNoteCreateBody(note="Applied mulch"), user=_TEST_USER)
                done_j = update_journey_status(self._req(rec, kb, _pred()), jid, JourneyStatusBody(status="completed"), user=_TEST_USER)
                self.assertEqual(done_j["status"], "completed")
                with self.assertRaises(HTTPException) as comp_ctx:
                    await upload_followup_observation(
                        self._req(rec, kb, _pred()),
                        Response(),
                        jid,
                        _FakeUploadFile(_make_png((55, 130, 55))),
                        note="",
                        captured_at=None,
                        same_leaf_confirmed=None,
                        idempotency_key=None,
                        user=_TEST_USER,
                    )
                self.assertEqual(comp_ctx.exception.status_code, 409)

                # Timeline integrity & plant deletion retains scan rows + files.
                detail = get_journey_detail(self._req(rec, kb, _pred()), jid, user=_TEST_USER)
                self.assertEqual(len(detail["observations"]), 5)
                self.assertEqual(len(detail["care_notes"]), 1)
                del_res = delete_plant(self._req(rec, kb, _pred()), plant["id"], user=_TEST_USER)
                self.assertEqual(del_res["retained_scans"], 5)
                self.assertEqual(del_res["removed_journeys"], 1)
                # All 5 stored images remain on disk after plant deletion.
                self.assertEqual(len(repo.get_all_referenced_image_paths()), 5)
                for rel in repo.get_all_referenced_image_paths():
                    self.assertTrue(storage.exists(rel))
                self.assertEqual(len([p for p in uploads.rglob("*") if p.is_file()]), 5)

        asyncio.run(_run())

    def test_mime_mismatch_returns_422_and_captured_at_validation(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                _, uploads, _, repo, kb, rec = self._setup_env(tmp)
                plant = create_plant(self._req(rec, kb, _pred()), PlantCreateBody(name="Tomato Time"), user=_TEST_USER)

                # PNG bytes declared as image/jpeg -> HTTP 422, zero disk/DB writes.
                with self.assertRaises(HTTPException) as mime_ctx:
                    await start_recovery_journey(
                        self._req(rec, kb, _pred()),
                        Response(),
                        _FakeUploadFile(_make_png((45, 145, 65)), content_type="image/jpeg"),
                        plant["id"],
                        note="",
                        captured_at=None,
                        idempotency_key=None,
                        user=_TEST_USER,
                    )
                self.assertEqual(mime_ctx.exception.status_code, 422)
                self.assertEqual([p for p in uploads.rglob("*") if p.is_file()], [])

                # Invalid captured_at -> HTTP 400.
                for bad_ts in ("yesterday", "2026-1-5", "not-a-date"):
                    with self.assertRaises(HTTPException) as ts_ctx:
                        await start_recovery_journey(
                            self._req(rec, kb, _pred()),
                            Response(),
                            _FakeUploadFile(_make_png((45, 145, 65))),
                            plant["id"],
                            note="",
                            captured_at=bad_ts,
                            idempotency_key=None,
                            user=_TEST_USER,
                        )
                    self.assertEqual(ts_ctx.exception.status_code, 400)

                # Valid timezone-aware captured_at normalized to UTC ISO-8601.
                with patch(
                    "app.services.recovery_service.analyze_leaf_image_bytes",
                    return_value=_metrics_ok(disc=14.0, green=0.82),
                ):
                    started = await start_recovery_journey(
                        self._req(rec, kb, _pred()),
                        Response(),
                        _FakeUploadFile(_make_png((45, 145, 65))),
                        plant["id"],
                        note="",
                        captured_at="2026-12-26T15:30:00+05:30",
                        idempotency_key=None,
                        user=_TEST_USER,
                    )
                self.assertEqual(started["scan"]["captured_at"], "2026-12-26T10:00:00Z")
                self.assertEqual(started["baseline_observation"]["observed_at"], "2026-12-26T10:00:00Z")
                self.assertEqual(len(repo.list_journeys(owner_id=_TEST_USER.id)), 1)

        asyncio.run(_run())

    def test_db_failure_rolls_back_written_image_file(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                _, uploads, _, repo, kb, rec = self._setup_env(tmp)
                plant = create_plant(self._req(rec, kb, _pred()), PlantCreateBody(name="Tomato Rollback"), user=_TEST_USER)
                with patch.object(
                    repo, "create_journey_with_baseline", side_effect=sqlite3.OperationalError("db write failed")
                ):
                    with self.assertRaises(sqlite3.OperationalError):
                        await start_recovery_journey(
                            self._req(rec, kb, _pred()),
                            Response(),
                            _FakeUploadFile(_make_png((45, 145, 65))),
                            plant["id"],
                            note="",
                            captured_at=None,
                            idempotency_key=None,
                            user=_TEST_USER,
                        )
                # Newly written image file MUST be rolled back / unlinked!
                self.assertEqual([p for p in uploads.rglob("*") if p.is_file()], [])
                self.assertEqual(repo.list_journeys(), [])

        asyncio.run(_run())

    def test_followup_continuity_unverified_mismatch_and_explicit_different_leaf(self) -> None:
        import cv2
        import numpy as np

        def _textured_leaf(axes: tuple[int, int]) -> bytes:
            rng = np.random.default_rng(7)
            img = np.full((240, 240, 3), 220, dtype=np.uint8)
            mask = np.zeros((240, 240), dtype=np.uint8)
            cv2.ellipse(mask, (120, 120), axes, 0, 0, 360, 255, -1)
            noise = rng.integers(-22, 23, size=(240, 240), dtype=np.int16)
            leaf = np.stack(
                [
                    np.clip(55 + noise // 2, 20, 140).astype(np.uint8),
                    np.clip(145 + noise, 60, 230).astype(np.uint8),
                    np.clip(60 + noise // 2, 20, 140).astype(np.uint8),
                ],
                axis=-1,
            )
            img[mask > 0] = leaf[mask > 0]
            buf = BytesIO()
            Image.fromarray(img).save(buf, format="PNG")
            return buf.getvalue()

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                _, _, _, _, kb, rec = self._setup_env(tmp)
                plant = create_plant(self._req(rec, kb, _pred()), PlantCreateBody(name="Continuity Tomato"), user=_TEST_USER)
                round_bytes = _textured_leaf((65, 62))
                round_bytes_2 = _textured_leaf((64, 60))
                narrow_bytes = _textured_leaf((95, 32))

                with patch(
                    "app.services.recovery_service.analyze_leaf_image_bytes",
                    return_value=_metrics_ok(disc=18.0, green=0.76, lesions=9),
                ):
                    started = await start_recovery_journey(
                        self._req(rec, kb, _pred()),
                        Response(),
                        _FakeUploadFile(round_bytes),
                        plant["id"],
                        note="Baseline",
                        captured_at=None,
                        idempotency_key=None,
                        user=_TEST_USER,
                    )
                jid = started["journey"]["id"]

                # Omitting same_leaf_confirmed -> fails closed to inconclusive.
                with patch(
                    "app.services.recovery_service.analyze_leaf_image_bytes",
                    return_value=_metrics_ok(disc=6.0, green=0.91, lesions=2),
                ):
                    fu_unv = await upload_followup_observation(
                        self._req(rec, kb, _pred()),
                        Response(),
                        jid,
                        _FakeUploadFile(round_bytes_2),
                        note="Unconfirmed",
                        captured_at=None,
                        same_leaf_confirmed=None,
                        idempotency_key="fu-cont-k1",
                        user=_TEST_USER,
                    )
                self.assertEqual(fu_unv["comparison_vs_baseline"]["status"], "inconclusive")
                self.assertIn("leaf_continuity_unverified", fu_unv["comparison_vs_baseline"]["warnings"])
                self.assertFalse(fu_unv["comparison_vs_baseline"]["continuity"]["identity_proven"])

                # Same Idempotency-Key with changed same_leaf_confirmed -> HTTP 409.
                with self.assertRaises(HTTPException) as idem_ctx:
                    await upload_followup_observation(
                        self._req(rec, kb, _pred()),
                        Response(),
                        jid,
                        _FakeUploadFile(round_bytes_2),
                        note="Unconfirmed",
                        captured_at=None,
                        same_leaf_confirmed=True,
                        idempotency_key="fu-cont-k1",
                        user=_TEST_USER,
                    )
                self.assertEqual(idem_ctx.exception.status_code, 409)

                # Different leaf silhouette even when same_leaf_confirmed=True -> inconclusive.
                with patch(
                    "app.services.recovery_service.analyze_leaf_image_bytes",
                    return_value=_metrics_ok(disc=5.0, green=0.92, lesions=1),
                ):
                    fu_mis = await upload_followup_observation(
                        self._req(rec, kb, _pred()),
                        Response(),
                        jid,
                        _FakeUploadFile(narrow_bytes),
                        note="Different shape",
                        captured_at=None,
                        same_leaf_confirmed=True,
                        idempotency_key=None,
                        user=_TEST_USER,
                    )
                self.assertEqual(fu_mis["comparison_vs_baseline"]["status"], "inconclusive")
                self.assertIn("possible_different_leaf_or_view", fu_mis["comparison_vs_baseline"]["warnings"])
                self.assertFalse(fu_mis["comparison_vs_baseline"]["continuity"]["identity_proven"])

                # Explicit same_leaf_confirmed=False -> inconclusive.
                other_bytes = _textured_leaf((63, 58))
                with patch(
                    "app.services.recovery_service.analyze_leaf_image_bytes",
                    return_value=_metrics_ok(disc=4.0, green=0.93, lesions=1),
                ):
                    fu_diff = await upload_followup_observation(
                        self._req(rec, kb, _pred()),
                        Response(),
                        jid,
                        _FakeUploadFile(other_bytes),
                        note="Different leaf",
                        captured_at=None,
                        same_leaf_confirmed=False,
                        idempotency_key=None,
                        user=_TEST_USER,
                    )
                self.assertEqual(fu_diff["comparison_vs_baseline"]["status"], "inconclusive")
                self.assertIn("different_leaf_or_view_reported", fu_diff["comparison_vs_baseline"]["warnings"])

        asyncio.run(_run())

    def test_lifespan_db_failure_exposes_health_fields_and_preserves_validate(self) -> None:
        async def _run() -> None:
            with (
                patch("app.main.CareKnowledgeService.load"),
                patch("app.main.RecoveryRepository.initialize", side_effect=sqlite3.OperationalError("locked")),
            ):
                async with lifespan(app):
                    h = health_check()
                    self.assertEqual(h["provider"], "gemini_vision")
                    self.assertIn("gemini_configured", h)
                    self.assertIn("scanner_ready", h)
                    self.assertIn("kb_loaded", h)
                    self.assertFalse(h["db_ready"])
                    self.assertIn("locked", h["db_error"])

                    val = await validate_plant_image(_FakeUploadFile(_make_png()), user=_TEST_USER)
                    self.assertTrue(val["image_quality"]["valid"])

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
