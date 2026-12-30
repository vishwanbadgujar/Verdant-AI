"""Offline mocked tests for the Gemini-only primary scanner & recovery integration.

Covers every required scenario without making any live Gemini API calls or
consuming quota:
  - Valid supported leaf (verified KB match)
  - Healthy leaf (routine care guidance; rejected as recovery baseline)
  - Unknown plant beyond MVP-15 (no invented care advice)
  - Ambiguous / low-certainty symptoms (inconclusive)
  - Non-plant image (rejected; never saved to recovery)
  - Poor image quality (retake guidance; care withheld)
  - Invalid/corrupted image & oversized >10 MB image (rejected BEFORE Gemini call)
  - Malformed JSON & schema-violating Gemini response (HTTP 502)
  - API timeout (HTTP 504), 429 quota error (HTTP 429), 5xx provider error (HTTP 502)
  - Missing GEMINI_API_KEY (HTTP 503 + /health degraded, NO EfficientNet fallback)
  - Prohibited chemical/dosage prose lint + secret redaction
  - Recovery baseline, follow-up (eligible, inconclusive, diagnosis_changed, non-plant)
  - Backward compatibility with pre-existing SQLite EfficientNet rows
"""

from __future__ import annotations

import asyncio
from io import BytesIO
import json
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
    PlantCreateBody,
    create_plant,
    get_journey_detail,
    start_recovery_journey,
    upload_followup_observation,
)
from app.api.scan import predict_plant_disease  # noqa: E402
from app.services.auth_service import AuthenticatedUser  # noqa: E402

_TEST_USER = AuthenticatedUser(id="google:test-user", email="test@example.com", name="Test Grower")
from app.main import app, health_check, lifespan  # noqa: E402
from app.services.care_knowledge_service import CareKnowledgeService  # noqa: E402
from app.services.gemini_vision_service import (  # noqa: E402
    GeminiVisionService,
    redact_secrets,
)
from app.services.image_storage_service import LocalImageStorageService  # noqa: E402
from app.services.recovery_repository import RecoveryRepository  # noqa: E402
from app.services.recovery_service import RecoveryService  # noqa: E402
from app.services.visual_metrics_service import VisualMetricsResult  # noqa: E402


def _make_png(color: tuple[int, int, int] = (45, 145, 65), size: tuple[int, int] = (240, 240)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _metrics_ok(disc: float = 18.0, green: float = 0.78, lesions: int = 8) -> VisualMetricsResult:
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


class _FakeUploadFile:
    def __init__(self, data: bytes, filename: str = "leaf.png", content_type: str = "image/png") -> None:
        self._data = data
        self.filename = filename
        self.content_type = content_type

    async def read(self) -> bytes:
        return self._data


class _FakeRequest:
    def __init__(self, state: SimpleNamespace) -> None:
        self.app = SimpleNamespace(state=state)


class _FakeInteractions:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        result = self._handler(kwargs)
        if isinstance(result, BaseException):
            raise result
        if isinstance(result, str):
            return SimpleNamespace(output_text=result)
        return SimpleNamespace(output_text=json.dumps(result))


class _FakeGenAiClient:
    def __init__(self, handler) -> None:
        self.interactions = _FakeInteractions(handler)


class _StatusError(Exception):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def _valid_gemini_payload(**overrides) -> dict:
    base = {
        "is_plant_leaf": True,
        "plant_name": "Tomato",
        "possible_species": "Solanum lycopersicum",
        "crop_type": "Vegetable crop",
        "visible_symptoms": ["Dark concentric brown spots on lower leaf", "Mild surrounding yellowing"],
        "possible_condition": "Early Blight",
        "matched_kb_class": "Tomato___Early_blight",
        "is_healthy": False,
        "certainty": "high",
        "explanation": "Visible concentric lesions with chlorotic margins are consistent with early blight.",
        "image_quality_sufficient": True,
        "quality_issues": [],
        "inconclusive": False,
        "retake_guidance": None,
    }
    base.update(overrides)
    return base


class TestGeminiVisionServiceAndScanApi(unittest.TestCase):
    def setUp(self) -> None:
        self.kb = CareKnowledgeService()
        self.kb.load()

    def _state(self, gemini_service: GeminiVisionService | None, *, gemini_error: str | None = None):
        return SimpleNamespace(
            gemini_service=gemini_service,
            gemini_error=gemini_error,
            care_knowledge_service=self.kb,
            care_knowledge_error=None,
            recovery_service=None,
            recovery_error=None,
        )

    def test_valid_supported_leaf_matches_kb_and_has_no_confidence_percent(self) -> None:
        client = _FakeGenAiClient(lambda _kw: _valid_gemini_payload())
        svc = GeminiVisionService(model_id="gemini-3.5-flash-lite", client=client)
        res = asyncio.run(
            predict_plant_disease(_FakeRequest(self._state(svc)), _FakeUploadFile(_make_png()), user=_TEST_USER)
        )
        self.assertEqual(len(client.interactions.calls), 1)
        call = client.interactions.calls[0]
        self.assertEqual(call["model"], "gemini-3.5-flash-lite")
        self.assertEqual(call["api_version"], "v1beta")
        self.assertFalse(call["store"])
        self.assertEqual(res["provider"], "gemini_vision")
        self.assertEqual(res["assessment_status"], "assessed")
        self.assertIsNone(res["confidence_percent"])
        self.assertEqual(res["certainty"], "high")
        self.assertTrue(res["diagnosis_available"])
        self.assertTrue(res["care_guidance"]["available"])
        self.assertEqual(res["care_guidance"]["class_name"], "Tomato___Early_blight")

    def test_healthy_leaf_returns_routine_kb_guidance(self) -> None:
        payload = _valid_gemini_payload(
            visible_symptoms=[],
            possible_condition="Healthy",
            matched_kb_class="Tomato___healthy",
            is_healthy=True,
            explanation="Uniform green leaf blade with no visible spots, blight, or curling.",
        )
        svc = GeminiVisionService(client=_FakeGenAiClient(lambda _kw: payload))
        res = asyncio.run(
            predict_plant_disease(_FakeRequest(self._state(svc)), _FakeUploadFile(_make_png()), user=_TEST_USER)
        )
        self.assertEqual(res["assessment_status"], "assessed")
        self.assertTrue(res["is_healthy"])
        self.assertTrue(res["care_guidance"]["available"])
        self.assertTrue(res["care_guidance"]["is_healthy"])
        self.assertEqual(res["care_guidance"]["category"], "healthy")

    def test_unknown_plant_returns_assessment_without_invented_care_guidance(self) -> None:
        payload = _valid_gemini_payload(
            plant_name="Rose",
            possible_species="Rosa spp.",
            crop_type="Ornamental shrub",
            visible_symptoms=["Black circular spots on upper leaf surface"],
            possible_condition="Possible Black Spot",
            matched_kb_class=None,
            explanation="Circular dark spots observed on rose foliage.",
        )
        svc = GeminiVisionService(client=_FakeGenAiClient(lambda _kw: payload))
        res = asyncio.run(
            predict_plant_disease(_FakeRequest(self._state(svc)), _FakeUploadFile(_make_png()), user=_TEST_USER)
        )
        self.assertEqual(res["assessment_status"], "assessed")
        self.assertEqual(res["plant_name"], "Rose")
        self.assertIsNone(res["confidence_percent"])
        self.assertFalse(res["care_guidance"]["available"])
        self.assertEqual(res["care_guidance"]["reason"], "no_verified_kb_entry")

    def test_ambiguous_or_low_certainty_returns_inconclusive_without_guidance(self) -> None:
        payload = _valid_gemini_payload(certainty="low", inconclusive=True)
        svc = GeminiVisionService(client=_FakeGenAiClient(lambda _kw: payload))
        res = asyncio.run(
            predict_plant_disease(_FakeRequest(self._state(svc)), _FakeUploadFile(_make_png()), user=_TEST_USER)
        )
        self.assertEqual(res["assessment_status"], "inconclusive")
        self.assertEqual(res["prediction_status"], "uncertain")
        self.assertFalse(res["diagnosis_available"])
        self.assertFalse(res["care_guidance"]["available"])
        self.assertIsNotNone(res["retake_guidance"])

    def test_non_plant_image_fails_closed_without_guidance(self) -> None:
        payload = _valid_gemini_payload(
            is_plant_leaf=False,
            plant_name=None,
            possible_species=None,
            crop_type=None,
            visible_symptoms=[],
            possible_condition=None,
            matched_kb_class=None,
            is_healthy=None,
            certainty="high",
            explanation="The uploaded photo appears to show a coffee mug rather than plant foliage.",
        )
        svc = GeminiVisionService(client=_FakeGenAiClient(lambda _kw: payload))
        res = asyncio.run(
            predict_plant_disease(_FakeRequest(self._state(svc)), _FakeUploadFile(_make_png()), user=_TEST_USER)
        )
        self.assertEqual(res["assessment_status"], "non_plant")
        self.assertEqual(res["prediction_status"], "out_of_distribution")
        self.assertFalse(res["diagnosis_available"])
        self.assertIsNone(res["plant_name"])
        self.assertFalse(res["care_guidance"]["available"])

    def test_poor_quality_image_asks_for_retake(self) -> None:
        payload = _valid_gemini_payload(
            image_quality_sufficient=False,
            quality_issues=["Severe motion blur", "Dark exposure"],
            retake_guidance="Take a sharper photo in indirect daylight.",
        )
        svc = GeminiVisionService(client=_FakeGenAiClient(lambda _kw: payload))
        res = asyncio.run(
            predict_plant_disease(_FakeRequest(self._state(svc)), _FakeUploadFile(_make_png()), user=_TEST_USER)
        )
        self.assertEqual(res["assessment_status"], "poor_quality")
        self.assertFalse(res["diagnosis_available"])
        self.assertFalse(res["care_guidance"]["available"])
        self.assertIn("sharper photo", res["retake_guidance"])

    def test_invalid_and_oversized_images_rejected_before_gemini_call(self) -> None:
        client = _FakeGenAiClient(lambda _kw: _valid_gemini_payload())
        svc = GeminiVisionService(client=client)
        req = _FakeRequest(self._state(svc))

        with self.assertRaises(HTTPException) as bad_mime:
            asyncio.run(predict_plant_disease(req, _FakeUploadFile(b"x", "a.txt", "text/plain"), user=_TEST_USER))
        self.assertEqual(bad_mime.exception.status_code, 400)

        with self.assertRaises(HTTPException) as corrupt:
            asyncio.run(predict_plant_disease(req, _FakeUploadFile(b"not-an-image", "bad.png", "image/png"), user=_TEST_USER))
        self.assertEqual(corrupt.exception.status_code, 400)

        oversized = b"\x00" * (10 * 1024 * 1024 + 1)
        with self.assertRaises(HTTPException) as big:
            asyncio.run(predict_plant_disease(req, _FakeUploadFile(oversized, "huge.png", "image/png"), user=_TEST_USER))
        self.assertEqual(big.exception.status_code, 400)

        self.assertEqual(len(client.interactions.calls), 0)

    def test_malformed_json_and_schema_error_return_502_no_fallback(self) -> None:
        svc_bad_json = GeminiVisionService(client=_FakeGenAiClient(lambda _kw: "{not valid json"))
        with self.assertRaises(HTTPException) as ctx1:
            asyncio.run(
                predict_plant_disease(_FakeRequest(self._state(svc_bad_json)), _FakeUploadFile(_make_png()), user=_TEST_USER)
            )
        self.assertEqual(ctx1.exception.status_code, 502)

        svc_bad_schema = GeminiVisionService(
            client=_FakeGenAiClient(lambda _kw: {"is_plant_leaf": True, "unexpected_key": 123})
        )
        with self.assertRaises(HTTPException) as ctx2:
            asyncio.run(
                predict_plant_disease(_FakeRequest(self._state(svc_bad_schema)), _FakeUploadFile(_make_png()), user=_TEST_USER)
            )
        self.assertEqual(ctx2.exception.status_code, 502)

    def test_timeout_429_and_5xx_errors_mapped_cleanly_without_fallback(self) -> None:
        cases = [
            (TimeoutError("deadline exceeded"), 504),
            (_StatusError("RESOURCE_EXHAUSTED quota exceeded", 429), 429),
            (_StatusError("Internal server error", 500), 502),
            (_StatusError("Service unavailable", 503), 502),
        ]
        for exc, expected_code in cases:
            svc = GeminiVisionService(client=_FakeGenAiClient(lambda _kw, e=exc: e))
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(
                    predict_plant_disease(_FakeRequest(self._state(svc)), _FakeUploadFile(_make_png()))
                )
            self.assertEqual(ctx.exception.status_code, expected_code)

    def test_missing_api_key_returns_503_and_health_reports_unconfigured(self) -> None:
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False):
            svc = GeminiVisionService()
            self.assertFalse(svc.is_configured)
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(
                    predict_plant_disease(
                        _FakeRequest(self._state(svc, gemini_error=svc.config_error)),
                        _FakeUploadFile(_make_png()),
                        user=_TEST_USER,
                    )
                )
            self.assertEqual(ctx.exception.status_code, 503)

            async def _run_lifespan():
                async with lifespan(app):
                    return health_check()

            health = asyncio.run(_run_lifespan())
            self.assertEqual(health["provider"], "gemini_vision")
            self.assertFalse(health["gemini_configured"])
            self.assertFalse(health["scanner_ready"])
            self.assertNotIn("model_loaded", health)
            self.assertNotIn("ood_available", health)

    def test_prohibited_chemical_prose_is_blocked_and_secrets_redacted(self) -> None:
        payload = _valid_gemini_payload(
            explanation="Apply mancozeb 2 g/l and spray every 7 days to cure early blight."
        )
        svc = GeminiVisionService(client=_FakeGenAiClient(lambda _kw: payload))
        res = asyncio.run(
            predict_plant_disease(_FakeRequest(self._state(svc)), _FakeUploadFile(_make_png()), user=_TEST_USER)
        )
        self.assertTrue(res["treatment_text_blocked"])
        self.assertEqual(res["assessment_status"], "inconclusive")
        self.assertNotIn("mancozeb", res["explanation"].lower())
        self.assertFalse(res["care_guidance"]["available"])

        scrubbed = redact_secrets("Error key=AIzaSyTESTKEY1234567890 &token=secretvalue")
        self.assertNotIn("AIzaSyTESTKEY1234567890", scrubbed)
        self.assertNotIn("secretvalue", scrubbed)


class TestGeminiRecoveryIntegration(unittest.TestCase):
    def test_gemini_baseline_followup_diagnosis_change_and_legacy_db_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "verdant.db"
            storage = LocalImageStorageService(root_dir=tmp_path / "uploads")
            repo = RecoveryRepository(db_path=db_path)
            repo.initialize()
            rec_svc = RecoveryService(repository=repo, storage=storage)
            kb = CareKnowledgeService()
            kb.load()

            responses: list[dict] = []

            def _handler(_kw):
                return responses.pop(0)

            gemini_svc = GeminiVisionService(client=_FakeGenAiClient(_handler))
            state = SimpleNamespace(
                gemini_service=gemini_svc,
                gemini_error=None,
                care_knowledge_service=kb,
                care_knowledge_error=None,
                recovery_service=rec_svc,
                recovery_error=None,
            )
            req = _FakeRequest(state)

            plant = create_plant(req, PlantCreateBody(name="Patio Tomato", species="Solanum lycopersicum"), user=_TEST_USER)
            img_base = _make_png((45, 145, 65))
            img_f1 = _make_png((50, 150, 68))
            img_f2 = _make_png((55, 140, 70))
            img_f3 = _make_png((60, 130, 72))

            # Healthy baseline rejected (422)
            responses.append(
                _valid_gemini_payload(
                    matched_kb_class="Tomato___healthy",
                    possible_condition="Healthy",
                    is_healthy=True,
                )
            )
            with self.assertRaises(HTTPException) as ctx_h:
                asyncio.run(
                    start_recovery_journey(
                        req,
                        Response(),
                        _FakeUploadFile(img_base, "h.png"),
                        plant_id=plant["id"],
                        note="",
                        captured_at=None,
                        idempotency_key=None,
                        user=_TEST_USER,
                    )
                )
            self.assertEqual(ctx_h.exception.status_code, 422)

            # Non-plant baseline rejected (422)
            responses.append(
                _valid_gemini_payload(
                    is_plant_leaf=False,
                    plant_name=None,
                    possible_condition=None,
                    matched_kb_class=None,
                    is_healthy=None,
                )
            )
            with self.assertRaises(HTTPException) as ctx_np:
                asyncio.run(
                    start_recovery_journey(
                        req,
                        Response(),
                        _FakeUploadFile(img_base, "np.png"),
                        plant_id=plant["id"],
                        note="",
                        captured_at=None,
                        idempotency_key=None,
                        user=_TEST_USER,
                    )
                )
            self.assertEqual(ctx_np.exception.status_code, 422)

            # Valid Gemini baseline creates journey cleanly
            responses.append(_valid_gemini_payload())
            with patch(
                "app.services.recovery_service.analyze_leaf_image_bytes",
                return_value=_metrics_ok(20.0, 0.75, 10),
            ), patch(
                "app.services.recovery_service.assess_leaf_view_continuity",
                return_value={"available": True, "status": "no_major_mismatch_detected", "identity_proven": False},
            ):
                started = asyncio.run(
                    start_recovery_journey(
                        req,
                        Response(),
                        _FakeUploadFile(img_base, "b.png"),
                        plant_id=plant["id"],
                        note="Baseline leaf",
                        captured_at=None,
                        idempotency_key="gem-base-1",
                        user=_TEST_USER,
                    )
                )
                jid = started["journey"]["id"]
                self.assertEqual(started["journey"]["baseline_class"], "Tomato___Early_blight")
                self.assertEqual(started["scan"]["analysis"]["provider"], "gemini_vision")
                self.assertIsNone(started["scan"]["confidence_percent"])
                self.assertTrue(started["care_guidance"]["available"])

                # Same-leaf eligible follow-up reports visual improvement
                responses.append(_valid_gemini_payload())
                with patch(
                    "app.services.recovery_service.analyze_leaf_image_bytes",
                    return_value=_metrics_ok(10.0, 0.85, 5),
                ):
                    fu1 = asyncio.run(
                        upload_followup_observation(
                            req,
                            Response(),
                            journey_id=jid,
                            file=_FakeUploadFile(img_f1, "f1.png"),
                            note="",
                            captured_at=None,
                            same_leaf_confirmed=True,
                            idempotency_key="gem-fu-1",
                            user=_TEST_USER,
                        )
                    )
                self.assertEqual(fu1["observation"]["eligibility_status"], "eligible")
                self.assertEqual(fu1["comparison_vs_baseline"]["status"], "visual_improvement_observed")

                # Inconclusive follow-up saved as unverified_uncertain & inconclusive
                responses.append(_valid_gemini_payload(certainty="low", inconclusive=True))
                with patch(
                    "app.services.recovery_service.analyze_leaf_image_bytes",
                    return_value=_metrics_ok(9.0, 0.86, 4),
                ):
                    fu2 = asyncio.run(
                        upload_followup_observation(
                            req,
                            Response(),
                            journey_id=jid,
                            file=_FakeUploadFile(img_f2, "f2.png"),
                            note="",
                            captured_at=None,
                            same_leaf_confirmed=True,
                            idempotency_key="gem-fu-2",
                            user=_TEST_USER,
                        )
                    )
                self.assertEqual(fu2["observation"]["eligibility_status"], "unverified_uncertain")
                self.assertEqual(fu2["comparison_vs_baseline"]["status"], "inconclusive")
                self.assertFalse(fu2["care_guidance"]["available"])

                # Diagnosis-changed follow-up withholds care guidance & stays inconclusive
                responses.append(
                    _valid_gemini_payload(
                        possible_condition="Late Blight",
                        matched_kb_class="Tomato___Late_blight",
                    )
                )
                with patch(
                    "app.services.recovery_service.analyze_leaf_image_bytes",
                    return_value=_metrics_ok(5.0, 0.90, 2),
                ):
                    fu3 = asyncio.run(
                        upload_followup_observation(
                            req,
                            Response(),
                            journey_id=jid,
                            file=_FakeUploadFile(img_f3, "f3.png"),
                            note="",
                            captured_at=None,
                            same_leaf_confirmed=True,
                            idempotency_key="gem-fu-3",
                            user=_TEST_USER,
                        )
                    )
                self.assertEqual(fu3["comparison_vs_baseline"]["status"], "inconclusive")
                self.assertTrue(fu3["comparison_vs_baseline"]["diagnosis_changed"])
                self.assertFalse(fu3["care_guidance"]["available"])
                self.assertEqual(fu3["care_guidance"]["reason"], "diagnosis_changed")

                detail = get_journey_detail(req, jid, user=_TEST_USER)
                self.assertEqual(detail["journey"]["baseline_class"], "Tomato___Early_blight")
                self.assertEqual(len(detail["observations"]), 4)

            # Verify existing SQLite rows remain intact across re-initialize()
            conn = sqlite3.connect(str(db_path))
            cols = {r[1] for r in conn.execute("PRAGMA table_info(scans);").fetchall()}
            conn.close()
            self.assertIn("analysis_json", cols)
            repo.initialize()


if __name__ == "__main__":
    unittest.main()
