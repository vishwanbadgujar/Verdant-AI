"""Offline tests for Google Sign-In, opaque SQLite sessions, and user data isolation."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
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

from app.api.auth import (  # noqa: E402
    GoogleSignInBody,
    get_auth_config,
    get_current_user,
    logout,
    sign_in_with_google,
)
from app.api.recovery import (  # noqa: E402
    CareNoteCreateBody,
    JourneyStatusBody,
    PlantCreateBody,
    PlantUpdateBody,
    add_care_note,
    create_plant,
    delete_care_note,
    delete_plant,
    get_journey_detail,
    get_plant_detail,
    get_scan_image,
    list_journeys,
    list_plants,
    list_scans,
    start_recovery_journey,
    update_journey_status,
    update_plant,
    upload_followup_observation,
)
from app.services.auth_service import (  # noqa: E402
    SESSION_COOKIE_NAME,
    AuthenticatedUser,
    AuthConfigurationError,
    AuthTokenError,
    hash_session_token,
    require_authenticated_user,
    verify_google_id_token,
)
from app.services.care_knowledge_service import CareKnowledgeService  # noqa: E402
from app.services.gemini_vision_service import GeminiVisionService  # noqa: E402
from app.services.image_storage_service import LocalImageStorageService  # noqa: E402
from app.services.recovery_repository import RecoveryRepository  # noqa: E402
from app.services.recovery_service import RecoveryService  # noqa: E402
from app.services.visual_metrics_service import VisualMetricsResult  # noqa: E402


def _make_png(color: tuple[int, int, int] = (45, 145, 65)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (240, 240), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _metrics_ok() -> VisualMetricsResult:
    return VisualMetricsResult(
        available=True,
        status="ok",
        reason=None,
        warnings=(),
        leaf_mask_coverage=0.45,
        green_tissue_ratio=0.78,
        discolored_area_pct=18.0,
        lesion_region_count=8,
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
    def __init__(
        self,
        state: SimpleNamespace,
        *,
        cookies: dict[str, str] | None = None,
        scheme: str = "https",
        headers: dict[str, str] | None = None,
        method: str = "GET",
    ) -> None:
        self.app = SimpleNamespace(state=state)
        self.cookies = cookies or {}
        self.url = SimpleNamespace(scheme=scheme)
        self.headers = headers or {}
        self.method = method


class _FakeGeminiClient:
    def __init__(self) -> None:
        import json

        payload = json.dumps(
            {
                "is_plant_leaf": True,
                "plant_name": "Tomato",
                "possible_species": "Solanum lycopersicum",
                "crop_type": "Tomato",
                "visible_symptoms": ["Concentric brown spots"],
                "possible_condition": "Early Blight",
                "matched_kb_class": "Tomato___Early_blight",
                "is_healthy": False,
                "certainty": "high",
                "explanation": "Spots consistent with early blight.",
                "image_quality_sufficient": True,
                "quality_issues": [],
                "inconclusive": False,
                "retake_guidance": None,
            }
        )
        self.interactions = SimpleNamespace(
            create=lambda **_kw: SimpleNamespace(output_text=payload)
        )


def _extract_cookie_value(response: Response, name: str = SESSION_COOKIE_NAME) -> tuple[str, str]:
    header = response.headers.get("set-cookie", "")
    assert f"{name}=" in header, f"Missing cookie {name} in {header!r}"
    first_part = header.split(";", 1)[0]
    return first_part.split("=", 1)[1], header


class TestGoogleTokenVerification(unittest.TestCase):
    def test_valid_token_returns_normalized_user(self) -> None:
        claims = {
            "iss": "https://accounts.google.com",
            "aud": "client-123.apps.googleusercontent.com",
            "sub": "10987654321",
            "email": "Grower@Example.com",
            "email_verified": True,
            "name": "Alex Grower",
            "picture": "https://lh3.googleusercontent.com/avatar.png",
        }
        with patch("app.services.auth_service.google_id_token.verify_oauth2_token", return_value=claims):
            user = verify_google_id_token("dummy.jwt.token", expected_client_id="client-123.apps.googleusercontent.com")
        self.assertEqual(user["id"], "google:10987654321")
        self.assertEqual(user["email"], "grower@example.com")
        self.assertEqual(user["name"], "Alex Grower")

    def test_missing_client_id_unverified_email_wrong_aud_and_bad_issuer_rejected(self) -> None:
        with self.assertRaises(AuthConfigurationError):
            verify_google_id_token("dummy.jwt.token", expected_client_id="")

        bad_cases = [
            {"iss": "https://evil.example", "aud": "cid", "sub": "1", "email": "a@b.com", "email_verified": True},
            {"iss": "https://accounts.google.com", "aud": "other", "sub": "1", "email": "a@b.com", "email_verified": True},
            {"iss": "https://accounts.google.com", "aud": "cid", "sub": "1", "email": "a@b.com", "email_verified": False},
        ]
        for claims in bad_cases:
            with patch("app.services.auth_service.google_id_token.verify_oauth2_token", return_value=claims):
                with self.assertRaises(AuthTokenError):
                    verify_google_id_token("dummy.jwt.token", expected_client_id="cid")

        with patch("app.services.auth_service.google_id_token.verify_oauth2_token", side_effect=ValueError("expired")):
            with self.assertRaises(AuthTokenError):
                verify_google_id_token("dummy.jwt.token", expected_client_id="cid")


class TestSessionsAndUserIsolation(unittest.TestCase):
    def _build_state(self, tmp: str):
        tmp_path = Path(tmp)
        repo = RecoveryRepository(db_path=tmp_path / "verdant.db")
        repo.initialize()
        storage = LocalImageStorageService(root_dir=tmp_path / "uploads")
        kb = CareKnowledgeService()
        kb.load()
        rec = RecoveryService(repository=repo, storage=storage)
        gem = GeminiVisionService(client=_FakeGeminiClient())
        state = SimpleNamespace(
            recovery_service=rec,
            recovery_error=None,
            care_knowledge_service=kb,
            care_knowledge_error=None,
            gemini_service=gem,
            gemini_error=None,
            allowed_cors_origins=frozenset({"https://verdant-ai-eight.vercel.app", "http://localhost:8443"}),
        )
        return tmp_path, repo, state

    def test_session_lifecycle_hashing_cookie_flags_and_logout_revocation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path, repo, state = self._build_state(tmp)
            claims = {
                "iss": "https://accounts.google.com",
                "aud": "cid-123",
                "sub": "user-alpha",
                "email": "alpha@example.com",
                "email_verified": True,
                "name": "Alpha",
            }
            with (
                patch.dict("os.environ", {"GOOGLE_CLIENT_ID": "cid-123"}, clear=False),
                patch("app.services.auth_service.google_id_token.verify_oauth2_token", return_value=claims),
            ):
                cfg = get_auth_config()
                self.assertTrue(cfg["google_enabled"])
                self.assertEqual(cfg["google_client_id"], "cid-123")

                resp = Response()
                login_res = sign_in_with_google(
                    _FakeRequest(state, scheme="https", headers={"x-forwarded-proto": "https"}),
                    resp,
                    GoogleSignInBody(credential="valid-google-token-xyz"),
                )
                self.assertTrue(login_res["authenticated"])
                self.assertEqual(login_res["user"]["id"], "google:user-alpha")

                raw_cookie, set_cookie = _extract_cookie_value(resp)
                self.assertIn("HttpOnly", set_cookie)
                self.assertIn("Secure", set_cookie)
                self.assertIn("samesite=none", set_cookie.lower())

                # Raw token must NOT exist in SQLite; only SHA-256 digest is stored.
                conn = sqlite3.connect(str(tmp_path / "verdant.db"))
                stored_hashes = [r[0] for r in conn.execute("SELECT token_hash FROM sessions;").fetchall()]
                conn.close()
                self.assertNotIn(raw_cookie, stored_hashes)
                self.assertIn(hash_session_token(raw_cookie), stored_hashes)

                # /api/auth/me works with valid cookie and fails without it.
                me = get_current_user(_FakeRequest(state, cookies={SESSION_COOKIE_NAME: raw_cookie}))
                self.assertEqual(me["user"]["email"], "alpha@example.com")
                with self.assertRaises(HTTPException) as ctx_unauth:
                    get_current_user(_FakeRequest(state))
                self.assertEqual(ctx_unauth.exception.status_code, 401)
                with self.assertRaises(HTTPException) as ctx_dep:
                    require_authenticated_user(_FakeRequest(state))
                self.assertEqual(ctx_dep.exception.status_code, 401)

                # CSRF origin check rejects untrusted Origin on state-changing requests.
                with self.assertRaises(HTTPException) as ctx_csrf:
                    require_authenticated_user(
                        _FakeRequest(
                            state,
                            method="POST",
                            cookies={SESSION_COOKIE_NAME: raw_cookie},
                            headers={"origin": "https://evil.example"},
                        )
                    )
                self.assertEqual(ctx_csrf.exception.status_code, 403)

                # Logout revokes session server-side immediately.
                out_resp = Response()
                logout(_FakeRequest(state, cookies={SESSION_COOKIE_NAME: raw_cookie}), out_resp)
                with self.assertRaises(HTTPException) as ctx_after:
                    get_current_user(_FakeRequest(state, cookies={SESSION_COOKIE_NAME: raw_cookie}))
                self.assertEqual(ctx_after.exception.status_code, 401)

                # Expired session fails closed.
                expired = (datetime.now(timezone.utc) - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
                repo.create_session(token_hash=hash_session_token("expired-tok"), user_id="google:user-alpha", expires_at=expired)
                with self.assertRaises(HTTPException) as ctx_exp:
                    get_current_user(_FakeRequest(state, cookies={SESSION_COOKIE_NAME: "expired-tok"}))
                self.assertEqual(ctx_exp.exception.status_code, 401)

    def test_complete_cross_user_data_isolation(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                _, _, state = self._build_state(tmp)
                req = _FakeRequest(state)
                user_a = AuthenticatedUser(id="google:alice", email="alice@example.com", name="Alice")
                user_b = AuthenticatedUser(id="google:bob", email="bob@example.com", name="Bob")

                # Alice creates plant, journey, baseline image, and care note.
                plant_a = create_plant(req, PlantCreateBody(name="Alice Tomato"), user=user_a)
                with (
                    patch("app.services.recovery_service.analyze_leaf_image_bytes", return_value=_metrics_ok()),
                    patch(
                        "app.services.recovery_service.assess_leaf_view_continuity",
                        return_value={"available": True, "status": "no_major_mismatch_detected", "identity_proven": False},
                    ),
                ):
                    started = await start_recovery_journey(
                        req,
                        Response(),
                        _FakeUploadFile(_make_png((45, 145, 65))),
                        plant_id=plant_a["id"],
                        note="Alice leaf",
                        captured_at=None,
                        idempotency_key="alice-k1",
                        user=user_a,
                    )
                journey_a = started["journey"]["id"]
                scan_a = started["scan"]["id"]
                note_a = add_care_note(req, journey_a, CareNoteCreateBody(note="Watered soil"), user=user_a)["id"]

                # Bob sees ZERO of Alice's plants, scans, or journeys.
                self.assertEqual(list_plants(req, limit=50, offset=0, user=user_b)["count"], 0)
                self.assertEqual(list_journeys(req, plant_id=None, status=None, user=user_b)["count"], 0)
                bob_scans = list_scans(req, limit=50, offset=0, user=user_b)
                self.assertEqual(bob_scans["count"], 0)
                self.assertEqual(bob_scans["total"], 0)
                self.assertEqual(bob_scans["scans"], [])

                # Alice sees her scan with linked plant name.
                alice_scans = list_scans(req, limit=50, offset=0, user=user_a)
                self.assertEqual(alice_scans["count"], 1)
                self.assertEqual(alice_scans["total"], 1)
                self.assertEqual(alice_scans["scans"][0]["id"], scan_a)
                self.assertEqual(alice_scans["scans"][0]["linked_plant_name"], "Alice Tomato")

                # Pagination respects limit/offset cleanly.
                paged = list_scans(req, limit=1, offset=1, user=user_a)
                self.assertEqual(paged["count"], 0)
                self.assertEqual(paged["total"], 1)

                # Every single targeted operation by Bob against Alice's IDs returns 404.
                for fn in (
                    lambda: get_plant_detail(req, plant_a["id"], user=user_b),
                    lambda: update_plant(req, plant_a["id"], PlantUpdateBody(name="Hacked"), user=user_b),
                    lambda: delete_plant(req, plant_a["id"], user=user_b),
                    lambda: get_journey_detail(req, journey_a, user=user_b),
                    lambda: update_journey_status(req, journey_a, JourneyStatusBody(status="completed"), user=user_b),
                    lambda: add_care_note(req, journey_a, CareNoteCreateBody(note="Bad"), user=user_b),
                    lambda: delete_care_note(req, journey_a, note_a, user=user_b),
                    lambda: get_scan_image(req, scan_a, user=user_b),
                ):
                    with self.assertRaises(HTTPException) as ctx:
                        fn()
                    self.assertEqual(ctx.exception.status_code, 404)

                with self.assertRaises(HTTPException) as ctx_fu:
                    await upload_followup_observation(
                        req,
                        Response(),
                        journey_id=journey_a,
                        file=_FakeUploadFile(_make_png((50, 140, 60))),
                        note="Bob intrude",
                        captured_at=None,
                        same_leaf_confirmed=True,
                        idempotency_key=None,
                        user=user_b,
                    )
                self.assertEqual(ctx_fu.exception.status_code, 404)

                # Alice still owns and can read her own plant & image.
                self.assertEqual(get_plant_detail(req, plant_a["id"], user=user_a)["plant"]["id"], plant_a["id"])
                img = get_scan_image(req, scan_a, user=user_a)
                self.assertEqual(img.media_type, "image/png")

                # Deleting Alice's plant retains her historical scan with plant_id=None, still visible only to Alice.
                delete_plant(req, plant_a["id"], user=user_a)
                retained = list_scans(req, limit=50, offset=0, user=user_a)
                self.assertEqual(retained["total"], 1)
                self.assertIsNone(retained["scans"][0]["plant_id"])
                self.assertIsNone(retained["scans"][0]["linked_plant_name"])
                self.assertEqual(list_scans(req, limit=50, offset=0, user=user_b)["total"], 0)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
