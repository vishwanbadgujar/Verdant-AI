"""Offline unit tests for the VERDANT AI Phase 2A disease care knowledge base.

Validates:
  - Strict schema, 15-class parity, display-label parity, and source rules.
  - Anti-dosage and unsupported biological-recovery safety linting.
  - Complete server-side eligibility gating (in-distribution, OOD, uncertain,
    OOD-unavailable, KB-unavailable, unknown class).
  - Metadata-only ``GET /api/knowledge/classes`` endpoint (and absence of a
    public per-class detail route).
  - ``/health`` KB status fields and ``POST /api/scan/predict`` backward
    compatibility with zero network or CUDA requirements.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.knowledge import list_supported_class_metadata  # noqa: E402
from app.api.scan import predict_plant_disease, validate_plant_image  # noqa: E402
from app.main import app, health_check, lifespan  # noqa: E402
from app.services.care_knowledge_service import (  # noqa: E402
    DEFAULT_CLASS_MAP_PATH,
    DEFAULT_KB_PATH,
    CareKnowledgeLoadError,
    CareKnowledgeService,
)
from app.services.inference_service import (  # noqa: E402
    HUMAN_READABLE_LABELS,
    PlantDiseaseInferenceService,
)

FORBIDDEN_LEAK_KEYS = frozenset(
    {
        "summary",
        "visual_check_notes",
        "immediate_inspection",
        "cultural_practices",
        "prevention",
        "escalation_guidance",
        "non_chemical_notes",
        "sources",
    }
)


def _make_image_bytes(size: tuple[int, int] = (256, 256)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=(50, 140, 70)).save(buf, format="PNG")
    return buf.getvalue()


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


class _FixedLogitsModel(nn.Module):
    def __init__(self, logits: list[float], embedding: list[float] | None = None, embedding_dim: int = 1280) -> None:
        super().__init__()
        emb = embedding if embedding is not None else [0.0] * embedding_dim
        self.register_buffer("_embedding", torch.tensor([emb], dtype=torch.float32))
        self.register_buffer("_logits", torch.tensor([logits], dtype=torch.float32))
        self.dummy = nn.Parameter(torch.zeros(1))
        self.features = self._make_features()
        self.avgpool = nn.Identity()
        self.classifier = self._make_classifier(embedding_dim, len(logits))

    def _make_features(self) -> nn.Module:
        parent = self

        class _Features(nn.Module):
            def forward(self_inner, x: torch.Tensor) -> torch.Tensor:
                return parent._embedding.expand(x.size(0), -1)

        return _Features()

    def _make_classifier(self, in_features: int, out_features: int) -> nn.Sequential:
        parent = self

        class _Head(nn.Module):
            def __init__(self_inner) -> None:
                super().__init__()
                self_inner.in_features = in_features
                self_inner.out_features = out_features

            def forward(self_inner, emb: torch.Tensor) -> torch.Tensor:
                return parent._logits.expand(emb.size(0), -1)

        return nn.Sequential(nn.Identity(), _Head())

    def load_state_dict(self, state_dict, strict: bool = True):  # type: ignore[override]
        return [], []


def _create_fake_model_dir(root: Path) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    cmap = json.loads(DEFAULT_CLASS_MAP_PATH.read_text(encoding="utf-8"))
    map_path = root / "class_to_index.json"
    map_path.write_text(json.dumps(cmap), encoding="utf-8")
    ckpt_path = root / "best_model.pt"
    torch.save(
        {
            "arch": "efficientnet_b0",
            "num_classes": 15,
            "class_to_index": cmap,
            "image_size": [224, 224],
            "pad_color": [0, 0, 0],
            "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            "model_state_dict": {"dummy": torch.zeros(1)},
            "config": {"dropout": 0.3},
        },
        ckpt_path,
    )
    return ckpt_path, map_path


def _create_fake_rmd_artifact(path: Path, rmd_thr_99: float = -10.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        class_means=np.zeros((15, 1280), dtype=np.float32),
        shared_precision=np.eye(1280, dtype=np.float32),
        global_mean=np.zeros((1280,), dtype=np.float32),
        global_precision=0.5 * np.eye(1280, dtype=np.float32),
        rmd_thr_99=np.float32(rmd_thr_99),
        rmd_thr_95=np.float32(rmd_thr_99 / 2.0),
    )
    return path


def _eligible_prediction(class_name: str) -> dict:
    plant, disease = HUMAN_READABLE_LABELS[class_name]
    return {
        "prediction_status": "above_threshold",
        "diagnosis_available": True,
        "predicted_class": class_name,
        "plant_name": plant,
        "disease_name": disease,
        "is_healthy": class_name.endswith("___healthy"),
        "confidence_percent": 96.5,
        "uncertainty": {
            "status": "above_threshold",
            "is_uncertain": False,
            "threshold": 0.70,
        },
        "ood": {
            "available": True,
            "status": "in_distribution",
            "is_ood": False,
            "method": "relative_mahalanobis",
        },
    }


def _load_real_kb() -> CareKnowledgeService:
    svc = CareKnowledgeService(kb_path=DEFAULT_KB_PATH, class_map_path=DEFAULT_CLASS_MAP_PATH)
    svc.load()
    return svc


class TestKnowledgeBaseSchemaAndSafety(unittest.TestCase):
    """Validates the real curated 15-class knowledge base JSON."""

    def test_all_15_classes_loaded_and_match_canonical_mapping(self) -> None:
        svc = _load_real_kb()
        class_map = json.loads(DEFAULT_CLASS_MAP_PATH.read_text(encoding="utf-8"))
        self.assertTrue(svc.is_loaded)
        self.assertEqual(len(svc.entries), 15)
        self.assertEqual(set(svc.entries.keys()), set(class_map.keys()))
        for cls_name, entry in svc.entries.items():
            self.assertEqual((entry["plant_name"], entry["disease_name"]), HUMAN_READABLE_LABELS[cls_name])
            self.assertTrue(entry["regional_note"])
            self.assertTrue(entry["visual_tracking_note"])

    def test_sources_are_direct_canonical_https_with_indian_primary_coverage(self) -> None:
        svc = _load_real_kb()
        india_entries = 0
        for cls_name, entry in svc.entries.items():
            self.assertGreaterEqual(len(entry["sources"]), 1, cls_name)
            has_india = False
            for src in entry["sources"]:
                self.assertTrue(src["url"].startswith("https://"), src["url"])
                self.assertNotIn("vertexaisearch.cloud.google.com", src["url"])
                self.assertIn(src["jurisdiction"], {"india", "international"})
                self.assertTrue(src["verified_date"])
                if src["jurisdiction"] == "india":
                    has_india = True
            if has_india:
                india_entries += 1
        # Most MVP classes should cite at least one verified Indian authority source.
        self.assertGreaterEqual(india_entries, 12)

    def test_healthy_and_viral_class_safety_semantics(self) -> None:
        svc = _load_real_kb()
        healthy_classes = [k for k in svc.entries if k.endswith("___healthy")]
        self.assertEqual(len(healthy_classes), 3)
        for cls_name in healthy_classes:
            e = svc.entries[cls_name]
            self.assertEqual(e["category"], "healthy")
            self.assertEqual(e["escalation_level"], "routine")
            self.assertEqual(e["contagious_spread_risk"], "none")
            self.assertIsNone(e["pathogen_or_agent"])

        for viral_cls in (
            "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
            "Tomato___Tomato_mosaic_virus",
        ):
            e = svc.entries[viral_cls]
            self.assertEqual(e["category"], "viral")
            self.assertEqual(e["escalation_level"], "urgent")
            joined = " ".join(e["cultural_practices"] + e["escalation_guidance"] + [e["summary"]]).lower()
            self.assertIn("no cure", joined)
            self.assertTrue("lab" in joined or "clinic" in joined or "test" in joined)

        tylcv = svc.entries["Tomato___Tomato_Yellow_Leaf_Curl_Virus"]
        self.assertIn("discoloration", tylcv["visual_tracking_note"].lower())

        # Audit-correction assertions on specific corrected entries.
        septoria_urls = [s["url"] for s in svc.entries["Tomato___Septoria_leaf_spot"]["sources"]]
        self.assertFalse(any("home-and-landscape/septoria-leaf-spot" in u for u in septoria_urls))
        tnau_septoria = next(s for s in svc.entries["Tomato___Septoria_leaf_spot"]["sources"] if s["jurisdiction"] == "india")
        self.assertNotIn("overhead", tnau_septoria["evidence_scope"].lower())

        healthy_tomato_urls = [s["url"] for s in svc.entries["Tomato___healthy"]["sources"]]
        self.assertFalse(any("horti_vegetables_tomato_index.html" in u for u in healthy_tomato_urls))
        self.assertTrue(any("horti_vegetables_tomato_cultural%20practices.html" in u for u in healthy_tomato_urls))

        tomv_sources = svc.entries["Tomato___Tomato_mosaic_virus"]["sources"]
        self.assertEqual(tomv_sources[0]["domain"], "ipm.ucanr.edu")
        self.assertIn("tobacco-mosaic", tomv_sources[0]["url"])
        self.assertIn("cmv", tomv_sources[1]["title"].lower())

        target_spot_text = " ".join(svc.entries["Tomato___Target_Spot"]["prevention"]).lower()
        self.assertIn("no commercially available host resistance", target_spot_text)

        self.assertIn("cibrc", svc.disclaimer.lower())
        self.assertIn("outdated, hazardous, or region-restricted", svc.disclaimer.lower())


class TestStartupValidationErrors(unittest.TestCase):
    """Validates strict startup rejection of invalid or unsafe KB files."""

    def _base_payload(self) -> dict:
        return json.loads(DEFAULT_KB_PATH.read_text(encoding="utf-8"))

    def _assert_fails(self, payload: dict | str, expected_substr: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "kb.json"
            content = payload if isinstance(payload, str) else json.dumps(payload)
            p.write_text(content, encoding="utf-8")
            with self.assertRaises(CareKnowledgeLoadError) as ctx:
                CareKnowledgeService(kb_path=p, class_map_path=DEFAULT_CLASS_MAP_PATH).load()
            self.assertIn(expected_substr, str(ctx.exception))

    def test_missing_file_and_bad_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(CareKnowledgeLoadError):
                CareKnowledgeService(kb_path=Path(tmp) / "missing.json", class_map_path=DEFAULT_CLASS_MAP_PATH).load()
        self._assert_fails("{not json", "parse knowledge base")

    def test_missing_and_extra_classes(self) -> None:
        p1 = self._base_payload()
        del p1["entries"]["Tomato___healthy"]
        self._assert_fails(p1, "missing=")

        p2 = self._base_payload()
        p2["entries"]["Grape___healthy"] = deepcopy(p2["entries"]["Tomato___healthy"])
        p2["entries"]["Grape___healthy"]["class_name"] = "Grape___healthy"
        self._assert_fails(p2, "extra=")

    def test_schema_version_and_policy_flags(self) -> None:
        p1 = self._base_payload()
        p1["schema_version"] = "9.9.9"
        self._assert_fails(p1, "schema_version")

        p2 = self._base_payload()
        p2["policy"]["no_pesticide_dosages"] = False
        self._assert_fails(p2, "no_pesticide_dosages")

    def test_safety_lint_blocks_dosages_and_recovery_claims(self) -> None:
        p1 = self._base_payload()
        p1["entries"]["Tomato___Early_blight"]["cultural_practices"].append("Apply fungicide at 2 g/l.")
        self._assert_fails(p1, "g_per_volume")

        p2 = self._base_payload()
        p2["entries"]["Potato___Late_blight"]["prevention"].append("Spray every 7 days.")
        self._assert_fails(p2, "spray_interval_rx")

        p3 = self._base_payload()
        p3["entries"]["Tomato___healthy"]["summary"] = "This advice guarantees recovery."
        self._assert_fails(p3, "guaranteed_recovery")

        # Negation-window regression tests (earlier negation must NOT bypass violation).
        p4 = self._base_payload()
        p4["entries"]["Tomato___Early_blight"]["summary"] = (
            "No cure exists, but this spray will cure the plant."
        )
        self._assert_fails(p4, "will_cure")

        p5 = self._base_payload()
        p5["entries"]["Tomato___Early_blight"]["visual_tracking_note"] = (
            "No evidence yet, but this proves biological recovery."
        )
        self._assert_fails(p5, "proves_recovery")

        p6 = self._base_payload()
        p6["entries"]["Tomato___Bacterial_spot"]["summary"] = (
            "There is no fungus inside, and this spray will cure the infection."
        )
        self._assert_fails(p6, "will_cure")

        # Expanded dosage / concentration unit regression tests.
        p7 = self._base_payload()
        p7["entries"]["Tomato___Early_blight"]["cultural_practices"].append(
            "Apply 200 grams per liter."
        )
        self._assert_fails(p7, "g_per_volume")

        p8 = self._base_payload()
        p8["entries"]["Tomato___Early_blight"]["cultural_practices"].append(
            "Mix two tablespoons into water."
        )
        self._assert_fails(p8, "spoon_rate")

        p9 = self._base_payload()
        p9["entries"]["Tomato___Early_blight"]["cultural_practices"].append(
            "Use a 0.2% solution."
        )
        self._assert_fails(p9, "percent_conc")

        p10 = self._base_payload()
        p10["entries"]["Tomato___Early_blight"]["cultural_practices"].append(
            "Use 2 percent suspension."
        )
        self._assert_fails(p10, "percent_conc")

        p11 = self._base_payload()
        p11["entries"]["Tomato___Early_blight"]["cultural_practices"].append(
            "Use 50 parts per million."
        )
        self._assert_fails(p11, "ppm_rate")

    def test_source_url_and_domain_validation(self) -> None:
        p1 = self._base_payload()
        p1["entries"]["Tomato___healthy"]["sources"][0]["url"] = "http://agritech.tnau.ac.in/"
        self._assert_fails(p1, "direct HTTPS")

        p2 = self._base_payload()
        p2["entries"]["Tomato___healthy"]["sources"][0]["url"] = "https://vertexaisearch.cloud.google.com/abc"
        self._assert_fails(p2, "search redirect")

        p3 = self._base_payload()
        p3["entries"]["Tomato___healthy"]["sources"][0]["url"] = "https://example.org/wrong"
        self._assert_fails(p3, "does not match domain")

    def test_load_is_idempotent_once_loaded(self) -> None:
        svc = _load_real_kb()
        ref = svc.entries
        svc.load()
        self.assertIs(svc.entries, ref)


class TestEligibilityGatingMatrix(unittest.TestCase):
    """Tests strict server-side eligibility gating across all 15 classes."""

    def test_all_15_classes_eligible_when_all_gates_pass(self) -> None:
        svc = _load_real_kb()
        for cls_name in svc.class_order:
            res = svc.resolve_care_guidance(_eligible_prediction(cls_name))
            self.assertTrue(res["available"])
            self.assertEqual(res["status"], "available")
            self.assertIsNone(res["reason"])
            self.assertEqual(res["class_name"], cls_name)
            self.assertTrue(res["immediate_inspection"])
            self.assertTrue(res["cultural_practices"])
            self.assertTrue(res["prevention"])
            self.assertTrue(res["escalation_guidance"])
            self.assertTrue(res["sources"])

    def test_ood_blocks_care_even_with_spoofed_predicted_class(self) -> None:
        svc = _load_real_kb()
        spoofed = {
            "prediction_status": "out_of_distribution",
            "diagnosis_available": False,
            "predicted_class": "Tomato___Early_blight",
            "uncertainty": {"status": "out_of_distribution", "is_uncertain": True},
            "ood": {"available": True, "status": "out_of_distribution", "is_ood": True},
        }
        res = svc.resolve_care_guidance(spoofed)
        self.assertFalse(res["available"])
        self.assertEqual(res["status"], "not_eligible")
        self.assertEqual(res["reason"], "out_of_distribution")
        self.assertTrue(FORBIDDEN_LEAK_KEYS.isdisjoint(res.keys()))

    def test_ood_unavailable_blocks_care_even_when_above_threshold(self) -> None:
        svc = _load_real_kb()
        pred = _eligible_prediction("Potato___Late_blight")
        pred["ood"] = {"available": False, "status": "unavailable", "is_ood": None}
        res = svc.resolve_care_guidance(pred)
        self.assertFalse(res["available"])
        self.assertEqual(res["status"], "unavailable")
        self.assertEqual(res["reason"], "ood_screening_unavailable")
        self.assertTrue(FORBIDDEN_LEAK_KEYS.isdisjoint(res.keys()))

    def test_uncertain_blocks_care_for_all_15_classes(self) -> None:
        svc = _load_real_kb()
        for cls_name in svc.class_order:
            pred = _eligible_prediction(cls_name)
            pred["prediction_status"] = "uncertain"
            pred["uncertainty"] = {"status": "uncertain", "is_uncertain": True, "threshold": 0.70}
            res = svc.resolve_care_guidance(pred)
            self.assertFalse(res["available"])
            self.assertEqual(res["status"], "not_eligible")
            self.assertEqual(res["reason"], "uncertain_prediction")
            self.assertTrue(FORBIDDEN_LEAK_KEYS.isdisjoint(res.keys()))

    def test_unloaded_kb_and_unknown_class_return_unavailable(self) -> None:
        unloaded = CareKnowledgeService()
        res1 = unloaded.resolve_care_guidance(_eligible_prediction("Tomato___healthy"))
        self.assertFalse(res1["available"])
        self.assertEqual(res1["reason"], "knowledge_base_unavailable")
        self.assertTrue(FORBIDDEN_LEAK_KEYS.isdisjoint(res1.keys()))

        svc = _load_real_kb()
        unknown = _eligible_prediction("Tomato___healthy")
        unknown["predicted_class"] = "Grape___healthy"
        res2 = svc.resolve_care_guidance(unknown)
        self.assertFalse(res2["available"])
        self.assertEqual(res2["reason"], "unknown_class")
        self.assertTrue(FORBIDDEN_LEAK_KEYS.isdisjoint(res2.keys()))

    def test_returned_entry_is_deep_copy(self) -> None:
        svc = _load_real_kb()
        r1 = svc.resolve_care_guidance(_eligible_prediction("Tomato___Early_blight"))
        r1["cultural_practices"].append("MUTATED")
        r2 = svc.resolve_care_guidance(_eligible_prediction("Tomato___Early_blight"))
        self.assertNotIn("MUTATED", r2["cultural_practices"])


class TestApiAndHealthIntegration(unittest.TestCase):
    """Tests metadata endpoint, route exposure rules, /health, and /api/scan/predict."""

    def test_no_public_class_detail_route_registered(self) -> None:
        openapi_paths = set(app.openapi()["paths"].keys())
        self.assertIn("/api/knowledge/classes", openapi_paths)
        self.assertNotIn("/api/knowledge/classes/{class_name}", openapi_paths)

    def test_metadata_endpoint_returns_15_classes_without_care_content(self) -> None:
        svc = _load_real_kb()
        req = _FakeRequest(SimpleNamespace(care_knowledge_service=svc, care_knowledge_error=None))
        payload = list_supported_class_metadata(req)
        self.assertEqual(payload["count"], 15)
        self.assertEqual(len(payload["classes"]), 15)
        for item in payload["classes"]:
            self.assertTrue(FORBIDDEN_LEAK_KEYS.isdisjoint(item.keys()))
            self.assertIn("class_name", item)
            self.assertIn("category", item)
            self.assertIn("escalation_level", item)

        missing_req = _FakeRequest(SimpleNamespace(care_knowledge_service=None, care_knowledge_error="missing"))
        with self.assertRaises(HTTPException) as ctx:
            list_supported_class_metadata(missing_req)
        self.assertEqual(ctx.exception.status_code, 503)

    def test_lifespan_kb_failure_preserves_health_and_validate(self) -> None:
        async def _run() -> None:
            with (
                patch("app.main.PlantDiseaseInferenceService.load"),
                patch("app.main.CareKnowledgeService.load", side_effect=CareKnowledgeLoadError("kb corrupt")),
            ):
                async with lifespan(app):
                    h = health_check()
                    self.assertIn("model_loaded", h)
                    self.assertIn("ood_available", h)
                    self.assertFalse(h["kb_loaded"])
                    self.assertIsNone(h["kb_version"])
                    self.assertIn("kb corrupt", h["kb_error"])

                    val_res = await validate_plant_image(_FakeUploadFile(_make_image_bytes()))
                    self.assertTrue(val_res["image_quality"]["valid"])

        asyncio.run(_run())

    def test_predict_endpoint_gates_care_guidance_and_preserves_existing_fields(self) -> None:
        async def _run() -> None:
            kb = _load_real_kb()
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ckpt_path, map_path = _create_fake_model_dir(root)
                rmd_path = _create_fake_rmd_artifact(root / "rmd.npz", rmd_thr_99=-100.0)

                # 1. Eligible in-distribution above-threshold prediction.
                elig_logits = [-2.0] * 15
                elig_logits[6] = 6.0  # Tomato___Early_blight
                with (
                    patch("app.services.inference_service.build_efficientnet_b0", return_value=_FixedLogitsModel(elig_logits)),
                    patch("app.services.inference_service.resolve_device", return_value=torch.device("cpu")),
                ):
                    inf = PlantDiseaseInferenceService(
                        model_path=ckpt_path, class_map_path=map_path, device="cpu", ood_artifact_path=rmd_path
                    )
                    inf.load()
                    req = _FakeRequest(SimpleNamespace(inference_service=inf, inference_error=None, care_knowledge_service=kb))
                    res = await predict_plant_disease(req, _FakeUploadFile(_make_image_bytes()))

                for key in (
                    "message", "filename", "prediction_status", "diagnosis_available",
                    "predicted_class", "plant_name", "disease_name", "confidence_percent",
                    "top_k", "uncertainty", "ood", "inference_time_ms", "model",
                    "image_quality", "care_guidance",
                ):
                    self.assertIn(key, res)
                self.assertTrue(res["care_guidance"]["available"])
                self.assertEqual(res["care_guidance"]["class_name"], "Tomato___Early_blight")

                # 2. Uncertain prediction -> withheld.
                unc_logits = [0.0] * 15
                with (
                    patch("app.services.inference_service.build_efficientnet_b0", return_value=_FixedLogitsModel(unc_logits)),
                    patch("app.services.inference_service.resolve_device", return_value=torch.device("cpu")),
                ):
                    inf_unc = PlantDiseaseInferenceService(
                        model_path=ckpt_path, class_map_path=map_path, device="cpu", ood_artifact_path=rmd_path
                    )
                    inf_unc.load()
                    req_unc = _FakeRequest(SimpleNamespace(inference_service=inf_unc, inference_error=None, care_knowledge_service=kb))
                    res_unc = await predict_plant_disease(req_unc, _FakeUploadFile(_make_image_bytes()))
                self.assertFalse(res_unc["care_guidance"]["available"])
                self.assertEqual(res_unc["care_guidance"]["reason"], "uncertain_prediction")

                # 3. OOD prediction -> withheld.
                with (
                    patch(
                        "app.services.inference_service.build_efficientnet_b0",
                        return_value=_FixedLogitsModel(elig_logits, embedding=[5.0] * 1280),
                    ),
                    patch("app.services.inference_service.resolve_device", return_value=torch.device("cpu")),
                ):
                    inf_ood = PlantDiseaseInferenceService(
                        model_path=ckpt_path, class_map_path=map_path, device="cpu", ood_artifact_path=rmd_path
                    )
                    inf_ood.load()
                    req_ood = _FakeRequest(SimpleNamespace(inference_service=inf_ood, inference_error=None, care_knowledge_service=kb))
                    res_ood = await predict_plant_disease(req_ood, _FakeUploadFile(_make_image_bytes()))
                self.assertFalse(res_ood["care_guidance"]["available"])
                self.assertEqual(res_ood["care_guidance"]["reason"], "out_of_distribution")

                # 4. OOD unavailable -> withheld even though prediction_status is above_threshold!
                with (
                    patch("app.services.inference_service.build_efficientnet_b0", return_value=_FixedLogitsModel(elig_logits)),
                    patch("app.services.inference_service.resolve_device", return_value=torch.device("cpu")),
                ):
                    inf_no_ood = PlantDiseaseInferenceService(
                        model_path=ckpt_path, class_map_path=map_path, device="cpu", ood_artifact_path=root / "missing.npz"
                    )
                    inf_no_ood.load()
                    req_no_ood = _FakeRequest(SimpleNamespace(inference_service=inf_no_ood, inference_error=None, care_knowledge_service=kb))
                    res_no_ood = await predict_plant_disease(req_no_ood, _FakeUploadFile(_make_image_bytes()))
                self.assertEqual(res_no_ood["prediction_status"], "above_threshold")
                self.assertFalse(res_no_ood["ood"]["available"])
                self.assertFalse(res_no_ood["care_guidance"]["available"])
                self.assertEqual(res_no_ood["care_guidance"]["reason"], "ood_screening_unavailable")

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
