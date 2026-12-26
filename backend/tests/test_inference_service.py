"""Offline unit tests for FastAPI inference service and scan prediction endpoint.

All tests run purely on CPU without CUDA, network access, or real checkpoint
downloads, mocking model loading where appropriate.
"""

from __future__ import annotations

import asyncio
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

from app.api.scan import predict_plant_disease, validate_plant_image  # noqa: E402
from app.main import app, health_check, lifespan  # noqa: E402
from app.services.inference_service import (  # noqa: E402
    DEFAULT_UNCERTAINTY_THRESHOLD,
    HUMAN_READABLE_LABELS,
    OOD_METHOD_NAME,
    PROVISIONAL_THRESHOLD_TYPE,
    SUPPORTED_CROPS,
    InferenceError,
    ModelLoadError,
    OODArtifactError,
    PlantDiseaseInferenceService,
    _load_rmd_detector,
    compute_rmd_score,
    format_class_label,
)
from app.services.preprocessing_service import ImagePreprocessingError  # noqa: E402
from training.model import build_efficientnet_b0  # noqa: E402


def _make_class_map(n: int = 15) -> dict[str, int]:
    labels = list(HUMAN_READABLE_LABELS.keys())[:n]
    return {label: idx for idx, label in enumerate(labels)}


def _make_image_bytes(size: tuple[int, int] = (256, 256), color: tuple[int, int, int] = (40, 150, 70)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeUploadFile:
    """Minimal UploadFile stub supporting ``content_type``, ``filename``, and ``await read()``."""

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
    """Returns deterministic embedding + logits while matching EfficientNet's structure."""

    def __init__(self, logits: list[float], embedding: list[float] | None = None, embedding_dim: int = 1280) -> None:
        super().__init__()
        self._embedding_dim = embedding_dim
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.avgpool(self.features(x)).flatten(1))


def _create_fake_rmd_artifact(
    path: Path,
    num_classes: int = 15,
    embedding_dim: int = 1280,
    rmd_thr_99: float = -10.0,
    rmd_thr_95: float = -5.0,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    class_means = np.zeros((num_classes, embedding_dim), dtype=np.float32)
    shared_precision = np.eye(embedding_dim, dtype=np.float32)
    global_mean = np.zeros((embedding_dim,), dtype=np.float32)
    global_precision = 0.5 * np.eye(embedding_dim, dtype=np.float32)
    np.savez_compressed(
        path,
        class_means=class_means,
        shared_precision=shared_precision,
        global_mean=global_mean,
        global_precision=global_precision,
        rmd_thr_99=np.float32(rmd_thr_99),
        rmd_thr_95=np.float32(rmd_thr_95),
    )
    return path


def _create_fake_artifact_dir(
    root: Path,
    class_map: dict[str, int] | None = None,
    ckpt_class_map: dict[str, int] | None = None,
    arch: str = "efficientnet_b0",
    num_classes: int = 15,
) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    cmap = class_map if class_map is not None else _make_class_map(15)
    c_cmap = ckpt_class_map if ckpt_class_map is not None else cmap
    map_path = root / "class_to_index.json"
    map_path.write_text(json.dumps(cmap), encoding="utf-8")

    ckpt_path = root / "best_model.pt"
    ckpt = {
        "arch": arch,
        "num_classes": num_classes,
        "class_to_index": c_cmap,
        "image_size": [224, 224],
        "pad_color": [0, 0, 0],
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "model_state_dict": {"dummy": torch.zeros(1)},
        "config": {"dropout": 0.3},
    }
    torch.save(ckpt, ckpt_path)
    return ckpt_path, map_path


class TestLabelFormatting(unittest.TestCase):
    """Tests for human-readable label mapping."""

    def test_all_15_mvp_classes_have_explicit_display_names(self) -> None:
        self.assertEqual(len(HUMAN_READABLE_LABELS), 15)
        for cls_name, (plant, disease) in HUMAN_READABLE_LABELS.items():
            self.assertEqual(format_class_label(cls_name), (plant, disease))
            self.assertTrue(plant and disease)

    def test_fallback_formats_unknown_label(self) -> None:
        self.assertEqual(format_class_label("Apple___black_rot"), ("Apple", "Black Rot"))


class TestInferenceServiceLoadingAndPrediction(unittest.TestCase):
    """Tests for strict loading, validation, singleton behavior, probabilities, and uncertainty."""

    def test_load_validates_mapping_and_reuses_single_loaded_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path, map_path = _create_fake_artifact_dir(Path(tmp))
            # Index 6 (Tomato___Early_blight) highest, then 7, then 5.
            logits = [-2.0] * 15
            logits[6] = 4.0
            logits[7] = 1.5
            logits[5] = 0.8
            fake_model = _FixedLogitsModel(logits)

            with (
                patch("app.services.inference_service.build_efficientnet_b0", return_value=fake_model) as mock_build,
                patch("app.services.inference_service.resolve_device", return_value=torch.device("cpu")),
            ):
                rmd_path = _create_fake_rmd_artifact(Path(tmp) / "mahalanobis_rmd.npz", rmd_thr_99=-10.0)
                service = PlantDiseaseInferenceService(
                    model_path=ckpt_path,
                    class_map_path=map_path,
                    device="cpu",
                    uncertainty_threshold=DEFAULT_UNCERTAINTY_THRESHOLD,
                    ood_artifact_path=rmd_path,
                )
                service.load()
                service.load()  # Second call must be a no-op (load once only).
                self.assertEqual(mock_build.call_count, 1)
                self.assertFalse(fake_model.training)
                self.assertTrue(service.ood_available)

                img_bytes = _make_image_bytes()
                pred1 = service.predict(img_bytes, top_k=3)
                pred2 = service.predict(img_bytes, top_k=3)
                self.assertEqual(mock_build.call_count, 1)

            self.assertEqual(pred1["prediction_status"], "above_threshold")
            self.assertTrue(pred1["diagnosis_available"])
            self.assertEqual(pred1["supported_crops"], list(SUPPORTED_CROPS))
            self.assertEqual(pred1["ood"]["status"], "in_distribution")
            self.assertTrue(pred1["ood"]["available"])
            self.assertFalse(pred1["ood"]["is_ood"])
            self.assertEqual(pred1["ood"]["method"], OOD_METHOD_NAME)
            self.assertEqual(pred1["ood"]["calibration_operating_point"], "99_id_tpr")

            self.assertEqual(pred1["predicted_class"], "Tomato___Early_blight")
            self.assertEqual(pred1["plant_name"], "Tomato")
            self.assertEqual(pred1["disease_name"], "Early Blight")
            self.assertFalse(pred1["is_healthy"])
            self.assertEqual(len(pred1["top_k"]), 3)
            self.assertEqual(
                [p["rank"] for p in pred1["top_k"]],
                [1, 2, 3],
            )
            probs = [p["probability"] for p in pred1["top_k"]]
            self.assertGreaterEqual(probs[0], probs[1])
            self.assertGreaterEqual(probs[1], probs[2])

            # Confirm full softmax probabilities sum to ~1.0 and are finite.
            full_probs = torch.softmax(torch.tensor([logits]), dim=1)
            self.assertTrue(bool(torch.isfinite(full_probs).all().item()))
            self.assertAlmostEqual(float(full_probs.sum().item()), 1.0, places=6)
            self.assertAlmostEqual(probs[0], float(full_probs[0, 6].item()), places=5)

            self.assertEqual(pred1["uncertainty"]["threshold"], 0.70)
            self.assertEqual(pred1["uncertainty"]["threshold_type"], PROVISIONAL_THRESHOLD_TYPE)
            self.assertFalse(pred1["uncertainty"]["is_uncertain"])
            self.assertEqual(pred1["uncertainty"]["status"], "above_threshold")
            self.assertIn("not a validated probability of correctness", pred1["uncertainty"]["note"])
            self.assertGreaterEqual(pred1["inference_time_ms"], 0.0)
            self.assertEqual(pred1["model"]["arch"], "efficientnet_b0")
            self.assertEqual(pred1["model"]["num_classes"], 15)
            self.assertEqual(pred2["predicted_class"], "Tomato___Early_blight")

    def test_low_confidence_prediction_flagged_as_uncertain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path, map_path = _create_fake_artifact_dir(Path(tmp))
            logits = [0.0] * 15  # Uniform softmax -> 1/15 (~0.0667) per class.
            fake_model = _FixedLogitsModel(logits)

            with (
                patch("app.services.inference_service.build_efficientnet_b0", return_value=fake_model),
                patch("app.services.inference_service.resolve_device", return_value=torch.device("cpu")),
            ):
                rmd_path = _create_fake_rmd_artifact(Path(tmp) / "mahalanobis_rmd.npz", rmd_thr_99=-10.0)
                service = PlantDiseaseInferenceService(
                    model_path=ckpt_path,
                    class_map_path=map_path,
                    device="cpu",
                    uncertainty_threshold=0.70,
                    ood_artifact_path=rmd_path,
                )
                service.load()
                pred = service.predict(_make_image_bytes(), top_k=3)

            self.assertEqual(pred["prediction_status"], "uncertain")
            self.assertTrue(pred["uncertainty"]["is_uncertain"])
            self.assertEqual(pred["uncertainty"]["status"], "uncertain")
            self.assertAlmostEqual(pred["confidence_percent"], 100.0 / 15.0, places=1)

    def test_rejects_mismatched_class_map_wrong_arch_and_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Missing checkpoint
            with self.assertRaises(ModelLoadError):
                PlantDiseaseInferenceService(model_path=root / "missing.pt").load()

            # Mismatched class_to_index between checkpoint and class_to_index.json
            cmap = _make_class_map(15)
            swapped = dict(cmap)
            swapped["Pepper,_bell___Bacterial_spot"] = 1
            swapped["Pepper,_bell___healthy"] = 0
            ckpt_path, map_path = _create_fake_artifact_dir(root / "mismatch", class_map=cmap, ckpt_class_map=swapped)
            with self.assertRaises(ModelLoadError):
                PlantDiseaseInferenceService(model_path=ckpt_path, class_map_path=map_path, device="cpu").load()

            # Wrong number of classes (14 instead of 15)
            cmap14 = _make_class_map(14)
            ckpt14, map14 = _create_fake_artifact_dir(root / "c14", class_map=cmap14, num_classes=14)
            with self.assertRaises(ModelLoadError):
                PlantDiseaseInferenceService(model_path=ckpt14, class_map_path=map14, device="cpu").load()

            # Wrong architecture
            ckpt_arch, map_arch = _create_fake_artifact_dir(root / "bad_arch", arch="resnet50")
            with self.assertRaises(ModelLoadError):
                PlantDiseaseInferenceService(model_path=ckpt_arch, class_map_path=map_arch, device="cpu").load()

            # Invalid uncertainty threshold
            with self.assertRaises(ModelLoadError):
                PlantDiseaseInferenceService(uncertainty_threshold=1.5)

    def test_non_finite_logits_raise_inference_error_and_corrupt_bytes_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path, map_path = _create_fake_artifact_dir(Path(tmp))
            bad_model = _FixedLogitsModel([float("nan")] * 15)

            with (
                patch("app.services.inference_service.build_efficientnet_b0", return_value=bad_model),
                patch("app.services.inference_service.resolve_device", return_value=torch.device("cpu")),
            ):
                service = PlantDiseaseInferenceService(model_path=ckpt_path, class_map_path=map_path, device="cpu")
                service.load()
                with self.assertRaises(InferenceError):
                    service.predict(_make_image_bytes())
                with self.assertRaises(ImagePreprocessingError):
                    service.predict(b"corrupt bytes")


class TestScanApiAndHealthIntegration(unittest.TestCase):
    """Tests for /health, /api/scan/validate compatibility, and /api/scan/predict."""

    def test_lifespan_load_failure_exposes_health_error_and_returns_503_on_predict(self) -> None:
        async def _run() -> None:
            with patch(
                "app.main.PlantDiseaseInferenceService.load",
                side_effect=ModelLoadError("checkpoint missing"),
            ):
                async with lifespan(app):
                    h = health_check()
                    self.assertEqual(h["status"], "healthy")
                    self.assertFalse(h["model_loaded"])
                    self.assertIn("checkpoint missing", h["model_error"])

                    # /api/scan/validate must still succeed unchanged!
                    val_res = await validate_plant_image(_FakeUploadFile(_make_image_bytes()))
                    self.assertEqual(val_res["message"], "Image uploaded and validated successfully")
                    self.assertTrue(val_res["image_quality"]["valid"])

                    # /api/scan/predict must return HTTP 503 with preserved error detail.
                    req = _FakeRequest(app.state)
                    with self.assertRaises(HTTPException) as ctx:
                        await predict_plant_disease(req, _FakeUploadFile(_make_image_bytes()))
                    self.assertEqual(ctx.exception.status_code, 503)
                    self.assertIn("checkpoint missing", ctx.exception.detail)

        asyncio.run(_run())

    def test_predict_endpoint_validation_and_success(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                ckpt_path, map_path = _create_fake_artifact_dir(Path(tmp))
                logits = [-1.0] * 15
                logits[14] = 5.0  # Tomato___healthy
                fake_model = _FixedLogitsModel(logits)

                with (
                    patch("app.services.inference_service.build_efficientnet_b0", return_value=fake_model),
                    patch("app.services.inference_service.resolve_device", return_value=torch.device("cpu")),
                ):
                    service = PlantDiseaseInferenceService(model_path=ckpt_path, class_map_path=map_path, device="cpu")
                    service.load()
                    req = _FakeRequest(SimpleNamespace(inference_service=service, inference_error=None))

                    # Bad MIME type -> 400
                    with self.assertRaises(HTTPException) as mime_ctx:
                        await predict_plant_disease(
                            req,
                            _FakeUploadFile(_make_image_bytes(), filename="doc.pdf", content_type="application/pdf"),
                        )
                    self.assertEqual(mime_ctx.exception.status_code, 400)

                    # Invalid corrupt bytes -> 400
                    with self.assertRaises(HTTPException) as corrupt_ctx:
                        await predict_plant_disease(req, _FakeUploadFile(b"not an image"))
                    self.assertEqual(corrupt_ctx.exception.status_code, 400)

                    # Too-small image -> 400
                    with self.assertRaises(HTTPException) as small_ctx:
                        await predict_plant_disease(req, _FakeUploadFile(_make_image_bytes(size=(64, 64))))
                    self.assertEqual(small_ctx.exception.status_code, 400)

                    # Valid image -> structured prediction JSON
                    res = await predict_plant_disease(req, _FakeUploadFile(_make_image_bytes(), filename="tomato.png"))
                    self.assertEqual(res["message"], "Prediction completed successfully")
                    self.assertEqual(res["filename"], "tomato.png")
                    self.assertEqual(res["predicted_class"], "Tomato___healthy")
                    self.assertTrue(res["is_healthy"])
                    self.assertEqual(len(res["top_k"]), 3)
                    self.assertIn("image_quality", res)
                    self.assertIn("uncertainty", res)
                    self.assertIn("ood", res)
                    self.assertIn("inference_time_ms", res)

        asyncio.run(_run())


class TestRmdOodIntegration(unittest.TestCase):
    """Tests for RMD artifact validation, scoring math, OOD rejection, and logit parity."""

    def test_single_pass_embedding_logits_match_standard_forward(self) -> None:
        model = build_efficientnet_b0(num_classes=15, pretrained=False, dropout=0.3)
        model.eval()
        service = PlantDiseaseInferenceService(device="cpu")
        service.model = model

        x = torch.randn(1, 3, 224, 224)
        with torch.inference_mode():
            direct_logits = model(x)
            emb, split_logits = service._forward_embedding_and_logits(x)

        self.assertEqual(tuple(emb.shape), (1, 1280))
        self.assertEqual(tuple(split_logits.shape), (1, 15))
        torch.testing.assert_close(split_logits, direct_logits, rtol=1e-5, atol=1e-5)

    def test_rmd_scoring_matches_manual_numpy_formula(self) -> None:
        rng = np.random.default_rng(7)
        c, d = 3, 4
        class_means = rng.normal(size=(c, d)).astype(np.float32)
        global_mean = rng.normal(size=(d,)).astype(np.float32)
        a = rng.normal(size=(d, d))
        shared_prec = (a.T @ a + np.eye(d)).astype(np.float32)
        b = rng.normal(size=(d, d))
        global_prec = (b.T @ b + np.eye(d)).astype(np.float32)
        x = rng.normal(size=(1, d)).astype(np.float32)

        ood_state = {
            "class_means": torch.from_numpy(class_means),
            "shared_precision": torch.from_numpy(shared_prec),
            "global_mean": torch.from_numpy(global_mean),
            "global_precision": torch.from_numpy(global_prec),
            "threshold": -1.0,
            "operating_point": "99_id_tpr",
        }
        actual = compute_rmd_score(torch.from_numpy(x), ood_state)

        md_c = [float((x[0] - class_means[i]) @ shared_prec @ (x[0] - class_means[i])) for i in range(c)]
        md_0 = float((x[0] - global_mean) @ global_prec @ (x[0] - global_mean))
        expected = -(min(md_c) - md_0)
        self.assertAlmostEqual(actual, expected, places=4)

    def test_ood_rejection_hides_diagnosis_and_returns_supported_crops(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ckpt_path, map_path = _create_fake_artifact_dir(root)
                # Embedding far from zero mean so RMD score is strongly negative (< threshold).
                far_emb = [5.0] * 1280
                logits = [-1.0] * 15
                logits[4] = 8.0  # Would falsely look like Potato___healthy at ~99% MSP.
                fake_model = _FixedLogitsModel(logits, embedding=far_emb)
                # With shared_prec=I and global_prec=0.5*I -> -(25*1280 - 12.5*1280) = -16000.
                rmd_path = _create_fake_rmd_artifact(root / "rmd.npz", rmd_thr_99=-100.0)

                with (
                    patch("app.services.inference_service.build_efficientnet_b0", return_value=fake_model),
                    patch("app.services.inference_service.resolve_device", return_value=torch.device("cpu")),
                ):
                    service = PlantDiseaseInferenceService(
                        model_path=ckpt_path,
                        class_map_path=map_path,
                        device="cpu",
                        ood_artifact_path=rmd_path,
                    )
                    service.load()
                    req = _FakeRequest(SimpleNamespace(inference_service=service, inference_error=None))
                    res = await predict_plant_disease(req, _FakeUploadFile(_make_image_bytes(), filename="grape.png"))

                self.assertEqual(res["prediction_status"], "out_of_distribution")
                self.assertFalse(res["diagnosis_available"])
                self.assertIsNone(res["predicted_class"])
                self.assertIsNone(res["plant_name"])
                self.assertIsNone(res["disease_name"])
                self.assertIsNone(res["is_healthy"])
                self.assertIsNone(res["confidence_percent"])
                self.assertEqual(res["top_k"], [])
                self.assertEqual(res["supported_crops"], ["Tomato", "Potato", "Bell Pepper"])
                self.assertTrue(res["ood"]["available"])
                self.assertTrue(res["ood"]["is_ood"])
                self.assertEqual(res["ood"]["status"], "out_of_distribution")
                self.assertEqual(res["ood"]["method"], "relative_mahalanobis")
                self.assertEqual(res["ood"]["calibration_operating_point"], "99_id_tpr")
                self.assertLess(res["ood"]["score"], res["ood"]["threshold"])
                self.assertIn("outside supported crops", res["message"])

        asyncio.run(_run())

    def test_invalid_or_missing_rmd_artifact_reports_ood_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Missing file
            with self.assertRaises(OODArtifactError):
                _load_rmd_detector(root / "nope.npz", 15, 1280, "99_id_tpr", torch.device("cpu"))

            # Wrong shape
            bad_shape = _create_fake_rmd_artifact(root / "bad_shape.npz", num_classes=14)
            with self.assertRaises(OODArtifactError):
                _load_rmd_detector(bad_shape, 15, 1280, "99_id_tpr", torch.device("cpu"))

            # Non-finite threshold
            bad_nan = _create_fake_rmd_artifact(root / "bad_nan.npz", rmd_thr_99=float("nan"))
            with self.assertRaises(OODArtifactError):
                _load_rmd_detector(bad_nan, 15, 1280, "99_id_tpr", torch.device("cpu"))

            # Bad operating point
            good_rmd = _create_fake_rmd_artifact(root / "good.npz")
            with self.assertRaises(OODArtifactError):
                _load_rmd_detector(good_rmd, 15, 1280, "50_id_tpr", torch.device("cpu"))

            # Service keeps classifier alive, exposes ood_available=False, and warns in prediction.
            ckpt_path, map_path = _create_fake_artifact_dir(root / "svc")
            logits = [-1.0] * 15
            logits[14] = 5.0
            fake_model = _FixedLogitsModel(logits)
            with (
                patch("app.services.inference_service.build_efficientnet_b0", return_value=fake_model),
                patch("app.services.inference_service.resolve_device", return_value=torch.device("cpu")),
            ):
                service = PlantDiseaseInferenceService(
                    model_path=ckpt_path,
                    class_map_path=map_path,
                    device="cpu",
                    ood_artifact_path=root / "missing_rmd.npz",
                )
                service.load()
                self.assertTrue(service.is_loaded)
                self.assertFalse(service.ood_available)
                self.assertIn("not found", service.ood_error or "")

                pred = service.predict(_make_image_bytes())
                self.assertFalse(pred["ood"]["available"])
                self.assertEqual(pred["ood"]["status"], "unavailable")
                self.assertIsNone(pred["ood"]["is_ood"])
                self.assertIn("NOT screened", pred["uncertainty"]["note"])

                # /health reflects unavailable OOD accurately.
                old_svc = getattr(app.state, "inference_service", None)
                old_err = getattr(app.state, "inference_error", None)
                try:
                    app.state.inference_service = service
                    app.state.inference_error = None
                    h = health_check()
                    self.assertTrue(h["model_loaded"])
                    self.assertFalse(h["ood_available"])
                    self.assertIn("not found", h["ood_error"])
                    self.assertEqual(h["ood_method"], "relative_mahalanobis")
                finally:
                    app.state.inference_service = old_svc
                    app.state.inference_error = old_err


if __name__ == "__main__":
    unittest.main()
