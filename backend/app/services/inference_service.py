"""Real-time EfficientNet-B0 inference service for VERDANT AI.

Loads the trained checkpoint exactly once at application startup, validates
its metadata and class mapping against ``class_to_index.json`` and the expected
15-class configuration, and reuses ``app.services.preprocessing_service``
verbatim for deterministic inference preprocessing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any, Final

import numpy as np
import torch
from torchvision import transforms

from app.services.preprocessing_service import ImagePreprocessingError, preprocess_image
from training.model import build_efficientnet_b0
from training.utils import load_checkpoint, resolve_device

BACKEND_DIR: Final[Path] = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH: Final[Path] = BACKEND_DIR / "artifacts" / "efficientnet_b0_mvp15" / "best_model.pt"
DEFAULT_CLASS_MAP_PATH: Final[Path] = BACKEND_DIR / "artifacts" / "efficientnet_b0_mvp15" / "class_to_index.json"
DEFAULT_OOD_ARTIFACT_PATH: Final[Path] = (
    BACKEND_DIR / "artifacts" / "ood_benchmark" / "detectors" / "mahalanobis_rmd.npz"
)
DEFAULT_OOD_OPERATING_POINT: Final[str] = "99_id_tpr"
OOD_METHOD_NAME: Final[str] = "relative_mahalanobis"
SUPPORTED_CROPS: Final[tuple[str, ...]] = ("Tomato", "Potato", "Bell Pepper")
OOD_OPERATING_POINT_KEYS: Final[dict[str, str]] = {
    "99_id_tpr": "rmd_thr_99",
    "95_id_tpr": "rmd_thr_95",
}
REQUIRED_RMD_KEYS: Final[tuple[str, ...]] = (
    "class_means",
    "shared_precision",
    "global_mean",
    "global_precision",
)

DEFAULT_EXPECTED_ARCH: Final[str] = "efficientnet_b0"
DEFAULT_EXPECTED_NUM_CLASSES: Final[int] = 15
DEFAULT_UNCERTAINTY_THRESHOLD: Final[float] = 0.70

PROVISIONAL_THRESHOLD_TYPE: Final[str] = "provisional_engineering_threshold"
UNCERTAINTY_NOTE: Final[str] = (
    "Model confidence is a raw softmax score evaluated against a provisional "
    "engineering threshold. It is not a validated probability of correctness "
    "or a diagnostic guarantee, especially on real-world field images."
)
OOD_REJECTION_NOTE: Final[str] = (
    "This image appears outside the supported plant distribution "
    "(Tomato, Potato, Bell Pepper) based on Relative Mahalanobis Distance "
    "(RMD) screening. No disease diagnosis is returned."
)
OOD_UNAVAILABLE_NOTE: Final[str] = (
    "Out-of-distribution (OOD) protection is currently unavailable. "
    "Prediction was NOT screened for unsupported plant species or unrelated images."
)

# Explicit human-readable display names for the 15 PlantVillage MVP classes.
HUMAN_READABLE_LABELS: Final[dict[str, tuple[str, str]]] = {
    "Pepper,_bell___Bacterial_spot": ("Bell Pepper", "Bacterial Spot"),
    "Pepper,_bell___healthy": ("Bell Pepper", "Healthy"),
    "Potato___Early_blight": ("Potato", "Early Blight"),
    "Potato___Late_blight": ("Potato", "Late Blight"),
    "Potato___healthy": ("Potato", "Healthy"),
    "Tomato___Bacterial_spot": ("Tomato", "Bacterial Spot"),
    "Tomato___Early_blight": ("Tomato", "Early Blight"),
    "Tomato___Late_blight": ("Tomato", "Late Blight"),
    "Tomato___Leaf_Mold": ("Tomato", "Leaf Mold"),
    "Tomato___Septoria_leaf_spot": ("Tomato", "Septoria Leaf Spot"),
    "Tomato___Spider_mites Two-spotted_spider_mite": (
        "Tomato",
        "Spider Mites (Two-Spotted Spider Mite)",
    ),
    "Tomato___Target_Spot": ("Tomato", "Target Spot"),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("Tomato", "Yellow Leaf Curl Virus"),
    "Tomato___Tomato_mosaic_virus": ("Tomato", "Tomato Mosaic Virus"),
    "Tomato___healthy": ("Tomato", "Healthy"),
}


class ModelLoadError(RuntimeError):
    """Raised when the trained model checkpoint or metadata cannot be loaded safely."""


class InferenceError(RuntimeError):
    """Raised when model inference fails or produces invalid non-finite outputs."""


class OODArtifactError(RuntimeError):
    """Raised when the RMD OOD detector artifact is missing, invalid, or incompatible."""


def _validate_ood_operating_point(operating_point: str) -> str:
    """Validate that the configured OOD calibration operating point is supported."""
    if operating_point not in OOD_OPERATING_POINT_KEYS:
        raise OODArtifactError(
            f"Unsupported OOD operating point {operating_point!r}. "
            f"Expected one of {sorted(OOD_OPERATING_POINT_KEYS)}."
        )
    return operating_point


def _load_rmd_detector(
    artifact_path: Path,
    expected_num_classes: int,
    expected_embedding_dim: int,
    operating_point: str,
    device: torch.device,
) -> dict[str, Any]:
    """Load and strictly validate the Relative Mahalanobis Distance (RMD) artifact."""
    op = _validate_ood_operating_point(operating_point)
    thr_key = OOD_OPERATING_POINT_KEYS[op]

    if not artifact_path.is_file():
        raise OODArtifactError(f"RMD OOD artifact not found: {artifact_path}")

    try:
        with np.load(artifact_path, allow_pickle=False) as data:
            keys = set(data.files)
            required = set(REQUIRED_RMD_KEYS) | {thr_key}
            missing = sorted(required - keys)
            if missing:
                raise OODArtifactError(
                    f"RMD OOD artifact missing required array(s): {missing}."
                )

            class_means = np.asarray(data["class_means"], dtype=np.float32)
            shared_precision = np.asarray(data["shared_precision"], dtype=np.float32)
            global_mean = np.asarray(data["global_mean"], dtype=np.float32)
            global_precision = np.asarray(data["global_precision"], dtype=np.float32)
            raw_threshold = np.asarray(data[thr_key], dtype=np.float64)
    except OODArtifactError:
        raise
    except Exception as exc:
        raise OODArtifactError(f"Failed to read RMD OOD artifact {artifact_path}: {exc}") from exc

    if class_means.shape != (expected_num_classes, expected_embedding_dim):
        raise OODArtifactError(
            f"RMD class_means shape mismatch: expected "
            f"{(expected_num_classes, expected_embedding_dim)}, got {class_means.shape}."
        )
    if shared_precision.shape != (expected_embedding_dim, expected_embedding_dim):
        raise OODArtifactError(
            f"RMD shared_precision shape mismatch: expected "
            f"{(expected_embedding_dim, expected_embedding_dim)}, got {shared_precision.shape}."
        )
    if global_mean.shape != (expected_embedding_dim,):
        raise OODArtifactError(
            f"RMD global_mean shape mismatch: expected {(expected_embedding_dim,)}, got {global_mean.shape}."
        )
    if global_precision.shape != (expected_embedding_dim, expected_embedding_dim):
        raise OODArtifactError(
            f"RMD global_precision shape mismatch: expected "
            f"{(expected_embedding_dim, expected_embedding_dim)}, got {global_precision.shape}."
        )
    if raw_threshold.size != 1:
        raise OODArtifactError(
            f"RMD threshold {thr_key!r} must be a scalar, got shape {raw_threshold.shape}."
        )

    for arr_name, arr in (
        ("class_means", class_means),
        ("shared_precision", shared_precision),
        ("global_mean", global_mean),
        ("global_precision", global_precision),
        (thr_key, raw_threshold),
    ):
        if not bool(np.all(np.isfinite(arr))):
            raise OODArtifactError(f"RMD array {arr_name!r} contains non-finite values.")

    threshold = float(raw_threshold.item())
    return {
        "class_means": torch.from_numpy(class_means).to(device=device, dtype=torch.float32),
        "shared_precision": torch.from_numpy(shared_precision).to(device=device, dtype=torch.float32),
        "global_mean": torch.from_numpy(global_mean).to(device=device, dtype=torch.float32),
        "global_precision": torch.from_numpy(global_precision).to(device=device, dtype=torch.float32),
        "threshold": threshold,
        "operating_point": op,
        "threshold_key": thr_key,
    }


def compute_rmd_score(
    embedding: torch.Tensor,
    ood_state: dict[str, Any],
) -> float:
    """Compute negative Relative Mahalanobis Distance score (higher = more in-distribution).

    Matches ``backend/training/calibrate_ood.py``:
      ``MD_c(x) = (f - mu_c)^T Sigma_shared^{-1} (f - mu_c)``
      ``MD_0(x) = (f - mu_0)^T Sigma_global^{-1} (f - mu_0)``
      ``score   = -(min_c MD_c(x) - MD_0(x))``
    """
    x = embedding.float()  # (1, D)
    means = ood_state["class_means"]  # (C, D)
    shared_prec = ood_state["shared_precision"]  # (D, D)
    global_mean = ood_state["global_mean"]  # (D,)
    global_prec = ood_state["global_precision"]  # (D, D)

    diff_c = x - means  # (C, D) via broadcast
    md_c = ((diff_c @ shared_prec) * diff_c).sum(dim=1)  # (C,)
    min_md = md_c.min()

    diff_0 = x - global_mean  # (1, D)
    md_0 = ((diff_0 @ global_prec) * diff_0).sum(dim=1).squeeze(0)

    rmd_score = -(min_md - md_0)
    if not bool(torch.isfinite(rmd_score).item()):
        raise InferenceError("RMD OOD detector produced a non-finite score.")
    return float(rmd_score.item())


def format_class_label(class_name: str) -> tuple[str, str]:
    """Return ``(plant_name, disease_name)`` for a canonical PlantVillage label."""
    if class_name in HUMAN_READABLE_LABELS:
        return HUMAN_READABLE_LABELS[class_name]

    if "___" in class_name:
        raw_plant, raw_disease = class_name.split("___", 1)
    else:
        raw_plant, raw_disease = "Plant", class_name

    plant_name = raw_plant.replace(",_", " ").replace("_", " ").strip().title()
    disease_name = raw_disease.replace("_", " ").strip().title()
    return plant_name, disease_name


def _validate_threshold(threshold: float) -> float:
    """Validate that the provisional uncertainty threshold lies strictly in ``(0, 1)``."""
    try:
        value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ModelLoadError(f"Invalid uncertainty threshold {threshold!r}.") from exc
    if not (0.0 < value < 1.0):
        raise ModelLoadError(
            f"Uncertainty threshold must be strictly between 0 and 1, got {value}."
        )
    return value


def _validate_class_mapping(mapping: Any, expected_num_classes: int, source: str) -> dict[str, int]:
    """Validate that a class mapping is a contiguous ``0..N-1`` dict of expected length."""
    if not isinstance(mapping, dict) or not mapping:
        raise ModelLoadError(f"Invalid or empty class_to_index mapping in {source}.")

    normalized: dict[str, int] = {}
    for label, idx in mapping.items():
        if not isinstance(label, str) or isinstance(idx, bool) or not isinstance(idx, int):
            raise ModelLoadError(f"Invalid class_to_index entry in {source}: {label!r}: {idx!r}.")
        normalized[label] = idx

    if len(normalized) != expected_num_classes:
        raise ModelLoadError(
            f"Expected {expected_num_classes} classes in {source}, found {len(normalized)}."
        )

    expected_indices = list(range(expected_num_classes))
    if sorted(normalized.values()) != expected_indices:
        raise ModelLoadError(
            f"class_to_index indices in {source} must be contiguous 0..{expected_num_classes - 1}, "
            f"got {sorted(normalized.values())}."
        )
    return normalized


class PlantDiseaseInferenceService:
    """Singleton-style inference service backed by the trained EfficientNet-B0 checkpoint."""

    def __init__(
        self,
        model_path: Path | None = None,
        class_map_path: Path | None = None,
        device: str | None = None,
        uncertainty_threshold: float | None = None,
        expected_arch: str = DEFAULT_EXPECTED_ARCH,
        expected_num_classes: int = DEFAULT_EXPECTED_NUM_CLASSES,
        ood_artifact_path: Path | None = None,
        ood_operating_point: str | None = None,
    ) -> None:
        env_model_path = os.getenv("VERDANT_MODEL_PATH")
        env_class_map_path = os.getenv("VERDANT_CLASS_MAP_PATH")
        env_device = os.getenv("VERDANT_DEVICE")
        env_threshold = os.getenv("VERDANT_UNCERTAINTY_THRESHOLD")
        env_ood_path = os.getenv("VERDANT_OOD_ARTIFACT_PATH")
        env_ood_op = os.getenv("VERDANT_OOD_OPERATING_POINT")

        self.model_path = Path(model_path or env_model_path or DEFAULT_MODEL_PATH)
        if class_map_path is not None:
            self.class_map_path = Path(class_map_path)
        elif env_class_map_path:
            self.class_map_path = Path(env_class_map_path)
        else:
            # Prefer sibling class_to_index.json alongside the configured model path.
            self.class_map_path = self.model_path.parent / "class_to_index.json"

        self.ood_artifact_path = Path(ood_artifact_path or env_ood_path or DEFAULT_OOD_ARTIFACT_PATH)
        self.ood_operating_point = ood_operating_point or env_ood_op or DEFAULT_OOD_OPERATING_POINT

        self.device_pref = device or env_device or "auto"
        raw_threshold = (
            uncertainty_threshold
            if uncertainty_threshold is not None
            else (float(env_threshold) if env_threshold is not None else DEFAULT_UNCERTAINTY_THRESHOLD)
        )
        self.uncertainty_threshold = _validate_threshold(raw_threshold)
        self.expected_arch = expected_arch
        self.expected_num_classes = expected_num_classes

        self.model: torch.nn.Module | None = None
        self.device: torch.device | None = None
        self.class_to_index: dict[str, int] = {}
        self.index_to_class: list[str] = []
        self.image_size: tuple[int, int] = (224, 224)
        self.pad_color: tuple[int, int, int] = (0, 0, 0)
        self.mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
        self.std: tuple[float, float, float] = (0.229, 0.224, 0.225)
        self.normalize_transform: transforms.Normalize | None = None
        self.arch: str = ""
        self.num_classes: int = 0
        self.embedding_dim: int = 0
        self.is_loaded: bool = False

        # OOD state (explicitly tracked; never silently assumed available).
        self.ood_state: dict[str, Any] | None = None
        self.ood_available: bool = False
        self.ood_error: str | None = None
        self.ood_threshold: float | None = None

    def load(self) -> None:
        """Load and strictly validate checkpoint weights and metadata once at startup."""
        if self.is_loaded:
            return

        if not self.model_path.is_file():
            raise ModelLoadError(f"Model checkpoint not found: {self.model_path}")
        if not self.class_map_path.is_file():
            raise ModelLoadError(f"Saved class mapping file not found: {self.class_map_path}")

        try:
            saved_map_raw = json.loads(self.class_map_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelLoadError(f"Failed to read class mapping JSON {self.class_map_path}: {exc}") from exc

        saved_class_map = _validate_class_mapping(
            saved_map_raw,
            expected_num_classes=self.expected_num_classes,
            source=str(self.class_map_path),
        )

        try:
            checkpoint = load_checkpoint(self.model_path, map_location="cpu")
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
            raise ModelLoadError(f"Failed to load model checkpoint {self.model_path}: {exc}") from exc

        arch = checkpoint.get("arch")
        if arch != self.expected_arch:
            raise ModelLoadError(
                f"Checkpoint architecture mismatch: expected {self.expected_arch!r}, got {arch!r}."
            )

        num_classes = checkpoint.get("num_classes")
        if isinstance(num_classes, bool) or num_classes != self.expected_num_classes:
            raise ModelLoadError(
                f"Checkpoint num_classes mismatch: expected {self.expected_num_classes}, got {num_classes!r}."
            )

        ckpt_class_map = _validate_class_mapping(
            checkpoint.get("class_to_index"),
            expected_num_classes=self.expected_num_classes,
            source=f"checkpoint:{self.model_path.name}",
        )
        if ckpt_class_map != saved_class_map:
            raise ModelLoadError(
                "Checkpoint class_to_index does not match saved class_to_index.json."
            )

        image_size_raw = checkpoint.get("image_size")
        pad_color_raw = checkpoint.get("pad_color")
        norm_raw = checkpoint.get("normalization")
        if (
            not isinstance(image_size_raw, (list, tuple))
            or len(image_size_raw) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in image_size_raw)
        ):
            raise ModelLoadError(f"Invalid checkpoint image_size metadata: {image_size_raw!r}.")
        if (
            not isinstance(pad_color_raw, (list, tuple))
            or len(pad_color_raw) != 3
            or any(isinstance(v, bool) or not isinstance(v, int) or not (0 <= v <= 255) for v in pad_color_raw)
        ):
            raise ModelLoadError(f"Invalid checkpoint pad_color metadata: {pad_color_raw!r}.")
        if (
            not isinstance(norm_raw, dict)
            or not isinstance(norm_raw.get("mean"), (list, tuple))
            or not isinstance(norm_raw.get("std"), (list, tuple))
            or len(norm_raw["mean"]) != 3
            or len(norm_raw["std"]) != 3
            or any(float(s) <= 0.0 for s in norm_raw["std"])
        ):
            raise ModelLoadError(f"Invalid checkpoint normalization metadata: {norm_raw!r}.")

        state_dict = checkpoint.get("model_state_dict")
        if not isinstance(state_dict, dict) or not state_dict:
            raise ModelLoadError("Checkpoint is missing a valid 'model_state_dict'.")

        dropout = float((checkpoint.get("config") or {}).get("dropout", 0.3))
        try:
            device = resolve_device(self.device_pref)
            model = build_efficientnet_b0(
                num_classes=self.expected_num_classes,
                pretrained=False,
                dropout=dropout,
            )
            model.load_state_dict(state_dict, strict=True)
            model.to(device)
            model.eval()
        except Exception as exc:
            raise ModelLoadError(f"Failed to initialize model from checkpoint: {exc}") from exc

        self.model = model
        self.device = device
        self.arch = arch
        self.num_classes = int(num_classes)
        self.embedding_dim = int(model.classifier[-1].in_features)
        self.class_to_index = ckpt_class_map
        self.index_to_class = [
            label for label, _ in sorted(ckpt_class_map.items(), key=lambda kv: kv[1])
        ]
        self.image_size = (int(image_size_raw[0]), int(image_size_raw[1]))
        self.pad_color = (int(pad_color_raw[0]), int(pad_color_raw[1]), int(pad_color_raw[2]))
        self.mean = (
            float(norm_raw["mean"][0]),
            float(norm_raw["mean"][1]),
            float(norm_raw["mean"][2]),
        )
        self.std = (
            float(norm_raw["std"][0]),
            float(norm_raw["std"][1]),
            float(norm_raw["std"][2]),
        )
        self.normalize_transform = transforms.Normalize(mean=self.mean, std=self.std)
        self.is_loaded = True

        # Load and strictly validate optional RMD OOD detector artifact.
        # If missing/invalid, preserve the loaded classifier and explicitly report OOD unavailable.
        try:
            self.ood_state = _load_rmd_detector(
                artifact_path=self.ood_artifact_path,
                expected_num_classes=self.num_classes,
                expected_embedding_dim=self.embedding_dim,
                operating_point=self.ood_operating_point,
                device=device,
            )
            self.ood_available = True
            self.ood_error = None
            self.ood_threshold = float(self.ood_state["threshold"])
        except OODArtifactError as exc:
            self.ood_state = None
            self.ood_available = False
            self.ood_error = str(exc)
            self.ood_threshold = None

    def _preprocess_to_tensor(self, image_bytes: bytes) -> torch.Tensor:
        """Reuse ``preprocessing_service.preprocess_image`` and apply checkpoint ImageNet norm."""
        assert self.normalize_transform is not None and self.device is not None
        array_chw = preprocess_image(
            image_bytes=image_bytes,
            target_size=self.image_size,
            pad_color=self.pad_color,
            channel_first=True,
        )
        tensor = torch.from_numpy(array_chw)
        tensor = self.normalize_transform(tensor)
        return tensor.unsqueeze(0).to(self.device)

    def _forward_embedding_and_logits(
        self,
        input_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract penultimate embedding and classification logits in one forward pass."""
        assert self.model is not None
        embedding = self.model.avgpool(self.model.features(input_tensor)).flatten(1)
        logits = self.model.classifier(embedding)
        return embedding, logits

    def predict(self, image_bytes: bytes, top_k: int = 3) -> dict[str, Any]:
        """Run single-pass inference + RMD OOD screening on validated image bytes.

        Raises:
            ModelLoadError: If the service has not been loaded.
            ImagePreprocessingError: If image decoding or preprocessing fails.
            InferenceError: If forward pass fails or produces non-finite outputs.
        """
        if not self.is_loaded or self.model is None or self.device is None:
            raise ModelLoadError("Inference model is not loaded.")
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}.")

        # Propagate ImagePreprocessingError cleanly so API can respond with HTTP 400.
        input_tensor = self._preprocess_to_tensor(image_bytes)
        k = min(top_k, self.num_classes)

        try:
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            t_start = time.perf_counter()

            with torch.inference_mode():
                embedding, logits = self._forward_embedding_and_logits(input_tensor)
                if logits.ndim != 2 or logits.shape[1] != self.num_classes:
                    raise InferenceError(
                        f"Unexpected logits shape {tuple(logits.shape)}; "
                        f"expected (1, {self.num_classes})."
                    )
                if not bool(torch.isfinite(logits).all().item()):
                    raise InferenceError("Model produced non-finite logits.")

                ood_score: float | None = None
                is_ood: bool | None = None
                if self.ood_available and self.ood_state is not None:
                    ood_score = compute_rmd_score(embedding, self.ood_state)
                    is_ood = ood_score < float(self.ood_state["threshold"])

                probs = torch.softmax(logits, dim=1)
                if not bool(torch.isfinite(probs).all().item()):
                    raise InferenceError("Model produced non-finite probabilities.")

                top_probs, top_indices = torch.topk(probs[0], k=k, largest=True, sorted=True)

            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            inference_time_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError(f"Inference execution failed: {exc}") from exc

        model_info = {
            "arch": self.arch,
            "num_classes": self.num_classes,
            "device": str(self.device),
        }

        if self.ood_available and self.ood_state is not None:
            ood_info: dict[str, Any] = {
                "available": True,
                "status": "out_of_distribution" if is_ood else "in_distribution",
                "is_ood": bool(is_ood),
                "method": OOD_METHOD_NAME,
                "score": round(ood_score, 6) if ood_score is not None else None,
                "threshold": round(float(self.ood_state["threshold"]), 6),
                "calibration_operating_point": self.ood_state["operating_point"],
                "supported_crops": list(SUPPORTED_CROPS),
                "error": None,
            }
        else:
            ood_info = {
                "available": False,
                "status": "unavailable",
                "is_ood": None,
                "method": OOD_METHOD_NAME,
                "score": None,
                "threshold": None,
                "calibration_operating_point": self.ood_operating_point,
                "supported_crops": list(SUPPORTED_CROPS),
                "error": self.ood_error or "OOD detector artifact is unavailable.",
            }

        # Do NOT present a predicted disease as a valid diagnosis when OOD is detected.
        if is_ood is True:
            return {
                "prediction_status": "out_of_distribution",
                "diagnosis_available": False,
                "supported_crops": list(SUPPORTED_CROPS),
                "predicted_class": None,
                "plant_name": None,
                "disease_name": None,
                "is_healthy": None,
                "confidence_percent": None,
                "top_k": [],
                "uncertainty": {
                    "status": "out_of_distribution",
                    "is_uncertain": True,
                    "threshold": self.uncertainty_threshold,
                    "threshold_type": PROVISIONAL_THRESHOLD_TYPE,
                    "note": OOD_REJECTION_NOTE,
                },
                "ood": ood_info,
                "inference_time_ms": inference_time_ms,
                "model": model_info,
            }

        top_predictions: list[dict[str, Any]] = []
        for rank, (prob_t, idx_t) in enumerate(zip(top_probs, top_indices), start=1):
            cls_name = self.index_to_class[int(idx_t.item())]
            plant_name, disease_name = format_class_label(cls_name)
            prob = float(prob_t.item())
            top_predictions.append(
                {
                    "rank": rank,
                    "class_name": cls_name,
                    "plant_name": plant_name,
                    "disease_name": disease_name,
                    "probability": round(prob, 6),
                    "confidence_percent": round(prob * 100.0, 2),
                }
            )

        best = top_predictions[0]
        is_healthy = best["class_name"].lower().endswith("___healthy")
        is_uncertain = float(top_probs[0].item()) < self.uncertainty_threshold
        pred_status = "uncertain" if is_uncertain else "above_threshold"
        uncertainty_note = (
            UNCERTAINTY_NOTE if self.ood_available else f"{UNCERTAINTY_NOTE} {OOD_UNAVAILABLE_NOTE}"
        )

        return {
            "prediction_status": pred_status,
            "diagnosis_available": True,
            "supported_crops": list(SUPPORTED_CROPS),
            "predicted_class": best["class_name"],
            "plant_name": best["plant_name"],
            "disease_name": best["disease_name"],
            "is_healthy": is_healthy,
            "confidence_percent": best["confidence_percent"],
            "top_k": top_predictions,
            "uncertainty": {
                "status": pred_status,
                "is_uncertain": is_uncertain,
                "threshold": self.uncertainty_threshold,
                "threshold_type": PROVISIONAL_THRESHOLD_TYPE,
                "note": uncertainty_note,
            },
            "ood": ood_info,
            "inference_time_ms": inference_time_ms,
            "model": model_info,
        }
