"""Deterministic pairwise visual progression comparison engine for VERDANT AI.

Compares two ``VisualMetricsResult`` observations from ``visual_metrics_service``
without modifying segmentation logic or inferring biological recovery or disease
severity from images or AI confidence.

Design guarantees:
  - Uses explicit, configurable, *provisional engineering thresholds* (never
    presented as scientifically validated clinical constants).
  - Never classifies improvement or deterioration from one isolated metric:
    both ``discolored_area_pct`` and ``green_tissue_ratio`` must agree and
    exceed their respective provisional deadbands.
  - Always returns ``inconclusive`` for non-comparable pairs, structural viral
    diseases (TYLCV, ToMV), uncertain predictions, or unavailable OOD screening.
  - Always returns ``not_eligible`` for out-of-distribution observations.
  - Never calculates a biological recovery score, never emits treatment advice,
    and never uses automated statuses such as cured, recovered, or biologically
    recovered.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Final

import cv2
import numpy as np

from app.services.preprocessing_service import ImagePreprocessingError, decode_image_to_rgb
from app.services.visual_metrics_service import (
    MAX_ANALYSIS_DIM,
    MIN_BLUR_SCORE,
    WARN_DEEP_SHADOW_RATIO_IN_MASK,
    VisualMetricsResult,
    _resize_for_analysis,
    _segment_leaf_conservative,
)

COMPARISON_METHOD_VERSION: Final[str] = "visual_progression_compare_v1"
CONTINUITY_METHOD_VERSION: Final[str] = "leaf_geometry_continuity_v1"
PROVISIONAL_THRESHOLD_TYPE: Final[str] = "provisional_engineering_threshold"

ALLOWED_LEAF_CONTINUITY: Final[frozenset[str]] = frozenset(
    {"user_confirmed_same_leaf", "different_leaf_or_view", "unverified"}
)
CONTINUITY_NOTE: Final[str] = (
    "Physical leaf identity cannot be automatically proven from photographs alone. "
    "Geometric shape checks only flag strong structural or view mismatches, and "
    "user confirmation is an attestation rather than automated proof."
)

SUPPORTED_CROPS: Final[frozenset[str]] = frozenset({"Tomato", "Potato", "Bell Pepper"})
STRUCTURAL_NON_COLOR_CLASSES: Final[frozenset[str]] = frozenset(
    {
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "Tomato___Tomato_mosaic_virus",
    }
)
ALLOWED_STATUSES: Final[frozenset[str]] = frozenset(
    {
        "baseline_only",
        "visual_improvement_observed",
        "visual_deterioration_observed",
        "inconclusive",
        "not_eligible",
    }
)

DISCLAIMER: Final[str] = (
    "These statuses describe visible image measurements between two photographs "
    "only, evaluated using provisional engineering thresholds. They cannot "
    "automatically prove that two photographs show the same physical leaf, do not "
    "measure disease severity, do not use AI confidence to infer progress, and do "
    "not prove cure, recovery, or biological recovery. Consult a qualified agronomist "
    "or local agricultural extension service before making crop-management decisions."
)


@dataclass(frozen=True, slots=True)
class ComparisonConfig:
    """Configurable provisional engineering thresholds for comparability and change.

    These values are conservative defaults for software comparison, not
    scientifically validated agronomic or diagnostic thresholds.
    """

    max_brightness_delta: float = 40.0
    max_blur_ratio: float = 3.0
    min_blur_score: float = MIN_BLUR_SCORE
    max_coverage_delta: float = 0.25
    warn_shadow_ratio: float = WARN_DEEP_SHADOW_RATIO_IN_MASK
    discolored_deadband_pp: float = 2.0
    green_ratio_deadband: float = 0.03
    max_continuity_aspect_ratio_diff: float = 1.45
    max_continuity_solidity_diff: float = 0.28
    max_continuity_hu_distance: float = 2.0

    def __post_init__(self) -> None:
        for field_name in (
            "max_brightness_delta",
            "max_blur_ratio",
            "min_blur_score",
            "max_coverage_delta",
            "warn_shadow_ratio",
            "discolored_deadband_pp",
            "green_ratio_deadband",
            "max_continuity_aspect_ratio_diff",
            "max_continuity_solidity_diff",
            "max_continuity_hu_distance",
        ):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"ComparisonConfig.{field_name} must be a finite number.")
            if val <= 0.0:
                raise ValueError(f"ComparisonConfig.{field_name} must be > 0, got {val}.")
        if self.max_blur_ratio <= 1.0:
            raise ValueError(f"max_blur_ratio must be > 1.0, got {self.max_blur_ratio}.")
        if self.max_continuity_aspect_ratio_diff <= 1.0:
            raise ValueError(
                f"max_continuity_aspect_ratio_diff must be > 1.0, got {self.max_continuity_aspect_ratio_diff}."
            )
        if self.max_continuity_solidity_diff > 1.0:
            raise ValueError(
                f"max_continuity_solidity_diff must be <= 1.0, got {self.max_continuity_solidity_diff}."
            )
        if self.max_coverage_delta > 1.0:
            raise ValueError(f"max_coverage_delta must be <= 1.0, got {self.max_coverage_delta}.")
        if self.warn_shadow_ratio > 1.0:
            raise ValueError(f"warn_shadow_ratio must be <= 1.0, got {self.warn_shadow_ratio}.")
        if self.green_ratio_deadband > 1.0:
            raise ValueError(f"green_ratio_deadband must be <= 1.0, got {self.green_ratio_deadband}.")
        if self.discolored_deadband_pp > 100.0:
            raise ValueError(
                f"discolored_deadband_pp must be <= 100.0, got {self.discolored_deadband_pp}."
            )

    def to_thresholds_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ObservationMetadata:
    """Optional eligibility and crop context for a visual observation.

    Intentionally omits AI confidence scores so recovery comparison cannot
    infer biological improvement or deterioration from model confidence.
    """

    prediction_status: str | None = None
    diagnosis_available: bool | None = None
    predicted_class: str | None = None
    crop: str | None = None
    ood_available: bool | None = None
    ood_status: str | None = None
    is_ood: bool | None = None
    is_uncertain: bool | None = None
    leaf_continuity: str | None = None
    provider: str | None = None


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """Structured deterministic output of pairwise visual progression comparison."""

    status: str
    baseline_metrics: dict[str, Any] | None
    followup_metrics: dict[str, Any] | None
    deltas: dict[str, float | int | None] | None
    comparability: dict[str, Any]
    warnings: tuple[str, ...] = field(default_factory=tuple)
    method_version: str = COMPARISON_METHOD_VERSION
    disclaimer: str = DISCLAIMER
    continuity: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        data: dict[str, Any] = {
            "status": self.status,
            "baseline_metrics": self.baseline_metrics,
            "followup_metrics": self.followup_metrics,
            "deltas": self.deltas,
            "comparability": self.comparability,
            "warnings": list(self.warnings),
            "method_version": self.method_version,
            "disclaimer": self.disclaimer,
        }
        if self.continuity is not None:
            data["continuity"] = self.continuity
        return data


def _extract_leaf_geometry(image_bytes: bytes) -> tuple[dict[str, Any] | None, str | None]:
    """Extract lighting-tolerant geometric shape features from a leaf photo."""
    if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
        return None, "empty_image_bytes"
    try:
        rgb = decode_image_to_rgb(bytes(image_bytes))
    except ImagePreprocessingError:
        return None, "invalid_image_bytes"
    try:
        work_rgb = _resize_for_analysis(rgb, max_dim=MAX_ANALYSIS_DIM)
        gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB)
        leaf_mask, _, seg_error = _segment_leaf_conservative(hsv, lab, gray)
        if leaf_mask is None:
            return None, seg_error or "segmentation_failed"
        mask_u8 = leaf_mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, "no_contour_found"
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area <= 0.0:
            return None, "zero_contour_area"
        (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
        short_side = max(1.0, min(float(rw), float(rh)))
        long_side = max(float(rw), float(rh))
        aspect_ratio = long_side / short_side
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        solidity = (area / hull_area) if hull_area > 0.0 else 0.0
        hu_raw = cv2.HuMoments(cv2.moments(mask_u8)).flatten()[:4]
        hu_log = [
            0.0 if abs(float(v)) < 1e-12 else (-math.copysign(1.0, float(v)) * math.log10(abs(float(v))))
            for v in hu_raw
        ]
        return {
            "aspect_ratio": aspect_ratio,
            "solidity": solidity,
            "hu_log": hu_log,
        }, None
    except cv2.error as exc:
        return None, f"opencv_error: {exc}"


def assess_leaf_view_continuity(
    baseline_bytes: bytes | None,
    followup_bytes: bytes | None,
    *,
    config: ComparisonConfig | None = None,
) -> dict[str, Any]:
    """Conservative lighting-tolerant geometry check to flag major leaf/view mismatches.

    NOTE: Passing this check NEVER proves two photographs show the same physical
    leaf; ``identity_proven`` is always ``False``.
    """
    cfg = config if config is not None else ComparisonConfig()
    b_geom, b_err = _extract_leaf_geometry(baseline_bytes or b"")
    if b_geom is None:
        return {
            "available": False,
            "status": "unavailable",
            "identity_proven": False,
            "reason": f"baseline_{b_err}",
            "metrics": None,
            "method_version": CONTINUITY_METHOD_VERSION,
            "note": CONTINUITY_NOTE,
        }
    f_geom, f_err = _extract_leaf_geometry(followup_bytes or b"")
    if f_geom is None:
        return {
            "available": False,
            "status": "unavailable",
            "identity_proven": False,
            "reason": f"followup_{f_err}",
            "metrics": None,
            "method_version": CONTINUITY_METHOD_VERSION,
            "note": CONTINUITY_NOTE,
        }

    b_ar = float(b_geom["aspect_ratio"])
    f_ar = float(f_geom["aspect_ratio"])
    ar_ratio = max(b_ar, f_ar) / max(1e-6, min(b_ar, f_ar))
    sol_delta = abs(float(b_geom["solidity"]) - float(f_geom["solidity"]))
    hu_dist = sum(
        abs(float(a) - float(b))
        for a, b in zip(b_geom["hu_log"], f_geom["hu_log"])
    )

    mismatch_reasons: list[str] = []
    if ar_ratio > cfg.max_continuity_aspect_ratio_diff:
        mismatch_reasons.append("aspect_ratio_mismatch")
    if sol_delta > cfg.max_continuity_solidity_diff:
        mismatch_reasons.append("leaf_solidity_mismatch")
    if hu_dist > cfg.max_continuity_hu_distance:
        mismatch_reasons.append("leaf_silhouette_mismatch")

    return {
        "available": True,
        "status": "likely_different_view" if mismatch_reasons else "no_major_mismatch_detected",
        "identity_proven": False,
        "reason": mismatch_reasons[0] if mismatch_reasons else None,
        "mismatch_reasons": mismatch_reasons,
        "metrics": {
            "aspect_ratio_ratio": round(ar_ratio, 4),
            "solidity_delta": round(sol_delta, 4),
            "hu_distance": round(hu_dist, 4),
        },
        "method_version": CONTINUITY_METHOD_VERSION,
        "note": CONTINUITY_NOTE,
    }


def _dedupe(items: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items))


def _is_valid_number(value: Any, low: float, high: float | None = None) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if not math.isfinite(float(value)):
        return False
    if float(value) < low:
        return False
    if high is not None and float(value) > high:
        return False
    return True


def _serialize_metrics(metrics: VisualMetricsResult | None) -> dict[str, Any] | None:
    if not isinstance(metrics, VisualMetricsResult):
        return None
    return {
        "available": metrics.available,
        "status": metrics.status,
        "reason": metrics.reason,
        "warnings": list(metrics.warnings),
        "leaf_mask_coverage": metrics.leaf_mask_coverage,
        "green_tissue_ratio": metrics.green_tissue_ratio,
        "discolored_area_pct": metrics.discolored_area_pct,
        "lesion_region_count": metrics.lesion_region_count,
        "mean_brightness": metrics.mean_brightness,
        "blur_score": metrics.blur_score,
        "shadow_ratio_in_mask": metrics.shadow_ratio_in_mask,
        "unclassified_ratio_in_mask": metrics.unclassified_ratio_in_mask,
        "method_version": metrics.method_version,
    }


def _validate_metrics_usable(metrics: Any, role: str) -> tuple[bool, list[str]]:
    if not isinstance(metrics, VisualMetricsResult):
        return False, [f"{role}_metrics_missing_or_invalid"]
    if not metrics.available or metrics.status != "ok":
        return False, [f"{role}_metrics_unavailable"]

    reasons: list[str] = []
    if not isinstance(metrics.method_version, str) or not metrics.method_version.strip():
        reasons.append(f"{role}_method_version_missing")
    if not _is_valid_number(metrics.leaf_mask_coverage, 0.0, 1.0):
        reasons.append(f"{role}_invalid_leaf_mask_coverage")
    if not _is_valid_number(metrics.green_tissue_ratio, 0.0, 1.0):
        reasons.append(f"{role}_invalid_green_tissue_ratio")
    if not _is_valid_number(metrics.discolored_area_pct, 0.0, 100.0):
        reasons.append(f"{role}_invalid_discolored_area_pct")
    if (
        isinstance(metrics.lesion_region_count, bool)
        or not isinstance(metrics.lesion_region_count, int)
        or metrics.lesion_region_count < 0
    ):
        reasons.append(f"{role}_invalid_lesion_region_count")
    if not _is_valid_number(metrics.mean_brightness, 0.0, 255.0):
        reasons.append(f"{role}_invalid_mean_brightness")
    if not _is_valid_number(metrics.blur_score, 0.0, None):
        reasons.append(f"{role}_invalid_blur_score")
    if metrics.shadow_ratio_in_mask is not None and not _is_valid_number(
        metrics.shadow_ratio_in_mask, 0.0, 1.0
    ):
        reasons.append(f"{role}_invalid_shadow_ratio")
    return len(reasons) == 0, reasons


def _is_ood_meta(meta: ObservationMetadata | None) -> bool:
    if meta is None:
        return False
    if meta.provider == "gemini_vision":
        return (
            meta.prediction_status == "out_of_distribution"
            or meta.ood_status == "out_of_distribution"
            or meta.is_ood is True
        )
    return (
        meta.prediction_status == "out_of_distribution"
        or meta.ood_status == "out_of_distribution"
        or meta.is_ood is True
        or meta.diagnosis_available is False
    )


def _check_meta_eligibility(meta: ObservationMetadata | None, role: str) -> tuple[bool, list[str]]:
    """Return ``(is_blocking, reasons)`` for non-OOD metadata gates."""
    if meta is None:
        return False, []

    reasons: list[str] = []
    # Gemini Vision observations do not use EfficientNet RMD OOD vectors.
    # For non-Gemini (legacy RMD) observations, require verified in-distribution screening.
    if meta.provider != "gemini_vision":
        if (
            meta.ood_available is False
            or meta.ood_status == "unavailable"
            or meta.ood_available is not True
            or meta.ood_status != "in_distribution"
            or meta.is_ood is not False
        ):
            reasons.append(f"{role}_ood_screening_unavailable")

    # Uncertain predictions never produce improvement or deterioration states.
    if (
        meta.prediction_status == "uncertain"
        or meta.is_uncertain is True
        or (meta.prediction_status is not None and meta.prediction_status != "above_threshold")
    ):
        reasons.append(f"{role}_prediction_uncertain")

    # Supported crop check when crop is supplied.
    if meta.crop is not None:
        crop_norm = meta.crop.strip()
        if crop_norm not in SUPPORTED_CROPS:
            reasons.append(f"{role}_unsupported_crop")

    # Structural / non-color viral disease limitation.
    if meta.predicted_class in STRUCTURAL_NON_COLOR_CLASSES:
        reasons.append(f"{role}_structural_disease_color_limitation")

    return len(reasons) > 0, reasons


def _build_comparability(
    *,
    comparable: bool,
    blocking_reasons: list[str],
    quality_warnings: list[str],
    checks: dict[str, bool | None],
    cfg: ComparisonConfig,
) -> dict[str, Any]:
    return {
        "comparable": comparable,
        "blocking_reasons": list(dict.fromkeys(blocking_reasons)),
        "quality_warnings": list(dict.fromkeys(quality_warnings)),
        "checks": checks,
        "threshold_type": PROVISIONAL_THRESHOLD_TYPE,
        "thresholds": cfg.to_thresholds_dict(),
    }


def _compute_deltas(
    baseline: VisualMetricsResult,
    followup: VisualMetricsResult,
) -> dict[str, float | int | None]:
    assert baseline.discolored_area_pct is not None and followup.discolored_area_pct is not None
    assert baseline.green_tissue_ratio is not None and followup.green_tissue_ratio is not None
    assert baseline.lesion_region_count is not None and followup.lesion_region_count is not None
    assert baseline.leaf_mask_coverage is not None and followup.leaf_mask_coverage is not None
    assert baseline.mean_brightness is not None and followup.mean_brightness is not None
    assert baseline.blur_score is not None and followup.blur_score is not None

    min_blur = min(baseline.blur_score, followup.blur_score)
    max_blur = max(baseline.blur_score, followup.blur_score)
    blur_ratio: float | None = round(max_blur / min_blur, 4) if min_blur > 0.0 else None

    return {
        "discolored_area_pct": round(followup.discolored_area_pct - baseline.discolored_area_pct, 2),
        "green_tissue_ratio": round(followup.green_tissue_ratio - baseline.green_tissue_ratio, 4),
        "lesion_region_count": int(followup.lesion_region_count - baseline.lesion_region_count),
        "leaf_mask_coverage": round(followup.leaf_mask_coverage - baseline.leaf_mask_coverage, 4),
        "mean_brightness": round(followup.mean_brightness - baseline.mean_brightness, 2),
        "blur_score": round(followup.blur_score - baseline.blur_score, 2),
        "blur_ratio": blur_ratio,
    }


def compare_visual_observations(
    baseline_metrics: VisualMetricsResult | None,
    followup_metrics: VisualMetricsResult | None = None,
    *,
    baseline_meta: ObservationMetadata | None = None,
    followup_meta: ObservationMetadata | None = None,
    continuity_check: dict[str, Any] | None = None,
    config: ComparisonConfig | None = None,
) -> ComparisonResult:
    """Deterministically compare a baseline observation with an optional follow-up.

    Returns ``ComparisonResult`` whose ``status`` is strictly one of:
      ``baseline_only``, ``visual_improvement_observed``,
      ``visual_deterioration_observed``, ``inconclusive``, or ``not_eligible``.
    """
    cfg = config if config is not None else ComparisonConfig()
    b_dict = _serialize_metrics(baseline_metrics)
    f_dict = _serialize_metrics(followup_metrics)

    warnings: list[str] = []
    blocking_reasons: list[str] = []
    quality_warnings: list[str] = []
    checks: dict[str, bool | None] = {
        "both_metrics_available": None,
        "same_method_version": None,
        "same_supported_crop": None,
        "brightness_comparable": None,
        "blur_comparable": None,
        "coverage_comparable": None,
        "no_uneven_lighting_warning": None,
        "no_shadow_warning": None,
        "no_structural_disease_limit": None,
        "eligible_prediction_metadata": None,
        "leaf_continuity_confirmed": None,
        "no_major_view_mismatch": None,
    }

    user_attestation = (
        followup_meta.leaf_continuity
        if (followup_meta is not None and followup_meta.leaf_continuity in ALLOWED_LEAF_CONTINUITY)
        else "unverified"
    )
    continuity_summary: dict[str, Any] = {
        "user_attestation": "baseline" if followup_metrics is None else user_attestation,
        "automated_check": continuity_check,
        "identity_proven": False,
        "note": CONTINUITY_NOTE,
    }

    # 1. OOD always takes strict priority -> not_eligible.
    ood_reasons: list[str] = []
    if _is_ood_meta(baseline_meta):
        ood_reasons.append("baseline_out_of_distribution")
    if followup_meta is not None and _is_ood_meta(followup_meta):
        ood_reasons.append("followup_out_of_distribution")
    if ood_reasons:
        checks["eligible_prediction_metadata"] = False
        return ComparisonResult(
            status="not_eligible",
            baseline_metrics=b_dict,
            followup_metrics=f_dict,
            deltas=None,
            comparability=_build_comparability(
                comparable=False,
                blocking_reasons=ood_reasons,
                quality_warnings=[],
                checks=checks,
                cfg=cfg,
            ),
            warnings=_dedupe(ood_reasons),
            continuity=continuity_summary,
        )

    # 2. Baseline-only state when no follow-up is provided.
    if followup_metrics is None:
        b_ok, b_err = _validate_metrics_usable(baseline_metrics, "baseline")
        if not b_ok:
            warnings.extend(b_err)
        _, b_meta_reasons = _check_meta_eligibility(baseline_meta, "baseline")
        warnings.extend(b_meta_reasons)
        checks["eligible_prediction_metadata"] = len(b_meta_reasons) == 0 if baseline_meta is not None else None
        checks["no_structural_disease_limit"] = (
            baseline_meta.predicted_class not in STRUCTURAL_NON_COLOR_CLASSES
            if baseline_meta is not None and baseline_meta.predicted_class is not None
            else None
        )
        return ComparisonResult(
            status="baseline_only",
            baseline_metrics=b_dict,
            followup_metrics=None,
            deltas=None,
            comparability=_build_comparability(
                comparable=False,
                blocking_reasons=["followup_not_provided"],
                quality_warnings=warnings,
                checks=checks,
                cfg=cfg,
            ),
            warnings=_dedupe(warnings),
            continuity=continuity_summary,
        )

    # 2b. Conservative physical leaf-continuity gate (fails closed when unverified/mismatched).
    if user_attestation == "different_leaf_or_view":
        checks["leaf_continuity_confirmed"] = False
        blocking_reasons.append("different_leaf_or_view_reported")
    elif user_attestation != "user_confirmed_same_leaf":
        checks["leaf_continuity_confirmed"] = False
        blocking_reasons.append("leaf_continuity_unverified")
    else:
        checks["leaf_continuity_confirmed"] = True
        quality_warnings.append("leaf_continuity_not_proven_by_cv")

    if continuity_check is not None:
        if continuity_check.get("available") is not True:
            checks["no_major_view_mismatch"] = None
            quality_warnings.append("continuity_check_unavailable")
        elif continuity_check.get("status") == "likely_different_view":
            checks["no_major_view_mismatch"] = False
            blocking_reasons.append("possible_different_leaf_or_view")
            quality_warnings.append("visual_continuity_mismatch_detected")
        else:
            checks["no_major_view_mismatch"] = True

    # 3. Validate metadata eligibility (OOD unavailable, uncertain, crop, structural disease).
    b_meta_block, b_meta_reasons = _check_meta_eligibility(baseline_meta, "baseline")
    f_meta_block, f_meta_reasons = _check_meta_eligibility(followup_meta, "followup")
    meta_reasons = b_meta_reasons + f_meta_reasons
    blocking_reasons.extend(meta_reasons)

    structural_hit = any("structural_disease_color_limitation" in r for r in meta_reasons)
    checks["no_structural_disease_limit"] = not structural_hit
    if structural_hit:
        quality_warnings.append(
            "automated_color_progression_not_supported_for_structural_viral_disease"
        )

    non_structural_meta_ok = not any(
        "structural_disease_color_limitation" not in r for r in meta_reasons
    )
    checks["eligible_prediction_metadata"] = (
        non_structural_meta_ok if (baseline_meta is not None or followup_meta is not None) else None
    )

    # Crop match check (case-insensitive when both supplied).
    if baseline_meta is not None and followup_meta is not None:
        b_crop = baseline_meta.crop.strip() if isinstance(baseline_meta.crop, str) else None
        f_crop = followup_meta.crop.strip() if isinstance(followup_meta.crop, str) else None
        if b_crop and f_crop:
            same_crop = b_crop.lower() == f_crop.lower()
            checks["same_supported_crop"] = (
                same_crop and (b_crop in SUPPORTED_CROPS) and (f_crop in SUPPORTED_CROPS)
            )
            if not same_crop:
                blocking_reasons.append("crop_mismatch")
        elif b_crop in SUPPORTED_CROPS or f_crop in SUPPORTED_CROPS:
            checks["same_supported_crop"] = False
            blocking_reasons.append("crop_metadata_incomplete")
    elif baseline_meta is not None or followup_meta is not None:
        checks["same_supported_crop"] = False
        blocking_reasons.append("crop_metadata_incomplete")

    # 4. Validate both VisualMetricsResult objects.
    b_ok, b_err = _validate_metrics_usable(baseline_metrics, "baseline")
    f_ok, f_err = _validate_metrics_usable(followup_metrics, "followup")
    checks["both_metrics_available"] = b_ok and f_ok
    if not b_ok:
        blocking_reasons.extend(b_err)
    if not f_ok:
        blocking_reasons.extend(f_err)

    deltas: dict[str, float | int | None] | None = None
    if b_ok and f_ok:
        assert baseline_metrics is not None and followup_metrics is not None
        same_method = baseline_metrics.method_version == followup_metrics.method_version
        checks["same_method_version"] = same_method
        if not same_method:
            blocking_reasons.append("method_version_mismatch")
        else:
            deltas = _compute_deltas(baseline_metrics, followup_metrics)

        # 5. Comparability quality checks.
        assert baseline_metrics.mean_brightness is not None and followup_metrics.mean_brightness is not None
        assert baseline_metrics.blur_score is not None and followup_metrics.blur_score is not None
        assert baseline_metrics.leaf_mask_coverage is not None and followup_metrics.leaf_mask_coverage is not None

        brightness_delta = abs(followup_metrics.mean_brightness - baseline_metrics.mean_brightness)
        brightness_ok = brightness_delta <= cfg.max_brightness_delta
        checks["brightness_comparable"] = brightness_ok
        if not brightness_ok:
            blocking_reasons.append("brightness_mismatch")

        min_blur = min(baseline_metrics.blur_score, followup_metrics.blur_score)
        max_blur = max(baseline_metrics.blur_score, followup_metrics.blur_score)
        blur_above_min = min_blur >= cfg.min_blur_score
        blur_ratio_ok = (min_blur > 0.0) and ((max_blur / min_blur) <= cfg.max_blur_ratio)
        checks["blur_comparable"] = blur_above_min and blur_ratio_ok
        if not blur_above_min:
            blocking_reasons.append("blur_below_minimum")
        if not blur_ratio_ok:
            blocking_reasons.append("blur_mismatch")

        coverage_delta = abs(followup_metrics.leaf_mask_coverage - baseline_metrics.leaf_mask_coverage)
        coverage_ok = coverage_delta <= cfg.max_coverage_delta
        checks["coverage_comparable"] = coverage_ok
        if not coverage_ok:
            blocking_reasons.append("framing_coverage_mismatch")

        uneven_detected = (
            "uneven_lighting" in baseline_metrics.warnings
            or "uneven_lighting" in followup_metrics.warnings
        )
        checks["no_uneven_lighting_warning"] = not uneven_detected
        if uneven_detected:
            blocking_reasons.append("uneven_lighting_warning")

        shadow_detected = (
            "moderate_shadow_detected" in baseline_metrics.warnings
            or "moderate_shadow_detected" in followup_metrics.warnings
            or (
                baseline_metrics.shadow_ratio_in_mask is not None
                and baseline_metrics.shadow_ratio_in_mask > cfg.warn_shadow_ratio
            )
            or (
                followup_metrics.shadow_ratio_in_mask is not None
                and followup_metrics.shadow_ratio_in_mask > cfg.warn_shadow_ratio
            )
        )
        checks["no_shadow_warning"] = not shadow_detected
        if shadow_detected:
            blocking_reasons.append("shadow_warning")

    # 6. Return inconclusive whenever any comparability/eligibility gate blocks trend claims.
    if blocking_reasons or deltas is None:
        warnings.extend(blocking_reasons)
        warnings.extend(quality_warnings)
        return ComparisonResult(
            status="inconclusive",
            baseline_metrics=b_dict,
            followup_metrics=f_dict,
            deltas=deltas,
            comparability=_build_comparability(
                comparable=False,
                blocking_reasons=blocking_reasons,
                quality_warnings=quality_warnings,
                checks=checks,
                cfg=cfg,
            ),
            warnings=_dedupe(warnings),
            continuity=continuity_summary,
        )

    # 7. Dual-metric progression evaluation (both discolored% and green ratio must agree).
    d_disc = float(deltas["discolored_area_pct"])  # type: ignore[arg-type]
    d_green = float(deltas["green_tissue_ratio"])  # type: ignore[arg-type]
    d_lesions = int(deltas["lesion_region_count"])  # type: ignore[arg-type]

    disc_improved = d_disc <= -cfg.discolored_deadband_pp
    disc_worsened = d_disc >= cfg.discolored_deadband_pp
    green_improved = d_green >= cfg.green_ratio_deadband
    green_worsened = d_green <= -cfg.green_ratio_deadband

    if disc_improved and green_improved:
        status = "visual_improvement_observed"
    elif disc_worsened and green_worsened:
        status = "visual_deterioration_observed"
        if d_lesions < 0:
            quality_warnings.append("lesion_count_decreased_while_discoloration_increased")
    elif (disc_improved and d_green < 0.0) or (disc_worsened and d_green > 0.0) or (
        green_improved and d_disc > 0.0
    ) or (green_worsened and d_disc < 0.0):
        status = "inconclusive"
        quality_warnings.append("contradictory_visual_metrics")
    elif disc_improved or disc_worsened or green_improved or green_worsened:
        status = "inconclusive"
        quality_warnings.append("insufficient_dual_metric_agreement")
    else:
        status = "inconclusive"
        quality_warnings.append("change_within_provisional_deadband")

    warnings.extend(quality_warnings)
    return ComparisonResult(
        status=status,
        baseline_metrics=b_dict,
        followup_metrics=f_dict,
        deltas=deltas,
        comparability=_build_comparability(
            comparable=True,
            blocking_reasons=[],
            quality_warnings=quality_warnings,
            checks=checks,
            cfg=cfg,
        ),
        warnings=_dedupe(warnings),
        continuity=continuity_summary,
    )
