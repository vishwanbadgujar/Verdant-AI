"""Orchestration service for VERDANT AI recovery journeys.

Coordinates existing image validation, Gemini Vision plant analysis (no local
EfficientNet fallback), strict care-KB gating, Phase 1 OpenCV visual metrics,
Phase 3A visual progression comparison, atomic local-disk image storage, and
SQLite persistence.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from typing import Any
import uuid

from app.services.care_knowledge_service import (
    DEFAULT_SAFE_DISCLAIMER,
    CareKnowledgeService,
)
from app.services.gemini_vision_service import (
    PROVIDER_NAME as GEMINI_PROVIDER_NAME,
    GeminiMalformedResponseError,
    GeminiNotConfiguredError,
    GeminiProviderError,
    GeminiRateLimitError,
    GeminiTimeoutError,
    GeminiVisionService,
)
from app.services.image_service import validate_image
from app.services.image_storage_service import (
    LocalImageStorageService,
    compute_sha256,
)
from app.services.recovery_comparison_service import (
    CONTINUITY_METHOD_VERSION,
    CONTINUITY_NOTE,
    SUPPORTED_CROPS,
    ObservationMetadata,
    assess_leaf_view_continuity,
    compare_visual_observations,
)
from app.services.recovery_repository import (
    DEFAULT_OWNER_ID,
    ConflictError,
    RecoveryRepository,
    utc_now_iso,
)
from app.services.visual_metrics_service import (
    VisualMetricsResult,
    analyze_leaf_image_bytes,
)


class RecoveryValidationError(ValueError):
    """Raised for HTTP 400 invalid uploads or input parameters."""


class RecoveryEligibilityError(ValueError):
    """Raised for HTTP 422 OOD, healthy-baseline, or ineligible-baseline rejections."""


class ServiceUnavailableError(RuntimeError):
    """Raised for HTTP 503 when inference model or persistence is unavailable."""


def _normalize_captured_at(captured_at: str | None) -> str:
    """Validate optional ISO-8601 ``captured_at`` and normalize to UTC ISO-8601."""
    if captured_at is None:
        return utc_now_iso()
    if not isinstance(captured_at, str):
        raise RecoveryValidationError("Invalid captured_at timestamp. Expected ISO-8601 string.")
    raw = captured_at.strip()
    if not raw:
        return utc_now_iso()
    normalized_input = f"{raw[:-1]}+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        dt = datetime.fromisoformat(normalized_input)
    except ValueError as exc:
        raise RecoveryValidationError(
            "Invalid captured_at timestamp. Expected ISO-8601 format."
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_request_sha256(
    *,
    scope: str,
    target_id: str,
    image_sha256: str,
    note: str,
    captured_at: str | None,
    same_leaf_confirmed: bool | None = None,
) -> str:
    payload = json.dumps(
        {
            "scope": scope,
            "target_id": target_id,
            "image_sha256": image_sha256,
            "note": note.strip(),
            "captured_at": captured_at or "",
            "same_leaf_confirmed": same_leaf_confirmed,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _metrics_from_dict(data: dict[str, Any] | None) -> VisualMetricsResult:
    """Rehydrate a ``VisualMetricsResult`` from stored JSON without altering values."""
    if not isinstance(data, dict):
        return VisualMetricsResult(available=False, status="unavailable", reason="missing_stored_metrics")
    raw_warnings = data.get("warnings")
    warnings = tuple(str(w) for w in raw_warnings) if isinstance(raw_warnings, list) else ()
    return VisualMetricsResult(
        available=bool(data.get("available", False)),
        status=str(data.get("status", "unavailable")),
        reason=data.get("reason"),
        warnings=warnings,
        leaf_mask_coverage=data.get("leaf_mask_coverage"),
        green_tissue_ratio=data.get("green_tissue_ratio"),
        discolored_area_pct=data.get("discolored_area_pct"),
        lesion_region_count=data.get("lesion_region_count"),
        mean_brightness=data.get("mean_brightness"),
        blur_score=data.get("blur_score"),
        shadow_ratio_in_mask=data.get("shadow_ratio_in_mask"),
        unclassified_ratio_in_mask=data.get("unclassified_ratio_in_mask"),
        method_version=str(data.get("method_version", "")),
    )


def _meta_from_prediction(prediction: dict[str, Any]) -> ObservationMetadata:
    """Build Phase 3A metadata strictly from server analysis output (no confidence)."""
    ood = prediction.get("ood") if isinstance(prediction.get("ood"), dict) else {}
    unc = prediction.get("uncertainty") if isinstance(prediction.get("uncertainty"), dict) else {}
    provider = prediction.get("provider")
    return ObservationMetadata(
        prediction_status=prediction.get("prediction_status"),
        diagnosis_available=prediction.get("diagnosis_available"),
        predicted_class=prediction.get("predicted_class"),
        crop=prediction.get("plant_name"),
        ood_available=ood.get("available"),
        ood_status=ood.get("status"),
        is_ood=ood.get("is_ood"),
        is_uncertain=unc.get("is_uncertain"),
        provider=str(provider) if provider else None,
    )


def _meta_from_stored_scan(scan: dict[str, Any]) -> ObservationMetadata:
    ood = scan.get("ood") if isinstance(scan.get("ood"), dict) else {}
    unc = scan.get("uncertainty") if isinstance(scan.get("uncertainty"), dict) else {}
    analysis = scan.get("analysis") if isinstance(scan.get("analysis"), dict) else {}
    provider = analysis.get("provider") if analysis else None
    return ObservationMetadata(
        prediction_status=scan.get("prediction_status"),
        diagnosis_available=scan.get("diagnosis_available"),
        predicted_class=scan.get("predicted_class"),
        crop=scan.get("plant_name"),
        ood_available=ood.get("available"),
        ood_status=ood.get("status"),
        is_ood=ood.get("is_ood"),
        is_uncertain=unc.get("is_uncertain"),
        provider=str(provider) if provider else None,
    )


def _is_non_plant_or_ood_prediction(prediction: dict[str, Any]) -> bool:
    if prediction.get("is_plant_leaf") is False or prediction.get("assessment_status") == "non_plant":
        return True
    ood = prediction.get("ood") if isinstance(prediction.get("ood"), dict) else {}
    return (
        prediction.get("prediction_status") == "out_of_distribution"
        or ood.get("status") == "out_of_distribution"
        or ood.get("is_ood") is True
    )


def _extract_gemini_analysis_payload(prediction: dict[str, Any]) -> dict[str, Any] | None:
    if prediction.get("provider") != GEMINI_PROVIDER_NAME:
        return None
    return {
        "provider": GEMINI_PROVIDER_NAME,
        "assessment_status": prediction.get("assessment_status"),
        "is_plant_leaf": prediction.get("is_plant_leaf"),
        "possible_species": prediction.get("possible_species"),
        "crop_type": prediction.get("crop_type"),
        "visible_symptoms": prediction.get("visible_symptoms") or [],
        "possible_condition": prediction.get("possible_condition"),
        "matched_kb_class": prediction.get("matched_kb_class"),
        "certainty": prediction.get("certainty"),
        "explanation": prediction.get("explanation"),
        "image_quality_sufficient": prediction.get("image_quality_sufficient"),
        "quality_issues": prediction.get("quality_issues") or [],
        "inconclusive": prediction.get("inconclusive"),
        "retake_guidance": prediction.get("retake_guidance"),
        "treatment_text_blocked": bool(prediction.get("treatment_text_blocked", False)),
    }


def _mark_diagnosis_changed(
    comparison: dict[str, Any],
    *,
    baseline_class: str,
    followup_class: str,
) -> dict[str, Any]:
    """Force inconclusive status when an eligible follow-up reports a different class."""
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
    return updated


def _build_scan_record(
    *,
    scan_id: str,
    owner_id: str,
    plant_id: str,
    stored_rel_path: str,
    stored_sha256: str,
    stored_mime: str,
    stored_size: int,
    stored_width: int,
    stored_height: int,
    prediction: dict[str, Any],
    care_guidance: dict[str, Any],
    visual_metrics: VisualMetricsResult,
    image_quality: dict[str, Any],
    captured_at: str,
    created_at: str,
) -> dict[str, Any]:
    ood = prediction.get("ood") if isinstance(prediction.get("ood"), dict) else {}
    ood_available = ood.get("available") is True and ood.get("status") == "in_distribution"
    model = prediction.get("model") if isinstance(prediction.get("model"), dict) else {}
    return {
        "id": scan_id,
        "owner_id": owner_id,
        "plant_id": plant_id,
        "image_rel_path": stored_rel_path,
        "image_sha256": stored_sha256,
        "image_mime_type": stored_mime,
        "image_size_bytes": stored_size,
        "image_width": stored_width,
        "image_height": stored_height,
        "prediction_status": prediction["prediction_status"],
        "diagnosis_available": bool(prediction.get("diagnosis_available", False)),
        "predicted_class": prediction.get("predicted_class"),
        "plant_name": prediction.get("plant_name"),
        "disease_name": prediction.get("disease_name"),
        "is_healthy": prediction.get("is_healthy"),
        "confidence_percent": prediction.get("confidence_percent"),
        "top_k": prediction.get("top_k") or [],
        "uncertainty": prediction.get("uncertainty") or {},
        "ood_available": ood_available,
        "ood_status": "in_distribution" if ood_available else "unavailable",
        "ood_is_ood": False if ood_available else None,
        "ood_score": ood.get("score") if ood_available else None,
        "ood_threshold": ood.get("threshold") if ood_available else None,
        "ood_method": ood.get("method") or ("gemini_vision_screening" if prediction.get("provider") == GEMINI_PROVIDER_NAME else None),
        "ood_operating_point": ood.get("calibration_operating_point"),
        "care_guidance_available": bool(care_guidance.get("available", False)),
        "care_guidance_status": str(care_guidance.get("status", "unavailable")),
        "care_guidance_reason": care_guidance.get("reason"),
        "care_guidance_kb_version": care_guidance.get("kb_version"),
        "visual_metrics": visual_metrics.to_dict(),
        "visual_metrics_version": visual_metrics.method_version,
        "image_quality": image_quality,
        "model_arch": str(model.get("arch", "")),
        "model_num_classes": int(model.get("num_classes", 0)),
        "model_device": str(model.get("device", "")),
        "inference_time_ms": float(prediction.get("inference_time_ms", 0.0)),
        "analysis": _extract_gemini_analysis_payload(prediction),
        "captured_at": captured_at,
        "created_at": created_at,
    }


class RecoveryService:
    """Coordinates recovery journey operations across ML, CV, storage, and SQLite."""

    def __init__(
        self,
        repository: RecoveryRepository,
        storage: LocalImageStorageService,
    ) -> None:
        self.repository = repository
        self.storage = storage

    def start_journey(
        self,
        *,
        plant_id: str,
        image_bytes: bytes,
        declared_content_type: str | None,
        gemini_service: GeminiVisionService | None,
        kb_service: CareKnowledgeService | None,
        note: str = "",
        captured_at: str | None = None,
        idempotency_key: str | None = None,
        owner_id: str = DEFAULT_OWNER_ID,
    ) -> tuple[dict[str, Any], bool]:
        """Start a disease-specific recovery journey from a strictly eligible baseline."""
        if gemini_service is None or not gemini_service.is_configured:
            raise ServiceUnavailableError(
                "Gemini Vision scanner is not configured: set GEMINI_API_KEY in the backend environment."
            )

        # Ensure plant exists and belongs to owner before calling Gemini API.
        self.repository.get_plant_detail(plant_id, owner_id=owner_id)

        image_quality = validate_image(image_bytes)
        if not image_quality["valid"]:
            raise RecoveryValidationError(image_quality["reason"])

        # Validate MIME/format parity and pixel limits before calling Gemini API.
        self.storage.validate_and_inspect(
            image_bytes, declared_content_type=declared_content_type
        )
        normalized_captured_at = _normalize_captured_at(captured_at)

        img_sha = compute_sha256(image_bytes)
        clean_key = idempotency_key.strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else None
        scope = f"start_journey:{plant_id}"
        req_sha = (
            _canonical_request_sha256(
                scope=scope,
                target_id=plant_id,
                image_sha256=img_sha,
                note=note,
                captured_at=normalized_captured_at if captured_at is not None and captured_at.strip() else None,
            )
            if clean_key
            else None
        )

        # Fast-path idempotency replay before API call or disk write.
        if clean_key and req_sha:
            replay = self.repository.lookup_idempotency(owner_id, scope, clean_key, req_sha)
            if replay is not None:
                return replay[1], True

        prediction = gemini_service.analyze_image(image_bytes)

        # Strict baseline gates: reject non-plant, poor-quality, inconclusive, low-certainty, and healthy scans.
        if _is_non_plant_or_ood_prediction(prediction):
            raise RecoveryEligibilityError(
                "Non-plant or unrecognized image cannot start a recovery journey."
            )
        if (
            prediction.get("image_quality_sufficient") is False
            or prediction.get("assessment_status") == "poor_quality"
        ):
            raise RecoveryEligibilityError(
                "Image quality is insufficient to start a recovery journey. Upload a clearer leaf photo."
            )
        if (
            prediction.get("inconclusive") is True
            or prediction.get("assessment_status") != "assessed"
            or prediction.get("prediction_status") != "above_threshold"
            or prediction.get("diagnosis_available") is not True
            or prediction.get("certainty") not in ("high", "medium")
        ):
            raise RecoveryEligibilityError(
                "Inconclusive or low-certainty assessments cannot start a disease-specific recovery journey."
            )
        if prediction.get("is_healthy") is True:
            raise RecoveryEligibilityError(
                "Healthy predictions cannot start a disease-specific recovery journey."
            )
        if prediction.get("is_healthy") is not False:
            raise RecoveryEligibilityError(
                "Recovery baseline requires a clearly identified affected condition."
            )

        care_guidance = (
            kb_service.resolve_care_guidance(prediction)
            if kb_service is not None
            else CareKnowledgeService().resolve_care_guidance(prediction)
        )

        # Align canonical MVP class/crop when verified by the care KB so SQLite constraints
        # and downstream diagnosis-change comparisons stay exact and deterministic.
        if care_guidance.get("available") is True:
            prediction = {
                **prediction,
                "predicted_class": care_guidance["class_name"],
                "plant_name": care_guidance["plant_name"],
                "disease_name": care_guidance["disease_name"],
                "matched_kb_class": care_guidance["class_name"],
            }

        predicted_class = prediction.get("predicted_class")
        plant_name = prediction.get("plant_name")
        if (
            not isinstance(predicted_class, str)
            or not predicted_class.strip()
            or predicted_class.lower().endswith("___healthy")
            or not isinstance(plant_name, str)
            or plant_name not in SUPPORTED_CROPS
        ):
            raise RecoveryEligibilityError(
                "Persistent disease-specific recovery journeys currently require a verified "
                "Tomato, Potato, or Bell Pepper disease class."
            )

        visual_metrics = analyze_leaf_image_bytes(image_bytes)
        comparison = compare_visual_observations(
            visual_metrics,
            None,
            baseline_meta=_meta_from_prediction(prediction),
        ).to_dict()

        # Persist image atomically first, then commit DB transaction with rollback cleanup.
        stored = self.storage.save_image(image_bytes, declared_content_type=declared_content_type)
        now = utc_now_iso()
        scan_record = _build_scan_record(
            scan_id=uuid.uuid4().hex,
            owner_id=owner_id,
            plant_id=plant_id,
            stored_rel_path=stored.rel_path,
            stored_sha256=stored.sha256,
            stored_mime=stored.mime_type,
            stored_size=stored.size_bytes,
            stored_width=stored.width,
            stored_height=stored.height,
            prediction=prediction,
            care_guidance=care_guidance,
            visual_metrics=visual_metrics,
            image_quality=image_quality,
            captured_at=normalized_captured_at,
            created_at=now,
        )

        try:
            payload, replayed = self.repository.create_journey_with_baseline(
                owner_id=owner_id,
                plant_id=plant_id,
                scan_data=scan_record,
                comparison_dict=comparison,
                note=note,
                idempotency_scope=scope if clean_key else None,
                idempotency_key=clean_key,
                request_sha256=req_sha,
                response_extra={"care_guidance": care_guidance},
            )
        except Exception:
            self.storage.delete_image(stored.rel_path)
            raise

        # If a concurrent identical request won the race, clean up the extra written file.
        if replayed:
            self.storage.delete_image(stored.rel_path)
        return payload, replayed

    def _read_scan_bytes_safe(self, scan_id: str, *, owner_id: str) -> bytes | None:
        try:
            rel_path, _ = self.repository.get_scan_image_record(scan_id, owner_id=owner_id)
            return self.storage.read_image(rel_path)
        except Exception:
            return None

    def _run_continuity_check(
        self,
        reference_scan_id: str,
        followup_bytes: bytes,
        *,
        owner_id: str,
    ) -> dict[str, Any]:
        ref_bytes = self._read_scan_bytes_safe(reference_scan_id, owner_id=owner_id)
        if ref_bytes is None:
            return {
                "available": False,
                "status": "unavailable",
                "identity_proven": False,
                "reason": "reference_image_unreadable",
                "metrics": None,
                "method_version": CONTINUITY_METHOD_VERSION,
                "note": CONTINUITY_NOTE,
            }
        return assess_leaf_view_continuity(ref_bytes, followup_bytes)

    def add_followup(
        self,
        *,
        journey_id: str,
        image_bytes: bytes,
        declared_content_type: str | None,
        gemini_service: GeminiVisionService | None,
        kb_service: CareKnowledgeService | None,
        note: str = "",
        captured_at: str | None = None,
        same_leaf_confirmed: bool | None = None,
        idempotency_key: str | None = None,
        owner_id: str = DEFAULT_OWNER_ID,
    ) -> tuple[dict[str, Any], bool]:
        """Run the strict follow-up pipeline using Gemini Vision and persist safely."""
        if gemini_service is None or not gemini_service.is_configured:
            raise ServiceUnavailableError(
                "Gemini Vision scanner is not configured: set GEMINI_API_KEY in the backend environment."
            )

        # Step 1: Verify journey context + validate upload + idempotency fast-path.
        ctx = self.repository.get_journey_context_for_followup(journey_id, owner_id=owner_id)
        journey = ctx["journey"]
        if journey["status"] != "active":
            raise ConflictError("Cannot add follow-up observations to a completed journey.")

        image_quality = validate_image(image_bytes)
        if not image_quality["valid"]:
            raise RecoveryValidationError(image_quality["reason"])

        # Validate MIME/format parity and pixel limits before calling Gemini API.
        self.storage.validate_and_inspect(
            image_bytes, declared_content_type=declared_content_type
        )
        normalized_captured_at = _normalize_captured_at(captured_at)

        img_sha = compute_sha256(image_bytes)
        clean_key = idempotency_key.strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else None
        scope = f"followup:{journey_id}"
        req_sha = (
            _canonical_request_sha256(
                scope=scope,
                target_id=journey_id,
                image_sha256=img_sha,
                note=note,
                captured_at=normalized_captured_at if captured_at is not None and captured_at.strip() else None,
                same_leaf_confirmed=same_leaf_confirmed,
            )
            if clean_key
            else None
        )
        if clean_key and req_sha:
            replay = self.repository.lookup_idempotency(owner_id, scope, clean_key, req_sha)
            if replay is not None:
                return replay[1], True

        # Step 2: Run Gemini Vision analysis (NO EfficientNet fallback).
        prediction = gemini_service.analyze_image(image_bytes)

        # Step 3: Strict non-plant rejection (never stored, never enters journey).
        if _is_non_plant_or_ood_prediction(prediction):
            raise RecoveryEligibilityError(
                "Non-plant or unrecognized image rejected and was not saved to this recovery journey."
            )

        is_eligible_gemini = (
            prediction.get("assessment_status") == "assessed"
            and prediction.get("prediction_status") == "above_threshold"
            and prediction.get("diagnosis_available") is True
            and prediction.get("image_quality_sufficient") is True
            and prediction.get("inconclusive") is not True
            and prediction.get("certainty") in ("high", "medium")
        )
        eligibility_status = "eligible" if is_eligible_gemini else "unverified_uncertain"

        resolved_guidance = (
            kb_service.resolve_care_guidance(prediction)
            if kb_service is not None
            else CareKnowledgeService().resolve_care_guidance(prediction)
        )
        if is_eligible_gemini and resolved_guidance.get("available") is True:
            prediction = {
                **prediction,
                "predicted_class": resolved_guidance["class_name"],
                "plant_name": resolved_guidance["plant_name"],
                "disease_name": resolved_guidance["disease_name"],
                "matched_kb_class": resolved_guidance["class_name"],
            }

        diagnosis_changed_from_baseline = (
            eligibility_status == "eligible"
            and prediction.get("predicted_class") is not None
            and prediction.get("predicted_class") != journey["baseline_class"]
        )

        if diagnosis_changed_from_baseline:
            # Never silently switch care guidance/treatment context when a follow-up
            # diagnosis differs from the journey's immutable baseline class.
            care_guidance = {
                "available": False,
                "status": "not_eligible",
                "reason": "diagnosis_changed",
                "kb_version": (
                    kb_service.kb_version
                    if (kb_service is not None and kb_service.is_loaded)
                    else None
                ),
                "message": (
                    "Care guidance is withheld because this follow-up assessment differs "
                    "from the journey's baseline diagnosis. Review the new assessment "
                    "separately before changing care plans or starting a new journey."
                ),
                "disclaimer": (
                    kb_service.disclaimer
                    if (kb_service is not None and kb_service.is_loaded)
                    else DEFAULT_SAFE_DISCLAIMER
                ),
            }
        else:
            care_guidance = resolved_guidance

        # Step 4: Run Phase 1 visual metrics.
        visual_metrics = analyze_leaf_image_bytes(image_bytes)

        # Step 5 & 6: Metadata + continuity check + Phase 3A comparison (+ diagnosis_changed guard).
        baseline_scan = ctx["baseline_scan"]
        prev_scan = ctx["previous_eligible_scan"]
        leaf_continuity = (
            "user_confirmed_same_leaf"
            if same_leaf_confirmed is True
            else ("different_leaf_or_view" if same_leaf_confirmed is False else "unverified")
        )
        followup_meta = replace(_meta_from_prediction(prediction), leaf_continuity=leaf_continuity)
        continuity_vs_base = self._run_continuity_check(
            baseline_scan["id"], image_bytes, owner_id=owner_id
        )

        comp_vs_base = compare_visual_observations(
            _metrics_from_dict(baseline_scan["visual_metrics"]),
            visual_metrics,
            baseline_meta=_meta_from_stored_scan(baseline_scan),
            followup_meta=followup_meta,
            continuity_check=continuity_vs_base,
        ).to_dict()

        if diagnosis_changed_from_baseline:
            comp_vs_base = _mark_diagnosis_changed(
                comp_vs_base,
                baseline_class=str(journey["baseline_class"]),
                followup_class=str(prediction.get("predicted_class")),
            )

        comp_vs_prev: dict[str, Any] | None = None
        if prev_scan is not None and prev_scan["id"] != baseline_scan["id"]:
            continuity_vs_prev = self._run_continuity_check(
                prev_scan["id"], image_bytes, owner_id=owner_id
            )
            comp_vs_prev = compare_visual_observations(
                _metrics_from_dict(prev_scan["visual_metrics"]),
                visual_metrics,
                baseline_meta=_meta_from_stored_scan(prev_scan),
                followup_meta=followup_meta,
                continuity_check=continuity_vs_prev,
            ).to_dict()
            if (
                eligibility_status == "eligible"
                and prediction.get("predicted_class") != prev_scan.get("predicted_class")
            ):
                comp_vs_prev = _mark_diagnosis_changed(
                    comp_vs_prev,
                    baseline_class=str(prev_scan.get("predicted_class")),
                    followup_class=str(prediction.get("predicted_class")),
                )

        # Step 7: Atomic disk write + SQLite transaction with rollback cleanup.
        stored = self.storage.save_image(image_bytes, declared_content_type=declared_content_type)
        now = utc_now_iso()
        scan_record = _build_scan_record(
            scan_id=uuid.uuid4().hex,
            owner_id=owner_id,
            plant_id=journey["plant_id"],
            stored_rel_path=stored.rel_path,
            stored_sha256=stored.sha256,
            stored_mime=stored.mime_type,
            stored_size=stored.size_bytes,
            stored_width=stored.width,
            stored_height=stored.height,
            prediction=prediction,
            care_guidance=care_guidance,
            visual_metrics=visual_metrics,
            image_quality=image_quality,
            captured_at=normalized_captured_at,
            created_at=now,
        )

        try:
            payload, replayed = self.repository.add_followup_with_observation(
                owner_id=owner_id,
                journey_id=journey_id,
                scan_data=scan_record,
                eligibility_status=eligibility_status,
                comparison_vs_baseline=comp_vs_base,
                comparison_vs_previous=comp_vs_prev,
                note=note,
                idempotency_scope=scope if clean_key else None,
                idempotency_key=clean_key,
                request_sha256=req_sha,
                response_extra={"care_guidance": care_guidance},
            )
        except Exception:
            self.storage.delete_image(stored.rel_path)
            raise

        if replayed:
            self.storage.delete_image(stored.rel_path)
        return payload, replayed
