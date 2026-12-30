"""FastAPI endpoints for VERDANT AI Phase 3B plants and recovery journeys.

All endpoints are additive and leave ``/api/scan/*``, ``/api/knowledge/*``, and
existing ``/health`` fields unchanged. Internal filesystem paths are never
exposed in API responses.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from pydantic import BaseModel

from app.services.auth_service import AuthenticatedUser, require_authenticated_user
from app.services.care_knowledge_service import CareKnowledgeService
from app.services.gemini_vision_service import (
    GeminiMalformedResponseError,
    GeminiNotConfiguredError,
    GeminiProviderError,
    GeminiRateLimitError,
    GeminiTimeoutError,
    GeminiVisionService,
)
from app.services.image_storage_service import (
    ImageMimeMismatchError,
    ImageStorageError,
    ImageValidationError,
)
from app.services.recovery_repository import (
    ConflictError,
    ConsistencyError,
    NotFoundError,
)
from app.services.recovery_service import (
    RecoveryEligibilityError,
    RecoveryService,
    RecoveryValidationError,
    ServiceUnavailableError,
)

router = APIRouter(tags=["Recovery Journeys"])

SUPPORTED_CONTENT_TYPES = ("image/jpeg", "image/png", "image/webp")


class PlantCreateBody(BaseModel):
    name: str
    species: str | None = None
    location: str | None = None
    notes: str = ""


class PlantUpdateBody(BaseModel):
    name: str | None = None
    species: str | None = None
    location: str | None = None
    notes: str | None = None


class CareNoteCreateBody(BaseModel):
    note: str


class JourneyStatusBody(BaseModel):
    status: str


def _get_recovery_service(request: Request) -> RecoveryService:
    svc: RecoveryService | None = getattr(request.app.state, "recovery_service", None)
    if svc is None or not svc.repository.is_initialized:
        err = getattr(request.app.state, "recovery_error", None)
        detail = f"Recovery database is unavailable: {err}" if err else "Recovery database is unavailable"
        raise HTTPException(status_code=503, detail=detail)
    return svc


# --- Plants CRUD ---


@router.post("/api/plants", status_code=201)
def create_plant(
    request: Request,
    body: PlantCreateBody,
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    svc = _get_recovery_service(request)
    try:
        return svc.repository.create_plant(
            name=body.name,
            species=body.species,
            location=body.location,
            notes=body.notes,
            owner_id=user.id,
        )
    except ConsistencyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/plants")
def list_plants(
    request: Request,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    svc = _get_recovery_service(request)
    plants = svc.repository.list_plants(owner_id=user.id, limit=limit, offset=offset)
    return {"count": len(plants), "plants": plants}


@router.get("/api/plants/{plant_id}")
def get_plant_detail(
    request: Request,
    plant_id: str,
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    svc = _get_recovery_service(request)
    try:
        return svc.repository.get_plant_detail(plant_id, owner_id=user.id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/api/plants/{plant_id}")
def update_plant(
    request: Request,
    plant_id: str,
    body: PlantUpdateBody,
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    svc = _get_recovery_service(request)
    updates = body.model_dump(exclude_unset=True)
    try:
        return svc.repository.update_plant(plant_id, updates=updates, owner_id=user.id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConsistencyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/plants/{plant_id}")
def delete_plant(
    request: Request,
    plant_id: str,
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    svc = _get_recovery_service(request)
    try:
        return svc.repository.delete_plant(plant_id, owner_id=user.id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# --- Recovery Journeys & Observations ---


@router.post("/api/journeys", status_code=201)
async def start_recovery_journey(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    plant_id: str = Form(...),
    note: str = Form(""),
    captured_at: str | None = Form(None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    if file.content_type not in SUPPORTED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="Only JPEG, PNG and WEBP images are supported")

    svc = _get_recovery_service(request)
    gemini_service: GeminiVisionService | None = getattr(
        request.app.state, "gemini_service", None
    )
    kb_service: CareKnowledgeService | None = getattr(
        request.app.state, "care_knowledge_service", None
    )
    image_bytes = await file.read()

    try:
        payload, replayed = svc.start_journey(
            plant_id=plant_id,
            image_bytes=image_bytes,
            declared_content_type=file.content_type,
            gemini_service=gemini_service,
            kb_service=kb_service,
            note=note,
            captured_at=captured_at,
            idempotency_key=idempotency_key,
            owner_id=user.id,
        )
    except GeminiNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GeminiRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except GeminiTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except (GeminiMalformedResponseError, GeminiProviderError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ImageMimeMismatchError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (RecoveryValidationError, ImageValidationError, ConsistencyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RecoveryEligibilityError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ServiceUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ImageStorageError as exc:
        raise HTTPException(status_code=500, detail="Failed to store uploaded image.") from exc

    if replayed:
        response.headers["X-Idempotency-Replayed"] = "true"
    return payload


@router.get("/api/journeys")
def list_journeys(
    request: Request,
    plant_id: str | None = Query(None),
    status: str | None = Query(None),
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    svc = _get_recovery_service(request)
    try:
        journeys = svc.repository.list_journeys(
            owner_id=user.id, plant_id=plant_id, status=status
        )
        return {"count": len(journeys), "journeys": journeys}
    except ConsistencyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/journeys/{journey_id}")
def get_journey_detail(
    request: Request,
    journey_id: str,
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    svc = _get_recovery_service(request)
    try:
        return svc.repository.get_journey_detail(journey_id, owner_id=user.id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/journeys/{journey_id}/follow-ups", status_code=201)
async def upload_followup_observation(
    request: Request,
    response: Response,
    journey_id: str,
    file: UploadFile = File(...),
    note: str = Form(""),
    captured_at: str | None = Form(None),
    same_leaf_confirmed: bool | None = Form(None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    if file.content_type not in SUPPORTED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="Only JPEG, PNG and WEBP images are supported")

    svc = _get_recovery_service(request)
    gemini_service: GeminiVisionService | None = getattr(
        request.app.state, "gemini_service", None
    )
    kb_service: CareKnowledgeService | None = getattr(
        request.app.state, "care_knowledge_service", None
    )
    image_bytes = await file.read()

    try:
        payload, replayed = svc.add_followup(
            journey_id=journey_id,
            image_bytes=image_bytes,
            declared_content_type=file.content_type,
            gemini_service=gemini_service,
            kb_service=kb_service,
            note=note,
            captured_at=captured_at,
            same_leaf_confirmed=same_leaf_confirmed,
            idempotency_key=idempotency_key,
            owner_id=user.id,
        )
    except GeminiNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GeminiRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except GeminiTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except (GeminiMalformedResponseError, GeminiProviderError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ImageMimeMismatchError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (RecoveryValidationError, ImageValidationError, ConsistencyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RecoveryEligibilityError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ServiceUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ImageStorageError as exc:
        raise HTTPException(status_code=500, detail="Failed to store uploaded image.") from exc

    if replayed:
        response.headers["X-Idempotency-Replayed"] = "true"
    return payload


@router.post("/api/journeys/{journey_id}/notes", status_code=201)
def add_care_note(
    request: Request,
    journey_id: str,
    body: CareNoteCreateBody,
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    svc = _get_recovery_service(request)
    try:
        return svc.repository.add_care_note(
            journey_id, note=body.note, owner_id=user.id
        )
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConsistencyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/journeys/{journey_id}/notes/{note_id}")
def delete_care_note(
    request: Request,
    journey_id: str,
    note_id: str,
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    svc = _get_recovery_service(request)
    try:
        return svc.repository.delete_care_note(
            journey_id, note_id, owner_id=user.id
        )
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/api/journeys/{journey_id}/status")
def update_journey_status(
    request: Request,
    journey_id: str,
    body: JourneyStatusBody,
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    svc = _get_recovery_service(request)
    try:
        return svc.repository.update_journey_status(
            journey_id, status=body.status, owner_id=user.id
        )
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConsistencyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- Safe Stored Image Streaming ---


@router.get("/api/scans")
def list_scans(
    request: Request,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    """Return paginated persisted scans owned strictly by the signed-in user."""
    svc = _get_recovery_service(request)
    scans, total = svc.repository.list_scans(
        owner_id=user.id, limit=limit, offset=offset
    )
    return {
        "count": len(scans),
        "total": total,
        "limit": limit,
        "offset": offset,
        "scans": scans,
    }


@router.get("/api/recovery/images/{scan_id}")
def get_scan_image(
    request: Request,
    scan_id: str,
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    svc = _get_recovery_service(request)
    try:
        rel_path, mime_type = svc.repository.get_scan_image_record(
            scan_id, owner_id=user.id
        )
        image_bytes = svc.storage.read_image(rel_path)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (FileNotFoundError, ImageStorageError) as exc:
        raise HTTPException(status_code=404, detail="Stored image not found.") from exc

    return Response(
        content=image_bytes,
        media_type=mime_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, max-age=3600",
        },
    )
