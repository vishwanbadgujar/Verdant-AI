from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, Request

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
from app.services.image_service import validate_image

router = APIRouter(prefix="/api/scan", tags=["Plant Scanner"])

SUPPORTED_CONTENT_TYPES = ("image/jpeg", "image/png", "image/webp")


@router.post("/validate")
async def validate_plant_image(
    file: UploadFile = File(...),
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    if file.content_type not in SUPPORTED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WEBP images are supported",
        )

    image_bytes = await file.read()
    result = validate_image(image_bytes)

    if not result["valid"]:
        raise HTTPException(status_code=400, detail=result["reason"])

    return {
        "message": "Image uploaded and validated successfully",
        "filename": file.filename,
        "image_quality": result,
    }


@router.post("/predict")
async def predict_plant_disease(
    request: Request,
    file: UploadFile = File(...),
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    if file.content_type not in SUPPORTED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WEBP images are supported",
        )

    image_bytes = await file.read()

    quality = validate_image(image_bytes)
    if not quality["valid"]:
        raise HTTPException(status_code=400, detail=quality["reason"])

    gemini_service: GeminiVisionService | None = getattr(
        request.app.state, "gemini_service", None
    )
    if gemini_service is None or not gemini_service.is_configured:
        config_error = getattr(request.app.state, "gemini_error", None)
        detail = (
            f"Gemini Vision scanner is unavailable: {config_error}"
            if config_error
            else "Gemini Vision scanner is unavailable: set GEMINI_API_KEY in the backend environment."
        )
        raise HTTPException(status_code=503, detail=detail)

    try:
        assessment = gemini_service.analyze_image(image_bytes)
    except GeminiNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GeminiRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except GeminiTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except GeminiMalformedResponseError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except GeminiProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    kb_service: CareKnowledgeService | None = getattr(
        request.app.state, "care_knowledge_service", None
    )
    care_guidance = (
        kb_service.resolve_care_guidance(assessment)
        if kb_service is not None
        else CareKnowledgeService().resolve_care_guidance(assessment)
    )

    if assessment.get("assessment_status") == "non_plant":
        message = "Image does not appear to show a plant leaf. No diagnosis returned."
    elif assessment.get("assessment_status") == "poor_quality":
        message = "Image quality is insufficient for reliable visual inspection. Please upload a clearer photo."
    elif assessment.get("assessment_status") == "inconclusive":
        message = "Assessment is inconclusive due to ambiguous or low-certainty visible symptoms."
    else:
        message = "Assessment completed successfully"

    return {
        "message": message,
        "filename": file.filename,
        **assessment,
        "care_guidance": care_guidance,
        "image_quality": quality,
    }
