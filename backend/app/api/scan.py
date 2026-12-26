from fastapi import APIRouter, UploadFile, File, HTTPException, Request
from app.services.care_knowledge_service import CareKnowledgeService
from app.services.image_service import validate_image
from app.services.inference_service import (
    InferenceError,
    ModelLoadError,
    PlantDiseaseInferenceService,
)
from app.services.preprocessing_service import ImagePreprocessingError

router = APIRouter(prefix="/api/scan", tags=["Plant Scanner"])

SUPPORTED_CONTENT_TYPES = ("image/jpeg", "image/png", "image/webp")

@router.post("/validate")
async def validate_plant_image(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WEBP images are supported"
        )

    image_bytes = await file.read()

    result = validate_image(image_bytes)

    if not result["valid"]:
        raise HTTPException(status_code=400, detail=result["reason"])

    return {
        "message": "Image uploaded and validated successfully",
        "filename": file.filename,
        "image_quality": result
    }


@router.post("/predict")
async def predict_plant_disease(request: Request, file: UploadFile = File(...)):
    if file.content_type not in SUPPORTED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WEBP images are supported"
        )

    image_bytes = await file.read()

    quality = validate_image(image_bytes)
    if not quality["valid"]:
        raise HTTPException(status_code=400, detail=quality["reason"])

    service: PlantDiseaseInferenceService | None = getattr(
        request.app.state, "inference_service", None
    )
    if service is None or not service.is_loaded:
        model_error = getattr(request.app.state, "inference_error", None)
        detail = (
            f"Inference model is unavailable: {model_error}"
            if model_error
            else "Inference model is unavailable"
        )
        raise HTTPException(status_code=503, detail=detail)

    try:
        prediction = service.predict(image_bytes, top_k=3)
    except ImagePreprocessingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except InferenceError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    kb_service: CareKnowledgeService | None = getattr(
        request.app.state, "care_knowledge_service", None
    )
    care_guidance = (
        kb_service.resolve_care_guidance(prediction)
        if kb_service is not None
        else CareKnowledgeService().resolve_care_guidance(prediction)
    )

    message = (
        "Image appears outside supported crops (Tomato, Potato, Bell Pepper). No diagnosis returned."
        if prediction.get("prediction_status") == "out_of_distribution"
        else "Prediction completed successfully"
    )
    return {
        "message": message,
        "filename": file.filename,
        **prediction,
        "care_guidance": care_guidance,
        "image_quality": quality,
    }
