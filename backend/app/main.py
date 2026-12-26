from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.knowledge import router as knowledge_router
from app.api.recovery import router as recovery_router
from app.api.scan import router as scan_router
from app.services.care_knowledge_service import (
    CareKnowledgeLoadError,
    CareKnowledgeService,
)
from app.services.image_storage_service import LocalImageStorageService
from app.services.inference_service import ModelLoadError, PlantDiseaseInferenceService
from app.services.recovery_repository import RecoveryRepository
from app.services.recovery_service import RecoveryService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained EfficientNet-B0 model and care KB once at application startup."""
    app.state.inference_service = None
    app.state.inference_error = None
    app.state.care_knowledge_service = None
    app.state.care_knowledge_error = None
    app.state.recovery_service = None
    app.state.recovery_error = None
    try:
        service = PlantDiseaseInferenceService()
        service.load()
        app.state.inference_service = service
        logger.info(
            "Loaded %s (%d classes) on %s | ood_available=%s",
            service.arch,
            service.num_classes,
            service.device,
            service.ood_available,
        )
        if not service.ood_available:
            logger.warning("OOD detector unavailable at startup: %s", service.ood_error)
    except ModelLoadError as exc:
        app.state.inference_error = str(exc)
        logger.error("Model failed to load at startup: %s", exc)
    except Exception as exc:
        app.state.inference_error = f"Unexpected model loading error: {exc}"
        logger.exception("Unexpected error loading inference model at startup")

    try:
        kb_service = CareKnowledgeService()
        kb_service.load()
        app.state.care_knowledge_service = kb_service
        logger.info(
            "Loaded care knowledge base %s (%d classes)",
            kb_service.kb_version,
            len(kb_service.entries),
        )
    except CareKnowledgeLoadError as exc:
        app.state.care_knowledge_error = str(exc)
        logger.error("Care knowledge base failed to load at startup: %s", exc)
    except Exception as exc:
        app.state.care_knowledge_error = f"Unexpected knowledge base loading error: {exc}"
        logger.exception("Unexpected error loading care knowledge base at startup")

    try:
        storage = LocalImageStorageService()
        repo = RecoveryRepository()
        repo.initialize()
        app.state.recovery_service = RecoveryService(repository=repo, storage=storage)
        logger.info("Initialized recovery SQLite repository and local image storage")
    except Exception as exc:
        app.state.recovery_error = f"Failed to initialize recovery persistence: {exc}"
        logger.exception("Failed to initialize recovery persistence at startup")

    yield

    app.state.inference_service = None
    app.state.care_knowledge_service = None
    app.state.recovery_service = None


app = FastAPI(
    title="Verdant AI API",
    description="Plant Intelligence & Recovery Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8443", "http://127.0.0.1:8443"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Idempotency-Replayed"],
)

app.include_router(scan_router)
app.include_router(knowledge_router)
app.include_router(recovery_router)

@app.get("/")
def root():
    return {
        "message": "Welcome to Verdant AI API",
        "status": "running"
    }

@app.get("/health")
def health_check():
    service: PlantDiseaseInferenceService | None = getattr(app.state, "inference_service", None)
    error: str | None = getattr(app.state, "inference_error", None)
    model_loaded = bool(service and service.is_loaded)
    ood_available = bool(service and service.ood_available)
    ood_error = (
        service.ood_error
        if service is not None and not service.ood_available
        else (None if model_loaded else "Inference model is not loaded.")
    )
    kb_service: CareKnowledgeService | None = getattr(app.state, "care_knowledge_service", None)
    kb_error: str | None = getattr(app.state, "care_knowledge_error", None)
    kb_loaded = bool(kb_service and kb_service.is_loaded)
    rec_service: RecoveryService | None = getattr(app.state, "recovery_service", None)
    rec_error: str | None = getattr(app.state, "recovery_error", None)
    db_ready = bool(rec_service and rec_service.repository.is_initialized)
    return {
        "status": "healthy",
        "service": "Verdant AI Backend",
        "model_loaded": model_loaded,
        "model_error": error,
        "model_arch": service.arch if model_loaded else None,
        "model_device": str(service.device) if model_loaded and service.device else None,
        "ood_available": ood_available,
        "ood_error": ood_error,
        "ood_method": "relative_mahalanobis" if model_loaded else None,
        "ood_operating_point": (
            service.ood_state["operating_point"]
            if service is not None and service.ood_state is not None
            else (service.ood_operating_point if service is not None else None)
        ),
        "ood_threshold": round(service.ood_threshold, 6) if service is not None and service.ood_threshold is not None else None,
        "kb_loaded": kb_loaded,
        "kb_version": kb_service.kb_version if kb_loaded and kb_service is not None else None,
        "kb_error": kb_error,
        "db_ready": db_ready,
        "db_error": rec_error,
    }
