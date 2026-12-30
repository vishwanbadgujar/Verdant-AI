from contextlib import asynccontextmanager
import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.auth import router as auth_router
from app.api.knowledge import router as knowledge_router
from app.api.recovery import router as recovery_router
from app.api.scan import router as scan_router
from app.services.auth_service import get_google_client_id
from app.services.care_knowledge_service import (
    CareKnowledgeLoadError,
    CareKnowledgeService,
)
from app.services.gemini_vision_service import GeminiVisionService
from app.services.image_storage_service import LocalImageStorageService
from app.services.recovery_repository import RecoveryRepository
from app.services.recovery_service import RecoveryService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize Gemini Vision config, care knowledge base, and SQLite persistence."""
    app.state.gemini_service = None
    app.state.gemini_error = None
    app.state.care_knowledge_service = None
    app.state.care_knowledge_error = None
    app.state.recovery_service = None
    app.state.recovery_error = None

    try:
        gemini_service = GeminiVisionService()
        app.state.gemini_service = gemini_service
        app.state.gemini_error = gemini_service.config_error
        if gemini_service.is_configured:
            logger.info(
                "Configured Gemini Vision scanner (model=%s)",
                gemini_service.bare_model_id,
            )
        else:
            logger.warning(
                "Gemini Vision scanner is not configured: %s",
                gemini_service.config_error,
            )
    except Exception as exc:
        app.state.gemini_error = f"Failed to initialize Gemini Vision configuration: {exc}"
        logger.exception("Failed to initialize Gemini Vision service at startup")

    try:
        kb_service = CareKnowledgeService()
        kb_service.load()
        app.state.care_knowledge_service = kb_service
        logger.info(
            "Loaded care knowledge base %s (%d verified classes)",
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

    app.state.gemini_service = None
    app.state.care_knowledge_service = None
    app.state.recovery_service = None


app = FastAPI(
    title="Verdant AI API",
    description="Plant Intelligence & Recovery Platform (Gemini Vision)",
    version="2.0.0",
    lifespan=lifespan,
)

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:8443",
    "http://127.0.0.1:8443",
)


def parse_cors_origins(raw: str | None = None) -> list[str]:
    """Return deduplicated explicit CORS origins, always preserving local dev origins.

    Wildcard entries (``*``) are strictly rejected because ``allow_credentials=True``
    is enabled.
    """
    source = raw if raw is not None else os.getenv("CORS_ORIGINS", "")
    origins: list[str] = list(DEFAULT_CORS_ORIGINS)
    for item in source.split(","):
        cleaned = item.strip().rstrip("/")
        if not cleaned:
            continue
        if "*" in cleaned:
            logger.warning(
                "Ignoring wildcard CORS origin %r because allow_credentials=True.",
                cleaned,
            )
            continue
        if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
            logger.warning("Ignoring invalid CORS origin %r (must start with http:// or https://).", cleaned)
            continue
        if cleaned not in origins:
            origins.append(cleaned)
    return origins


allowed_cors_origins = parse_cors_origins()
app.state.allowed_cors_origins = frozenset(allowed_cors_origins)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Idempotency-Replayed"],
)

app.include_router(auth_router)
app.include_router(scan_router)
app.include_router(knowledge_router)
app.include_router(recovery_router)


@app.get("/")
def root():
    return {
        "message": "Welcome to Verdant AI API",
        "status": "running",
        "provider": "gemini_vision",
    }


@app.get("/health")
def health_check():
    gemini_service: GeminiVisionService | None = getattr(app.state, "gemini_service", None)
    gemini_configured = bool(gemini_service and gemini_service.is_configured)
    gemini_model = gemini_service.bare_model_id if gemini_service is not None else None
    gemini_error: str | None = (
        None
        if gemini_configured
        else (
            getattr(app.state, "gemini_error", None)
            or (gemini_service.config_error if gemini_service is not None else None)
            or "GEMINI_API_KEY is not configured in the backend environment."
        )
    )

    kb_service: CareKnowledgeService | None = getattr(app.state, "care_knowledge_service", None)
    kb_error: str | None = getattr(app.state, "care_knowledge_error", None)
    kb_loaded = bool(kb_service and kb_service.is_loaded)

    rec_service: RecoveryService | None = getattr(app.state, "recovery_service", None)
    rec_error: str | None = getattr(app.state, "recovery_error", None)
    db_ready = bool(rec_service and rec_service.repository.is_initialized)

    scanner_ready = bool(gemini_configured and kb_loaded)
    overall_status = "healthy" if (scanner_ready and db_ready) else "degraded"

    return {
        "status": overall_status,
        "service": "Verdant AI Backend",
        "provider": "gemini_vision",
        "gemini_configured": gemini_configured,
        "gemini_model": gemini_model,
        "gemini_error": gemini_error,
        "scanner_ready": scanner_ready,
        "kb_loaded": kb_loaded,
        "kb_version": kb_service.kb_version if kb_loaded and kb_service is not None else None,
        "kb_error": kb_error,
        "db_ready": db_ready,
        "db_error": rec_error,
        "google_auth_configured": bool(get_google_client_id()),
    }
