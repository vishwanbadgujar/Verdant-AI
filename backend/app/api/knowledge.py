"""Read-only metadata API for the VERDANT AI disease care knowledge base.

Phase 2A intentionally exposes class metadata only (no complete disease-specific
care entries) so disease guidance stays strictly gated behind server-side scan
eligibility checks in ``POST /api/scan/predict``.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.services.care_knowledge_service import CareKnowledgeService

router = APIRouter(prefix="/api/knowledge", tags=["Disease Knowledge Metadata"])


@router.get("/classes")
def list_supported_class_metadata(request: Request):
    """Return metadata only for the 15 supported MVP classes."""
    kb_service: CareKnowledgeService | None = getattr(
        request.app.state, "care_knowledge_service", None
    )
    if kb_service is None or not kb_service.is_loaded:
        kb_error = getattr(request.app.state, "care_knowledge_error", None)
        detail = (
            f"Disease care knowledge base is unavailable: {kb_error}"
            if kb_error
            else "Disease care knowledge base is unavailable"
        )
        raise HTTPException(status_code=503, detail=detail)

    classes = kb_service.list_class_metadata()
    return {
        "kb_version": kb_service.kb_version,
        "schema_version": kb_service.schema_version,
        "geographic_context": kb_service.geographic_context,
        "count": len(classes),
        "classes": classes,
    }
