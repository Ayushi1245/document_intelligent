"""
Document matching endpoints.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from core.matcher import match_documents
from core.utils import ensure_dir, logger
from models.schemas import ExtractionResult, MatchResult

router = APIRouter()

BASE_DIR = Path(__file__).resolve().parent.parent.parent
OUTPUTS_DIR = ensure_dir(BASE_DIR / "outputs")


class MatchRequest(BaseModel):
    """Request body for document matching."""
    source_doc_id: str
    target_doc_id: str
    description_threshold: float = 70.0
    amount_tolerance: float = 0.02


@router.post("/match", response_model=MatchResult)
async def match_documents_endpoint(request: MatchRequest):
    """Match two documents and identify discrepancies.

    Both documents must have been previously extracted.
    """
    # Load source results
    source_path = OUTPUTS_DIR / f"{request.source_doc_id}_result.json"
    if not source_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No extraction results for source document {request.source_doc_id}",
        )

    target_path = OUTPUTS_DIR / f"{request.target_doc_id}_result.json"
    if not target_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No extraction results for target document {request.target_doc_id}",
        )

    try:
        source = ExtractionResult(**json.loads(source_path.read_text()))
        target = ExtractionResult(**json.loads(target_path.read_text()))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load results: {str(e)}")

    logger.info(
        "Matching documents: %s vs %s",
        request.source_doc_id, request.target_doc_id,
    )

    try:
        result = match_documents(
            source=source,
            target=target,
            description_threshold=request.description_threshold,
            amount_tolerance=request.amount_tolerance,
        )

        # Cache match result
        match_id = f"{request.source_doc_id}_vs_{request.target_doc_id}"
        match_path = OUTPUTS_DIR / f"{match_id}_match.json"
        match_path.write_text(result.model_dump_json(indent=2))

        return result

    except Exception as e:
        logger.error("Matching failed: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Matching failed: {str(e)}")
