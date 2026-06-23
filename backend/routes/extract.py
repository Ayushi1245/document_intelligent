"""
Extraction and review endpoints.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from core.extractor import extract_document
from core.parser import extract_header, extract_totals, parse_line_items
from core.utils import ensure_dir, logger
from models.schemas import ExtractionResult, ReviewStatus

router = APIRouter()

BASE_DIR = Path(__file__).resolve().parent.parent.parent
UPLOADS_DIR = ensure_dir(BASE_DIR / "uploads")
OUTPUTS_DIR = ensure_dir(BASE_DIR / "outputs")


class ReviewUpdate(BaseModel):
    """Request body for updating review status."""
    status: ReviewStatus
    notes: str = ""


@router.post("/extract/{doc_id}", response_model=ExtractionResult)
async def extract_document_endpoint(doc_id: str):
    """Run the extraction pipeline on an uploaded document.

    Extracts tables, header fields, line items, and totals.
    Results are cached to the outputs directory.
    """
    # Find the document
    meta_path = UPLOADS_DIR / f"{doc_id}_meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")

    meta = json.loads(meta_path.read_text())
    pdf_path = Path(meta["file_path"])

    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF file not found on disk")

    logger.info("Starting extraction for document: %s", doc_id)

    try:
        # Run extraction pipeline
        tables, full_text, extraction_meta = extract_document(pdf_path)

        # Parse header from text
        header = extract_header(full_text)

        # Parse line items from tables
        all_items = []
        for table in tables:
            items = parse_line_items(table)
            all_items.extend(items)

        # Re-index items
        for i, item in enumerate(all_items):
            item.index = i + 1

        # Extract totals from text
        totals = extract_totals(full_text)

        # Build result
        result = ExtractionResult(
            doc_id=doc_id,
            header=header,
            line_items=all_items,
            subtotal=totals.get("subtotal"),
            tax_amount=totals.get("tax_amount"),
            grand_total=totals.get("grand_total"),
            raw_text=full_text[:5000],  # Truncate for storage
            metadata=extraction_meta,
            review_status=ReviewStatus.PENDING,
        )

        # Cache result
        result_path = OUTPUTS_DIR / f"{doc_id}_result.json"
        result_path.write_text(result.model_dump_json(indent=2))
        logger.info("Extraction result saved: %s", result_path)

        return result

    except Exception as e:
        logger.error("Extraction failed for %s: %s", doc_id, str(e))
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")


@router.get("/results/{doc_id}", response_model=ExtractionResult)
async def get_results(doc_id: str):
    """Retrieve cached extraction results for a document."""
    result_path = OUTPUTS_DIR / f"{doc_id}_result.json"
    if not result_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No extraction results for document {doc_id}. Run extraction first.",
        )

    try:
        data = json.loads(result_path.read_text())
        return ExtractionResult(**data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load results: {str(e)}")


@router.put("/results/{doc_id}/review")
async def update_review_status(doc_id: str, update: ReviewUpdate):
    """Update the review status of extraction results."""
    result_path = OUTPUTS_DIR / f"{doc_id}_result.json"
    if not result_path.exists():
        raise HTTPException(status_code=404, detail=f"No results for document {doc_id}")

    try:
        data = json.loads(result_path.read_text())
        data["review_status"] = update.status.value

        # Save updated result
        result_path.write_text(json.dumps(data, indent=2, default=str))
        logger.info("Review status updated for %s: %s", doc_id, update.status.value)

        return {
            "doc_id": doc_id,
            "review_status": update.status.value,
            "message": "Review status updated",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update: {str(e)}")
