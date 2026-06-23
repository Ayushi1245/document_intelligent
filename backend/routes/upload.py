"""
Document upload and management endpoints.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel

from core.utils import ensure_dir, hash_document, logger

router = APIRouter()

BASE_DIR = Path(__file__).resolve().parent.parent.parent
UPLOADS_DIR = ensure_dir(BASE_DIR / "uploads")
OUTPUTS_DIR = ensure_dir(BASE_DIR / "outputs")

ALLOWED_MIME_TYPES = {"application/pdf"}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB


class DocumentInfo(BaseModel):
    """Document metadata response."""
    doc_id: str
    file_name: str
    file_size: int
    file_hash: str
    uploaded_at: str
    has_results: bool = False


@router.post("/upload", response_model=DocumentInfo)
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF document for processing.

    Validates file type and size, saves to uploads directory,
    and returns a unique document ID.
    """
    # Validate MIME type
    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {file.content_type}. Only PDF files are accepted.",
        )

    # Read file content
    content = await file.read()

    # Validate file size
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({len(content)} bytes). Maximum size is {MAX_FILE_SIZE} bytes.",
        )

    # Generate unique ID
    doc_id = str(uuid.uuid4())[:8]
    safe_name = "".join(c for c in file.filename if c.isalnum() or c in "._- ").strip()
    save_path = UPLOADS_DIR / f"{doc_id}_{safe_name}"

    # Save file
    save_path.write_bytes(content)
    logger.info("Uploaded document: %s → %s", file.filename, save_path.name)

    # Compute hash
    file_hash = hash_document(save_path)

    # Save metadata
    meta = {
        "doc_id": doc_id,
        "file_name": safe_name,
        "original_name": file.filename,
        "file_path": str(save_path),
        "file_size": len(content),
        "file_hash": file_hash,
        "uploaded_at": datetime.now().isoformat(),
    }
    meta_path = UPLOADS_DIR / f"{doc_id}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))

    return DocumentInfo(
        doc_id=doc_id,
        file_name=safe_name,
        file_size=len(content),
        file_hash=file_hash,
        uploaded_at=meta["uploaded_at"],
    )


@router.get("/documents", response_model=list[DocumentInfo])
async def list_documents():
    """List all uploaded documents."""
    documents = []
    for meta_file in sorted(UPLOADS_DIR.glob("*_meta.json")):
        try:
            meta = json.loads(meta_file.read_text())
            doc_id = meta["doc_id"]
            has_results = (OUTPUTS_DIR / f"{doc_id}_result.json").exists()
            documents.append(DocumentInfo(
                doc_id=doc_id,
                file_name=meta["file_name"],
                file_size=meta["file_size"],
                file_hash=meta["file_hash"],
                uploaded_at=meta["uploaded_at"],
                has_results=has_results,
            ))
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Skipping malformed metadata: %s (%s)", meta_file, e)

    return documents


@router.get("/documents/{doc_id}", response_model=DocumentInfo)
async def get_document(doc_id: str):
    """Get metadata for a specific document."""
    meta_path = UPLOADS_DIR / f"{doc_id}_meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")

    meta = json.loads(meta_path.read_text())
    has_results = (OUTPUTS_DIR / f"{doc_id}_result.json").exists()

    return DocumentInfo(
        doc_id=meta["doc_id"],
        file_name=meta["file_name"],
        file_size=meta["file_size"],
        file_hash=meta["file_hash"],
        uploaded_at=meta["uploaded_at"],
        has_results=has_results,
    )


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document and its associated files."""
    meta_path = UPLOADS_DIR / f"{doc_id}_meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")

    meta = json.loads(meta_path.read_text())

    # Delete PDF file
    pdf_path = Path(meta["file_path"])
    if pdf_path.exists():
        pdf_path.unlink()

    # Delete metadata
    meta_path.unlink()

    # Delete results if they exist
    result_path = OUTPUTS_DIR / f"{doc_id}_result.json"
    if result_path.exists():
        result_path.unlink()

    logger.info("Deleted document: %s", doc_id)
    return {"message": f"Document {doc_id} deleted"}
