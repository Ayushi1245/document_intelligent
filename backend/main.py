"""
FastAPI application entry point for the Document Intelligence System.

Provides REST API for document upload, extraction, matching, and review.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.routes import extract, match, upload
from core.utils import ensure_dir, setup_logging

# Setup
logger = setup_logging()

# Directories
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = ensure_dir(BASE_DIR / "uploads")
OUTPUTS_DIR = ensure_dir(BASE_DIR / "outputs")

# FastAPI app
app = FastAPI(
    title="Document Intelligence API",
    description=(
        "End-to-end document intelligence system for extracting structured data "
        "from invoices, purchase orders, and business documents."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for serving uploaded PDFs
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")

# Include routers
app.include_router(upload.router, prefix="/api", tags=["Documents"])
app.include_router(extract.router, prefix="/api", tags=["Extraction"])
app.include_router(match.router, prefix="/api", tags=["Matching"])


@app.get("/", tags=["Health"])
async def root():
    """API root — health check."""
    return {
        "service": "Document Intelligence API",
        "version": "1.0.0",
        "status": "healthy",
        "docs": "/docs",
    }


@app.get("/api/health", tags=["Health"])
async def health_check():
    """Detailed health check with system info."""
    # Check if required directories exist
    uploads_ok = UPLOADS_DIR.exists()
    outputs_ok = OUTPUTS_DIR.exists()

    # Count documents
    doc_count = len(list(UPLOADS_DIR.glob("*.pdf")))
    result_count = len(list(OUTPUTS_DIR.glob("*.json")))

    return {
        "status": "healthy" if (uploads_ok and outputs_ok) else "degraded",
        "uploads_directory": str(UPLOADS_DIR),
        "outputs_directory": str(OUTPUTS_DIR),
        "document_count": doc_count,
        "result_count": result_count,
    }
