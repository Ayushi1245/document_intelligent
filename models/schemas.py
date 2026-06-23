"""
Pydantic v2 schemas for the Document Intelligence System.

Defines structured models for extraction results, line items,
document headers, matching results, and review statuses.
"""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, computed_field


class ReviewStatus(str, enum.Enum):
    """Review status for extracted documents."""
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    NEEDS_REVIEW = "needs_review"


class ExtractionMethod(str, enum.Enum):
    """Method used for extraction."""
    PDFPLUMBER = "pdfplumber"
    OCR = "ocr"
    HYBRID = "hybrid"


class LineItem(BaseModel):
    """A single extracted line item from a document."""
    index: int = Field(..., description="Line item position (1-indexed)")
    description: str = Field(..., description="Item description text")
    quantity: Optional[float] = Field(None, ge=0, description="Quantity ordered/invoiced")
    unit_price: Optional[float] = Field(None, ge=0, description="Price per unit")
    total: Optional[float] = Field(None, description="Line item total amount")
    unit: Optional[str] = Field(None, description="Unit of measure (e.g., EA, KG, BOX)")
    item_code: Optional[str] = Field(None, description="Product/SKU code if present")
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0,
        description="Extraction confidence score (0.0 - 1.0)"
    )

    @computed_field
    @property
    def computed_total(self) -> Optional[float]:
        """Calculate expected total from qty * unit_price."""
        if self.quantity is not None and self.unit_price is not None:
            return round(self.quantity * self.unit_price, 2)
        return None

    @computed_field
    @property
    def total_mismatch(self) -> bool:
        """Flag if extracted total doesn't match computed total."""
        if self.total is not None and self.computed_total is not None:
            return abs(self.total - self.computed_total) > 0.01
        return False


class DocumentHeader(BaseModel):
    """Extracted header/metadata fields from a document."""
    document_type: Optional[str] = Field(None, description="INVOICE, PO, RECEIPT, etc.")
    document_number: Optional[str] = Field(None, description="Invoice/PO number")
    date: Optional[str] = Field(None, description="Document date (as extracted)")
    due_date: Optional[str] = Field(None, description="Payment due date")
    vendor_name: Optional[str] = Field(None, description="Seller/vendor name")
    vendor_address: Optional[str] = Field(None, description="Vendor address")
    buyer_name: Optional[str] = Field(None, description="Buyer/customer name")
    buyer_address: Optional[str] = Field(None, description="Buyer address")
    currency: str = Field(default="USD", description="Currency code")
    po_reference: Optional[str] = Field(None, description="Related PO reference number")
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0,
        description="Overall header extraction confidence"
    )


class ExtractionMetadata(BaseModel):
    """Metadata about the extraction process."""
    file_name: str
    file_hash: str = Field(default="", description="SHA256 hash for dedup")
    page_count: int = Field(default=0, ge=0)
    extraction_method: ExtractionMethod = ExtractionMethod.PDFPLUMBER
    processing_time_seconds: float = Field(default=0.0, ge=0.0)
    extracted_at: datetime = Field(default_factory=datetime.now)
    warnings: list[str] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    """Complete extraction result for a single document."""
    doc_id: str = Field(..., description="Unique document identifier")
    header: DocumentHeader = Field(default_factory=DocumentHeader)
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: Optional[float] = Field(None, description="Subtotal before tax")
    tax_amount: Optional[float] = Field(None, description="Tax amount")
    grand_total: Optional[float] = Field(None, description="Grand total / amount due")
    raw_text: str = Field(default="", description="Full extracted text for search")
    metadata: ExtractionMetadata = Field(...)
    review_status: ReviewStatus = ReviewStatus.PENDING

    @computed_field
    @property
    def items_total(self) -> float:
        """Sum of all line item totals."""
        return round(sum(item.total or 0.0 for item in self.line_items), 2)

    @computed_field
    @property
    def total_validation_ok(self) -> bool:
        """Check if line items sum matches grand total (within tolerance)."""
        if self.grand_total is not None and self.line_items:
            return abs(self.items_total - self.grand_total) < 0.02
        return True  # Can't validate if no grand total


class MatchedLineItem(BaseModel):
    """A pair of matched line items between two documents."""
    source_item: LineItem
    target_item: LineItem
    description_similarity: float = Field(ge=0.0, le=100.0, description="RapidFuzz score")
    quantity_match: bool = True
    price_match: bool = True
    total_match: bool = True


class Discrepancy(BaseModel):
    """A specific discrepancy found during matching."""
    field: str = Field(..., description="Field name with discrepancy")
    source_value: str
    target_value: str
    severity: str = Field(default="warning", description="info, warning, critical")
    message: str = Field(default="")


class MatchResult(BaseModel):
    """Result of matching two documents (e.g., Invoice vs PO)."""
    source_doc_id: str
    target_doc_id: str
    overall_match_score: float = Field(ge=0.0, le=1.0, description="0.0 = no match, 1.0 = perfect")
    header_match: bool = Field(default=False, description="Document numbers / dates match")
    matched_items: list[MatchedLineItem] = Field(default_factory=list)
    unmatched_source_items: list[LineItem] = Field(default_factory=list)
    unmatched_target_items: list[LineItem] = Field(default_factory=list)
    discrepancies: list[Discrepancy] = Field(default_factory=list)
    matched_at: datetime = Field(default_factory=datetime.now)
