"""
Tests for the Document Intelligence extraction pipeline.

Tests cover numeric parsing, column classification, merged row detection,
header extraction, total validation, and schema validation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.parser import (
    classify_columns,
    extract_header,
    extract_totals,
    fix_merged_rows,
    parse_line_items,
    parse_numeric,
    validate_totals,
)
from models.schemas import (
    DocumentHeader,
    ExtractionMetadata,
    ExtractionResult,
    LineItem,
    ReviewStatus,
)


# ──────────────────────── Numeric Parsing ────────────────────────


class TestParseNumeric:
    """Tests for parse_numeric function."""

    def test_simple_integer(self):
        assert parse_numeric("42") == 42.0

    def test_simple_float(self):
        assert parse_numeric("3.14") == 3.14

    def test_comma_separated_thousands(self):
        assert parse_numeric("1,234.56") == 1234.56

    def test_large_number(self):
        assert parse_numeric("1,234,567.89") == 1234567.89

    def test_currency_prefix_dollar(self):
        assert parse_numeric("$1,234.56") == 1234.56

    def test_currency_prefix_euro(self):
        assert parse_numeric("€500.00") == 500.00

    def test_currency_prefix_rupee(self):
        assert parse_numeric("₹10,000") == 10000.0

    def test_negative_with_parentheses(self):
        assert parse_numeric("(1,234.56)") == -1234.56

    def test_negative_with_minus(self):
        assert parse_numeric("-500.00") == -500.00

    def test_european_format(self):
        assert parse_numeric("1.234,56", locale="eu") == 1234.56

    def test_empty_string(self):
        assert parse_numeric("") is None

    def test_none_input(self):
        assert parse_numeric(None) is None

    def test_non_numeric(self):
        assert parse_numeric("hello") is None

    def test_whitespace(self):
        assert parse_numeric("  1234.56  ") == 1234.56

    def test_zero(self):
        assert parse_numeric("0") == 0.0

    def test_integer_no_decimals(self):
        assert parse_numeric("100") == 100.0


# ──────────────────── Column Classification ─────────────────────


class TestClassifyColumns:
    """Tests for classify_columns function."""

    def test_standard_invoice_columns(self):
        df = pd.DataFrame({
            "Description": ["Widget A", "Widget B"],
            "Quantity": ["10", "5"],
            "Unit Price": ["25.00", "30.00"],
            "Total": ["250.00", "150.00"],
        })
        result = classify_columns(df)
        assert result.get("Description") == "description"
        assert result.get("Quantity") == "quantity"
        assert result.get("Unit Price") == "unit_price"
        assert result.get("Total") == "total"

    def test_abbreviated_columns(self):
        df = pd.DataFrame({
            "Desc": ["Item 1"],
            "Qty": ["10"],
            "Amt": ["100"],
        })
        result = classify_columns(df)
        assert result.get("Desc") == "description"
        assert result.get("Qty") == "quantity"

    def test_item_code_column(self):
        df = pd.DataFrame({
            "SKU": ["ABC-123"],
            "Item Name": ["Test Product"],
            "HSN Code": ["1234"],
        })
        result = classify_columns(df)
        assert result.get("Item Name") == "description"

    def test_empty_dataframe(self):
        df = pd.DataFrame()
        result = classify_columns(df)
        assert result == {}


# ──────────────────── Merged Row Detection ──────────────────────


class TestFixMergedRows:
    """Tests for fix_merged_rows function."""

    def test_no_merged_rows(self):
        df = pd.DataFrame({
            "Description": ["Item A", "Item B"],
            "Qty": ["10", "5"],
            "Total": ["100", "50"],
        })
        result = fix_merged_rows(df)
        assert len(result) == 2

    def test_merged_continuation_row(self):
        df = pd.DataFrame({
            "Description": ["Item A - Long", "continuation text", "Item B"],
            "Qty": ["10", "", "5"],
            "Total": ["100", "", "50"],
        })
        result = fix_merged_rows(df)
        assert len(result) == 2
        assert "continuation text" in result.iloc[0]["Description"]

    def test_single_row(self):
        df = pd.DataFrame({"A": ["test"]})
        result = fix_merged_rows(df)
        assert len(result) == 1

    def test_empty_dataframe(self):
        df = pd.DataFrame()
        result = fix_merged_rows(df)
        assert len(result) == 0


# ──────────────────── Header Extraction ─────────────────────────


class TestExtractHeader:
    """Tests for extract_header function."""

    def test_invoice_number(self):
        text = "Invoice #: INV-2024-001\nDate: 15/01/2024"
        header = extract_header(text)
        assert header.document_number == "INV-2024-001"
        assert header.document_type == "INVOICE"

    def test_date_extraction(self):
        text = "Invoice Date: 15/01/2024\nTotal: $500.00"
        header = extract_header(text)
        assert header.date == "15/01/2024"

    def test_purchase_order_detection(self):
        text = "Purchase Order PO-5678\nDate: 01/03/2024"
        header = extract_header(text)
        assert header.document_type == "PURCHASE_ORDER"

    def test_currency_detection_usd(self):
        text = "Invoice #123\nTotal: $1,000.00"
        header = extract_header(text)
        assert header.currency == "USD"

    def test_currency_detection_inr(self):
        text = "Invoice #123\nTotal: ₹50,000"
        header = extract_header(text)
        assert header.currency == "INR"

    def test_empty_text(self):
        header = extract_header("")
        assert isinstance(header, DocumentHeader)

    def test_vendor_extraction(self):
        text = "From: Acme Corporation\nInvoice #123"
        header = extract_header(text)
        assert header.vendor_name is not None
        assert "Acme" in header.vendor_name

    def test_buyer_extraction(self):
        text = "Bill To: John Smith\nInvoice #456"
        header = extract_header(text)
        assert header.buyer_name is not None


# ──────────────────── Total Extraction ──────────────────────────


class TestExtractTotals:
    """Tests for extract_totals function."""

    def test_grand_total(self):
        text = "Subtotal: 1,000.00\nTax: 100.00\nGrand Total: 1,100.00"
        totals = extract_totals(text)
        assert totals["grand_total"] == 1100.00
        assert totals["subtotal"] == 1000.00
        assert totals["tax_amount"] == 100.00

    def test_total_only(self):
        text = "Total: 500.00"
        totals = extract_totals(text)
        assert totals["grand_total"] == 500.00

    def test_no_totals(self):
        text = "Some random text without any totals"
        totals = extract_totals(text)
        assert totals["grand_total"] is None


# ──────────────────── Total Validation ──────────────────────────


class TestValidateTotals:
    """Tests for validate_totals function."""

    def test_valid_totals(self):
        items = [
            LineItem(index=1, description="A", total=100.00),
            LineItem(index=2, description="B", total=200.00),
        ]
        is_valid, msg = validate_totals(items, grand_total=300.00)
        assert is_valid is True

    def test_invalid_totals(self):
        items = [
            LineItem(index=1, description="A", total=100.00),
            LineItem(index=2, description="B", total=200.00),
        ]
        is_valid, msg = validate_totals(items, grand_total=500.00)
        assert is_valid is False
        assert "mismatch" in msg.lower()

    def test_no_grand_total(self):
        items = [LineItem(index=1, description="A", total=100.00)]
        is_valid, msg = validate_totals(items, grand_total=None)
        assert is_valid is True

    def test_tolerance(self):
        items = [LineItem(index=1, description="A", total=100.01)]
        is_valid, _ = validate_totals(items, grand_total=100.00, tolerance=0.02)
        assert is_valid is True


# ──────────────────── Schema Validation ─────────────────────────


class TestSchemas:
    """Tests for Pydantic schemas."""

    def test_line_item_computed_total(self):
        item = LineItem(index=1, description="Test", quantity=5, unit_price=10.0, total=50.0)
        assert item.computed_total == 50.0
        assert item.total_mismatch is False

    def test_line_item_total_mismatch(self):
        item = LineItem(index=1, description="Test", quantity=5, unit_price=10.0, total=60.0)
        assert item.computed_total == 50.0
        assert item.total_mismatch is True

    def test_extraction_result_items_total(self):
        result = ExtractionResult(
            doc_id="test-001",
            line_items=[
                LineItem(index=1, description="A", total=100.0),
                LineItem(index=2, description="B", total=200.0),
            ],
            metadata=ExtractionMetadata(file_name="test.pdf"),
        )
        assert result.items_total == 300.0

    def test_review_status_enum(self):
        assert ReviewStatus.PENDING.value == "pending"
        assert ReviewStatus.APPROVED.value == "approved"


# ──────────────────── Parse Line Items Integration ──────────────


class TestParseLineItems:
    """Integration tests for parse_line_items."""

    def test_basic_table(self):
        df = pd.DataFrame({
            "Description": ["Widget A", "Widget B", "Widget C"],
            "Qty": ["10", "5", "20"],
            "Unit Price": ["25.00", "30.00", "15.00"],
            "Total": ["250.00", "150.00", "300.00"],
        })
        items = parse_line_items(df)
        assert len(items) == 3
        assert items[0].description == "Widget A"
        assert items[0].quantity == 10.0
        assert items[0].unit_price == 25.0
        assert items[0].total == 250.0

    def test_skips_total_rows(self):
        df = pd.DataFrame({
            "Description": ["Widget A", "Subtotal", "Grand Total"],
            "Qty": ["10", "", ""],
            "Total": ["250.00", "250.00", "250.00"],
        })
        items = parse_line_items(df)
        assert len(items) == 1
        assert items[0].description == "Widget A"

    def test_empty_table(self):
        df = pd.DataFrame()
        items = parse_line_items(df)
        assert items == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
