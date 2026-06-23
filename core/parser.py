"""
Line-item parsing and normalization for extracted document tables.

Handles column classification, numeric parsing with locale awareness,
merged row fixing, header extraction, and total validation.
"""

from __future__ import annotations

import re
from typing import Optional

import pandas as pd

from core.utils import logger, sanitize_text
from models.schemas import DocumentHeader, LineItem


# Column classification patterns
COLUMN_PATTERNS = {
    "description": re.compile(
        r"(desc|item|product|service|particular|detail|name|material)",
        re.IGNORECASE,
    ),
    "quantity": re.compile(
        r"(qty|quantity|qnty|units|count|pcs|nos)",
        re.IGNORECASE,
    ),
    "unit_price": re.compile(
        r"(unit\s*price|rate|price|unit\s*cost|cost\s*per|each|per\s*unit)",
        re.IGNORECASE,
    ),
    "total": re.compile(
        r"(total|amount|amt|value|ext|extended|line\s*total|net)",
        re.IGNORECASE,
    ),
    "unit": re.compile(
        r"(unit|uom|u\.?o\.?m|measure)",
        re.IGNORECASE,
    ),
    "item_code": re.compile(
        r"(code|sku|part\s*no|item\s*no|item\s*#|ref|catalog|hsn|sac)",
        re.IGNORECASE,
    ),
}

# Patterns for extracting header fields from raw text
HEADER_PATTERNS = {
    "document_number": [
        re.compile(r"(?:invoice|inv)[\s.#:]*(\S+)", re.IGNORECASE),
        re.compile(r"(?:bill|receipt)[\s.#:]*(\S+)", re.IGNORECASE),
        re.compile(r"(?:po|purchase\s*order)[\s.#:]*(\S+)", re.IGNORECASE),
    ],
    "date": [
        re.compile(
            r"(?:date|dated|invoice\s*date|bill\s*date)[\s:]*"
            r"(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:date|dated)[\s:]*"
            r"(\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+\d{2,4})",
            re.IGNORECASE,
        ),
    ],
    "due_date": [
        re.compile(
            r"(?:due\s*date|payment\s*due|pay\s*by)[\s:]*"
            r"(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})",
            re.IGNORECASE,
        ),
    ],
    "po_reference": [
        re.compile(r"(?:po|purchase\s*order|p\.o\.?)[\s.#:]*(\S+)", re.IGNORECASE),
    ],
}

# Total extraction patterns
TOTAL_PATTERNS = {
    "grand_total": [
        re.compile(r"(?:grand\s*total|total\s*due|amount\s*due|total\s*payable|balance\s*due)[\s:$]*([0-9,]+\.?\d*)", re.IGNORECASE),
        re.compile(r"(?:total)[\s:$]*([0-9,]+\.?\d*)", re.IGNORECASE),
    ],
    "subtotal": [
        re.compile(r"(?:sub\s*total|subtotal|net\s*total|total\s*before\s*tax)[\s:$]*([0-9,]+\.?\d*)", re.IGNORECASE),
    ],
    "tax": [
        re.compile(r"(?:tax|vat|gst|sales\s*tax|cgst|sgst|igst)[\s:$]*([0-9,]+\.?\d*)", re.IGNORECASE),
    ],
}


def classify_columns(df: pd.DataFrame) -> dict[str, str]:
    """Classify DataFrame columns by their likely semantic type.

    Uses pattern matching on column headers, with fallback to
    content-based heuristics.

    Args:
        df: DataFrame with string column headers.

    Returns:
        Mapping of {column_name: semantic_type}.
    """
    column_map: dict[str, str] = {}
    assigned_types: set[str] = set()

    # Phase 1: Pattern match on column names
    for col in df.columns:
        col_str = str(col).strip()
        for col_type, pattern in COLUMN_PATTERNS.items():
            if col_type not in assigned_types and pattern.search(col_str):
                column_map[col] = col_type
                assigned_types.add(col_type)
                break

    # Phase 2: Content-based heuristics for unmatched columns
    for col in df.columns:
        if col in column_map:
            continue

        sample = df[col].astype(str).head(10)

        # Check if column is mostly numeric
        numeric_count = sum(1 for v in sample if _is_numeric_string(v))
        numeric_ratio = numeric_count / max(len(sample), 1)

        # Check average text length
        avg_len = sample.str.len().mean()

        if numeric_ratio > 0.7:
            # Numeric column — classify by position heuristic
            if "quantity" not in assigned_types and _looks_like_quantity(sample):
                column_map[col] = "quantity"
                assigned_types.add("quantity")
            elif "unit_price" not in assigned_types:
                column_map[col] = "unit_price"
                assigned_types.add("unit_price")
            elif "total" not in assigned_types:
                column_map[col] = "total"
                assigned_types.add("total")
        elif avg_len > 15 and "description" not in assigned_types:
            column_map[col] = "description"
            assigned_types.add("description")

    logger.debug("Column classification: %s", column_map)
    return column_map


def _is_numeric_string(value: str) -> bool:
    """Check if a string looks like a number (with commas, decimals)."""
    cleaned = value.strip().replace(",", "").replace(" ", "")
    cleaned = re.sub(r"^[$€£₹¥]", "", cleaned)
    cleaned = re.sub(r"[$€£₹¥]$", "", cleaned)
    try:
        float(cleaned)
        return True
    except ValueError:
        return False


def _looks_like_quantity(series: pd.Series) -> bool:
    """Heuristic: quantities are usually small integers."""
    values = []
    for v in series:
        parsed = parse_numeric(str(v))
        if parsed is not None:
            values.append(parsed)
    if not values:
        return False
    return all(v < 10000 and (v == int(v) or v < 100) for v in values)


def parse_numeric(value: str, locale: str = "en") -> Optional[float]:
    """Parse a numeric string with locale awareness.

    Handles formats like:
    - 1,234.56 (English)
    - 1.234,56 (European)
    - $1,234.56 (with currency symbols)
    - (1,234.56) (negative in parentheses)

    Args:
        value: String to parse.
        locale: Locale hint ('en' or 'eu').

    Returns:
        Parsed float or None if not numeric.
    """
    if not value or not value.strip():
        return None

    text = str(value).strip()

    # Check for parenthetical negatives: (1,234.56)
    is_negative = False
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
        is_negative = True
    elif text.startswith("-"):
        text = text[1:]
        is_negative = True

    # Remove currency symbols and whitespace
    text = re.sub(r"[$€£₹¥\s]", "", text)

    if not text:
        return None

    # Detect locale from separators
    # European format uses comma as decimal: 1.234,56 (comma followed by 1-2 digits)
    # English thousands use comma followed by 3 digits: 1,234 or 10,000
    comma_is_decimal = False
    if locale == "eu":
        comma_is_decimal = True
    elif text.count(",") == 1 and text.rfind(",") > text.rfind("."):
        # Check digits after comma — if exactly 1-2, it's a decimal separator
        after_comma = text[text.rfind(",") + 1:]
        if len(after_comma) <= 2:
            comma_is_decimal = True

    if comma_is_decimal:
        # European format: 1.234,56
        text = text.replace(".", "").replace(",", ".")
    else:
        # English format: 1,234.56
        text = text.replace(",", "")

    try:
        result = float(text)
        return -result if is_negative else result
    except ValueError:
        return None


def fix_merged_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Fix rows that were split during extraction (merged cells in PDF).

    Detects rows where only the description column has content and
    merges them with the previous row.

    Args:
        df: DataFrame with potentially split rows.

    Returns:
        DataFrame with merged rows.
    """
    if df.empty or len(df) < 2:
        return df

    merged_rows = []
    skip_next = False

    for i in range(len(df)):
        if skip_next:
            skip_next = False
            continue

        row = df.iloc[i].copy()

        # Check if next row is a continuation (only description-like content)
        if i + 1 < len(df):
            next_row = df.iloc[i + 1]
            non_empty_next = sum(1 for v in next_row if str(v).strip())

            # Get the text content of the next row to check if it's a summary
            next_texts = [str(v).strip() for v in next_row if str(v).strip()]
            next_main_text = next_texts[0] if next_texts else ""

            if non_empty_next <= 2 and not _is_summary_row(next_main_text):
                # Likely a continuation row — merge text fields
                for col in df.columns:
                    current_val = str(row[col]).strip()
                    next_val = str(next_row[col]).strip()
                    if next_val and not _is_numeric_string(next_val):
                        row[col] = f"{current_val} {next_val}".strip()
                skip_next = True

        merged_rows.append(row)

    result = pd.DataFrame(merged_rows, columns=df.columns).reset_index(drop=True)
    if len(result) < len(df):
        logger.info("Merged %d split rows → %d rows", len(df), len(result))
    return result


def parse_line_items(df: pd.DataFrame) -> list[LineItem]:
    """Parse a DataFrame into structured LineItem objects.

    Steps:
    1. Fix merged rows
    2. Classify columns
    3. Extract and validate each row

    Args:
        df: DataFrame extracted from a document table.

    Returns:
        List of LineItem objects with confidence scores.
    """
    if df.empty:
        return []

    # Fix merged rows first
    df = fix_merged_rows(df)

    # Classify columns
    col_map = classify_columns(df)
    reverse_map: dict[str, str] = {v: k for k, v in col_map.items()}

    items: list[LineItem] = []
    for idx, row in df.iterrows():
        confidence = 1.0

        # Extract description
        desc_col = reverse_map.get("description")
        description = str(row[desc_col]).strip() if desc_col and desc_col in df.columns else ""
        if not description:
            # Try to find the longest text in the row
            texts = [(str(v).strip(), len(str(v).strip())) for v in row]
            texts.sort(key=lambda x: x[1], reverse=True)
            description = texts[0][0] if texts else ""
            confidence *= 0.7

        # Skip rows that look like headers or totals
        if _is_summary_row(description):
            continue

        # Extract numeric fields
        qty = _extract_field(row, reverse_map.get("quantity"), df.columns)
        unit_price = _extract_field(row, reverse_map.get("unit_price"), df.columns)
        total = _extract_field(row, reverse_map.get("total"), df.columns)

        # Extract optional fields
        unit_col = reverse_map.get("unit")
        unit = str(row[unit_col]).strip() if unit_col and unit_col in df.columns else None

        code_col = reverse_map.get("item_code")
        item_code = str(row[code_col]).strip() if code_col and code_col in df.columns else None

        # Adjust confidence based on field completeness
        if qty is None:
            confidence *= 0.8
        if total is None:
            confidence *= 0.7

        # Cross-validate total
        if qty is not None and unit_price is not None and total is not None:
            expected = round(qty * unit_price, 2)
            if abs(expected - total) > 0.02:
                confidence *= 0.6
                logger.debug(
                    "Line %d: total mismatch (%.2f vs expected %.2f)",
                    idx + 1, total, expected,
                )

        items.append(LineItem(
            index=len(items) + 1,
            description=description,
            quantity=qty,
            unit_price=unit_price,
            total=total,
            unit=unit if unit else None,
            item_code=item_code if item_code else None,
            confidence=round(confidence, 3),
        ))

    logger.info("Parsed %d line items from table", len(items))
    return items


def _extract_field(
    row: pd.Series,
    col_name: Optional[str],
    all_columns: pd.Index,
) -> Optional[float]:
    """Safely extract a numeric field from a row."""
    if col_name and col_name in all_columns:
        return parse_numeric(str(row[col_name]))
    return None


def _is_summary_row(text: str) -> bool:
    """Check if a row is a summary/total row (not a line item)."""
    summary_keywords = [
        "subtotal", "sub total", "grand total", "total",
        "tax", "vat", "gst", "discount",
        "shipping", "freight", "handling",
        "balance due", "amount due", "net amount",
    ]
    text_lower = text.lower().strip()
    return any(text_lower.startswith(kw) or text_lower == kw for kw in summary_keywords)


def extract_header(text: str) -> DocumentHeader:
    """Extract document header fields from raw text using regex patterns.

    Args:
        text: Full extracted text from the document.

    Returns:
        DocumentHeader with extracted fields.
    """
    if not text:
        return DocumentHeader()

    text = sanitize_text(text)
    fields: dict = {}
    confidence = 1.0

    # Extract each header field
    for field_name, patterns in HEADER_PATTERNS.items():
        for pattern in patterns:
            match = pattern.search(text)
            if match:
                fields[field_name] = match.group(1).strip()
                break

    # Detect document type
    text_lower = text.lower()
    if "invoice" in text_lower or "bill" in text_lower:
        fields["document_type"] = "INVOICE"
    elif "purchase order" in text_lower or "p.o." in text_lower:
        fields["document_type"] = "PURCHASE_ORDER"
    elif "receipt" in text_lower:
        fields["document_type"] = "RECEIPT"
    elif "credit note" in text_lower or "credit memo" in text_lower:
        fields["document_type"] = "CREDIT_NOTE"

    # Extract vendor name (heuristic: text after "from" or company-like patterns)
    vendor_patterns = [
        re.compile(r"(?:from|seller|vendor|supplier|billed?\s*by)[\s:]*(.+?)(?:\n|$)", re.IGNORECASE),
    ]
    for pattern in vendor_patterns:
        match = pattern.search(text)
        if match:
            fields["vendor_name"] = match.group(1).strip()[:100]
            break

    # Extract buyer
    buyer_patterns = [
        re.compile(r"(?:to|buyer|customer|bill\s*to|ship\s*to|sold\s*to)[\s:]*(.+?)(?:\n|$)", re.IGNORECASE),
    ]
    for pattern in buyer_patterns:
        match = pattern.search(text)
        if match:
            fields["buyer_name"] = match.group(1).strip()[:100]
            break

    # Detect currency
    if re.search(r"[$]|USD|US\s*Dollar", text, re.IGNORECASE):
        fields["currency"] = "USD"
    elif re.search(r"[€]|EUR", text, re.IGNORECASE):
        fields["currency"] = "EUR"
    elif re.search(r"[£]|GBP", text, re.IGNORECASE):
        fields["currency"] = "GBP"
    elif re.search(r"[₹]|INR|Rs\.?", text, re.IGNORECASE):
        fields["currency"] = "INR"

    # Adjust confidence based on fields found
    if not fields.get("document_number"):
        confidence *= 0.6
    if not fields.get("date"):
        confidence *= 0.8

    fields["confidence"] = round(confidence, 3)

    return DocumentHeader(**fields)


def extract_totals(text: str) -> dict[str, Optional[float]]:
    """Extract grand total, subtotal, and tax amounts from document text.

    Args:
        text: Full extracted text.

    Returns:
        Dict with keys: grand_total, subtotal, tax_amount.
    """
    results: dict[str, Optional[float]] = {
        "grand_total": None,
        "subtotal": None,
        "tax_amount": None,
    }

    field_mapping = {
        "grand_total": "grand_total",
        "subtotal": "subtotal",
        "tax": "tax_amount",
    }

    for pattern_key, result_key in field_mapping.items():
        for pattern in TOTAL_PATTERNS[pattern_key]:
            match = pattern.search(text)
            if match:
                value = parse_numeric(match.group(1))
                if value is not None:
                    results[result_key] = value
                    break

    return results


def validate_totals(
    items: list[LineItem],
    grand_total: Optional[float],
    tolerance: float = 0.02,
) -> tuple[bool, str]:
    """Validate that line item totals sum to the document grand total.

    Args:
        items: List of parsed line items.
        grand_total: Document-level grand total.
        tolerance: Acceptable difference threshold.

    Returns:
        Tuple of (is_valid, message).
    """
    if grand_total is None:
        return True, "No grand total to validate against"

    items_sum = sum(item.total or 0.0 for item in items)
    diff = abs(items_sum - grand_total)

    if diff <= tolerance:
        return True, f"Totals match: items={items_sum:.2f}, grand_total={grand_total:.2f}"
    else:
        return False, (
            f"Total mismatch: items sum={items_sum:.2f}, "
            f"grand_total={grand_total:.2f}, diff={diff:.2f}"
        )
