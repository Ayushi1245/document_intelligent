"""
Core extraction pipeline for the Document Intelligence System.

Implements multi-strategy extraction: pdfplumber (primary) with
OCR fallback for scanned or low-quality documents.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import pandas as pd
import pdfplumber

from core.preprocess import enhance_for_ocr, pdf_to_images
from core.utils import hash_document, logger, sanitize_text
from models.schemas import ExtractionMetadata, ExtractionMethod


# Tuned pdfplumber table settings for invoice-style documents
TABLE_SETTINGS = {
    "vertical_strategy": "lines_strict",
    "horizontal_strategy": "lines_strict",
    "snap_tolerance": 5,
    "snap_x_tolerance": 5,
    "snap_y_tolerance": 5,
    "join_tolerance": 5,
    "join_x_tolerance": 5,
    "join_y_tolerance": 5,
    "edge_min_length": 10,
    "min_words_vertical": 2,
    "min_words_horizontal": 2,
    "text_tolerance": 3,
    "text_x_tolerance": 3,
    "text_y_tolerance": 3,
}

# Fallback settings with more aggressive detection
TABLE_SETTINGS_FALLBACK = {
    "vertical_strategy": "text",
    "horizontal_strategy": "text",
    "snap_tolerance": 8,
    "snap_x_tolerance": 8,
    "snap_y_tolerance": 8,
    "join_tolerance": 8,
    "text_tolerance": 5,
    "text_x_tolerance": 5,
    "text_y_tolerance": 5,
}


def extract_with_pdfplumber(
    pdf_path: str | Path,
    settings: Optional[dict] = None,
) -> tuple[list[pd.DataFrame], str, int]:
    """Extract tables and text from a PDF using pdfplumber.

    Tries strict line-based detection first, then falls back to
    text-based detection if results are poor.

    Args:
        pdf_path: Path to the PDF file.
        settings: Custom table extraction settings (uses defaults if None).

    Returns:
        Tuple of (list of DataFrames, full text, page count).
    """
    pdf_path = Path(pdf_path)
    logger.info("Extracting with pdfplumber: %s", pdf_path.name)

    all_tables: list[pd.DataFrame] = []
    full_text_parts: list[str] = []
    page_count = 0

    with pdfplumber.open(str(pdf_path)) as pdf:
        page_count = len(pdf.pages)

        for page_idx, page in enumerate(pdf.pages):
            # Extract full text
            page_text = page.extract_text() or ""
            full_text_parts.append(page_text)

            # Try strict settings first
            active_settings = settings or TABLE_SETTINGS
            tables = page.extract_tables(table_settings=active_settings)

            # If no tables found with strict settings, try fallback
            if not tables and settings is None:
                logger.debug("Page %d: No tables with strict settings, trying fallback", page_idx + 1)
                tables = page.extract_tables(table_settings=TABLE_SETTINGS_FALLBACK)

            for table_idx, table in enumerate(tables):
                if not table or len(table) < 2:
                    continue

                # Convert to DataFrame, using first row as header
                df = _table_to_dataframe(table)
                if df is not None and not df.empty:
                    df.attrs["source_page"] = page_idx + 1
                    df.attrs["table_index"] = table_idx
                    all_tables.append(df)
                    logger.debug(
                        "Page %d, Table %d: %d rows x %d cols",
                        page_idx + 1, table_idx, len(df), len(df.columns),
                    )

    full_text = sanitize_text("\n".join(full_text_parts))
    logger.info(
        "pdfplumber extracted %d tables, %d chars of text from %d pages",
        len(all_tables), len(full_text), page_count,
    )
    return all_tables, full_text, page_count


def _table_to_dataframe(table: list[list]) -> Optional[pd.DataFrame]:
    """Convert a raw pdfplumber table to a cleaned DataFrame.

    Args:
        table: Raw table data (list of rows, each a list of cell values).

    Returns:
        Cleaned DataFrame or None if table is too small/empty.
    """
    if not table or len(table) < 2:
        return None

    # Clean cell values
    cleaned = []
    for row in table:
        cleaned_row = []
        for cell in row:
            if cell is None:
                cleaned_row.append("")
            else:
                cleaned_row.append(str(cell).strip())
        cleaned_row = [c for c in cleaned_row if c is not None]
        cleaned.append(cleaned_row)

    # Use first row as header
    header = cleaned[0]
    data = cleaned[1:]

    # Normalize column count
    max_cols = max(len(row) for row in cleaned)
    header = header + [""] * (max_cols - len(header))
    normalized_data = []
    for row in data:
        row = row + [""] * (max_cols - len(row))
        normalized_data.append(row[:max_cols])

    # Create DataFrame
    df = pd.DataFrame(normalized_data, columns=header)

    # Drop completely empty rows and columns
    df = df.replace("", pd.NA)
    df = df.dropna(how="all")
    df = df.dropna(axis=1, how="all")
    df = df.fillna("")

    # Generate column names for unnamed columns
    new_cols = []
    for i, col in enumerate(df.columns):
        if not col or col.isspace():
            new_cols.append(f"col_{i}")
        else:
            new_cols.append(str(col).strip())
    df.columns = new_cols

    return df if not df.empty else None


def extract_with_ocr(pdf_path: str | Path) -> tuple[list[pd.DataFrame], str, int]:
    """Extract text from a PDF using OCR (pytesseract).

    Used as fallback when pdfplumber fails (scanned documents).

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Tuple of (list of DataFrames from OCR, full text, page count).
    """
    import pytesseract

    pdf_path = Path(pdf_path)
    logger.info("Falling back to OCR extraction: %s", pdf_path.name)

    images = pdf_to_images(pdf_path, dpi=300)
    page_count = len(images)
    full_text_parts: list[str] = []
    all_tables: list[pd.DataFrame] = []

    for page_idx, image in enumerate(images):
        # Enhance image for better OCR
        enhanced = enhance_for_ocr(image)

        # Extract text
        page_text = pytesseract.image_to_string(enhanced, config="--psm 6")
        full_text_parts.append(page_text)

        # Try to extract table data via TSV output
        tsv_data = pytesseract.image_to_data(
            enhanced, output_type=pytesseract.Output.DATAFRAME, config="--psm 6"
        )

        # Group by block to identify table-like structures
        table_df = _ocr_tsv_to_table(tsv_data)
        if table_df is not None and not table_df.empty:
            table_df.attrs["source_page"] = page_idx + 1
            table_df.attrs["extraction_method"] = "ocr"
            all_tables.append(table_df)

    full_text = sanitize_text("\n".join(full_text_parts))
    logger.info("OCR extracted %d potential tables, %d chars from %d pages",
                len(all_tables), len(full_text), page_count)
    return all_tables, full_text, page_count


def _ocr_tsv_to_table(tsv_df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Convert OCR TSV output to a structured table.

    Groups OCR words by line number and attempts to reconstruct
    a tabular structure based on spatial positioning.

    Args:
        tsv_df: DataFrame from pytesseract image_to_data.

    Returns:
        Reconstructed table DataFrame or None.
    """
    if tsv_df is None or tsv_df.empty:
        return None

    # Filter to actual text (confidence > 0)
    text_df = tsv_df[tsv_df["conf"] > 0].copy()
    if text_df.empty:
        return None

    # Group by line number, concatenate words
    lines = []
    for _, group in text_df.groupby(["block_num", "line_num"]):
        sorted_group = group.sort_values("left")
        words = sorted_group["text"].astype(str).tolist()
        lefts = sorted_group["left"].tolist()

        # Detect column boundaries by large gaps between words
        line_cells = []
        current_cell = [words[0]]
        for i in range(1, len(words)):
            gap = lefts[i] - (lefts[i - 1] + 50)  # Approximate word width
            if gap > 30:  # Large gap → new column
                line_cells.append(" ".join(current_cell))
                current_cell = [words[i]]
            else:
                current_cell.append(words[i])
        line_cells.append(" ".join(current_cell))
        lines.append(line_cells)

    if len(lines) < 2:
        return None

    # Normalize column count
    max_cols = max(len(line) for line in lines)
    normalized = [line + [""] * (max_cols - len(line)) for line in lines]

    df = pd.DataFrame(normalized[1:], columns=normalized[0])
    return df if not df.empty else None


def assess_table_quality(tables: list[pd.DataFrame]) -> float:
    """Score the quality of extracted tables (0.0 to 1.0).

    Checks for empty cells, column count consistency, and row count.

    Args:
        tables: List of extracted DataFrames.

    Returns:
        Quality score between 0.0 (poor) and 1.0 (excellent).
    """
    if not tables:
        return 0.0

    scores = []
    for df in tables:
        total_cells = df.size
        if total_cells == 0:
            scores.append(0.0)
            continue

        # Penalty for empty cells
        empty_cells = (df == "").sum().sum() + df.isna().sum().sum()
        fill_rate = 1.0 - (empty_cells / total_cells)

        # Bonus for having multiple rows (real tables have data)
        row_score = min(len(df) / 5, 1.0)

        # Bonus for having reasonable column count (3-10 for invoices)
        col_count = len(df.columns)
        col_score = 1.0 if 3 <= col_count <= 10 else 0.5

        score = (fill_rate * 0.5) + (row_score * 0.3) + (col_score * 0.2)
        scores.append(score)

    return sum(scores) / len(scores)


def extract_document(
    pdf_path: str | Path,
) -> tuple[list[pd.DataFrame], str, ExtractionMetadata]:
    """Main extraction orchestrator — tries pdfplumber first, falls back to OCR.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Tuple of (tables, full text, extraction metadata).
    """
    pdf_path = Path(pdf_path)
    start_time = time.time()
    file_hash = hash_document(pdf_path)

    # Strategy 1: pdfplumber
    tables, full_text, page_count = extract_with_pdfplumber(pdf_path)
    quality = assess_table_quality(tables)
    method = ExtractionMethod.PDFPLUMBER

    warnings = []

    # If quality is poor, try OCR
    if quality < 0.4:
        logger.warning("Low table quality (%.2f) from pdfplumber, trying OCR", quality)
        warnings.append(f"pdfplumber quality low ({quality:.2f}), used OCR fallback")

        ocr_tables, ocr_text, _ = extract_with_ocr(pdf_path)
        ocr_quality = assess_table_quality(ocr_tables)

        if ocr_quality > quality:
            tables = ocr_tables
            full_text = ocr_text if len(ocr_text) > len(full_text) else full_text
            method = ExtractionMethod.OCR
            logger.info("OCR produced better results (%.2f vs %.2f)", ocr_quality, quality)
        else:
            method = ExtractionMethod.HYBRID
            warnings.append("Both methods produced low quality; using pdfplumber results")

    processing_time = time.time() - start_time

    metadata = ExtractionMetadata(
        file_name=pdf_path.name,
        file_hash=file_hash,
        page_count=page_count,
        extraction_method=method,
        processing_time_seconds=round(processing_time, 2),
        warnings=warnings,
    )

    logger.info(
        "Extraction complete: method=%s, tables=%d, time=%.2fs",
        method.value, len(tables), processing_time,
    )
    return tables, full_text, metadata
