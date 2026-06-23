"""
Cross-document matching engine.

Matches invoices against purchase orders using exact header matching
and fuzzy line-item comparison via RapidFuzz.
"""

from __future__ import annotations

from datetime import datetime

from rapidfuzz import fuzz

from core.utils import logger
from models.schemas import (
    Discrepancy,
    ExtractionResult,
    LineItem,
    MatchedLineItem,
    MatchResult,
)


def match_documents(
    source: ExtractionResult,
    target: ExtractionResult,
    description_threshold: float = 70.0,
    amount_tolerance: float = 0.02,
) -> MatchResult:
    """Match two documents (e.g., Invoice vs PO) and identify discrepancies.

    Matching stages:
    1. Header matching (document numbers, dates, vendor)
    2. Line-item matching via fuzzy description + amount comparison
    3. Aggregate confidence scoring

    Args:
        source: First document (e.g., Invoice).
        target: Second document (e.g., Purchase Order).
        description_threshold: Minimum RapidFuzz score for description match.
        amount_tolerance: Acceptable difference for price/quantity matching.

    Returns:
        MatchResult with matched items, unmatched items, and discrepancies.
    """
    logger.info(
        "Matching documents: %s vs %s",
        source.doc_id, target.doc_id,
    )

    discrepancies: list[Discrepancy] = []

    # Stage 1: Header matching
    header_match = _match_headers(source, target, discrepancies)

    # Stage 2: Line-item matching
    matched_items, unmatched_source, unmatched_target = _match_line_items(
        source.line_items,
        target.line_items,
        description_threshold,
        amount_tolerance,
        discrepancies,
    )

    # Stage 3: Calculate overall match score
    overall_score = _calculate_match_score(
        header_match,
        matched_items,
        source.line_items,
        target.line_items,
        discrepancies,
    )

    result = MatchResult(
        source_doc_id=source.doc_id,
        target_doc_id=target.doc_id,
        overall_match_score=round(overall_score, 3),
        header_match=header_match,
        matched_items=matched_items,
        unmatched_source_items=unmatched_source,
        unmatched_target_items=unmatched_target,
        discrepancies=discrepancies,
        matched_at=datetime.now(),
    )

    logger.info(
        "Match complete: score=%.2f, matched=%d, unmatched_src=%d, unmatched_tgt=%d, discrepancies=%d",
        overall_score, len(matched_items),
        len(unmatched_source), len(unmatched_target),
        len(discrepancies),
    )
    return result


def _match_headers(
    source: ExtractionResult,
    target: ExtractionResult,
    discrepancies: list[Discrepancy],
) -> bool:
    """Compare document headers for basic matching.

    Args:
        source: Source extraction result.
        target: Target extraction result.
        discrepancies: List to append discrepancies to.

    Returns:
        True if headers are a reasonable match.
    """
    sh = source.header
    th = target.header
    match_points = 0
    total_points = 0

    # Compare document numbers (if PO reference on invoice matches PO number)
    if sh.po_reference and th.document_number:
        total_points += 1
        if sh.po_reference.strip().lower() == th.document_number.strip().lower():
            match_points += 1
        else:
            discrepancies.append(Discrepancy(
                field="po_reference",
                source_value=sh.po_reference or "",
                target_value=th.document_number or "",
                severity="warning",
                message="PO reference on invoice doesn't match PO number",
            ))

    # Compare vendor names
    if sh.vendor_name and th.vendor_name:
        total_points += 1
        vendor_similarity = fuzz.token_sort_ratio(sh.vendor_name, th.vendor_name)
        if vendor_similarity >= 80:
            match_points += 1
        else:
            discrepancies.append(Discrepancy(
                field="vendor_name",
                source_value=sh.vendor_name,
                target_value=th.vendor_name,
                severity="warning",
                message=f"Vendor name similarity: {vendor_similarity:.0f}%",
            ))

    # Compare dates
    if sh.date and th.date:
        total_points += 1
        if sh.date.strip() == th.date.strip():
            match_points += 1

    # Compare currency
    if sh.currency and th.currency:
        total_points += 1
        if sh.currency == th.currency:
            match_points += 1
        else:
            discrepancies.append(Discrepancy(
                field="currency",
                source_value=sh.currency,
                target_value=th.currency,
                severity="critical",
                message="Currency mismatch between documents",
            ))

    header_match = match_points >= (total_points * 0.5) if total_points > 0 else False
    logger.debug("Header match: %s (%d/%d points)", header_match, match_points, total_points)
    return header_match


def _match_line_items(
    source_items: list[LineItem],
    target_items: list[LineItem],
    description_threshold: float,
    amount_tolerance: float,
    discrepancies: list[Discrepancy],
) -> tuple[list[MatchedLineItem], list[LineItem], list[LineItem]]:
    """Match line items between two documents using fuzzy matching.

    Uses a greedy best-match approach:
    1. Build similarity matrix for all description pairs
    2. Greedily assign best matches above threshold

    Args:
        source_items: Line items from source document.
        target_items: Line items from target document.
        description_threshold: Minimum fuzzy score for description match.
        amount_tolerance: Acceptable numeric difference.
        discrepancies: List to append discrepancies to.

    Returns:
        Tuple of (matched_pairs, unmatched_source, unmatched_target).
    """
    matched: list[MatchedLineItem] = []
    used_source: set[int] = set()
    used_target: set[int] = set()

    # Build similarity matrix
    similarity_matrix: list[tuple[float, int, int]] = []
    for si, src_item in enumerate(source_items):
        for ti, tgt_item in enumerate(target_items):
            sim = fuzz.token_sort_ratio(src_item.description, tgt_item.description)
            if sim >= description_threshold:
                similarity_matrix.append((sim, si, ti))

    # Sort by similarity (descending) for greedy matching
    similarity_matrix.sort(key=lambda x: x[0], reverse=True)

    for sim, si, ti in similarity_matrix:
        if si in used_source or ti in used_target:
            continue

        src_item = source_items[si]
        tgt_item = target_items[ti]

        # Compare quantities
        qty_match = True
        if src_item.quantity is not None and tgt_item.quantity is not None:
            if abs(src_item.quantity - tgt_item.quantity) > amount_tolerance:
                qty_match = False
                discrepancies.append(Discrepancy(
                    field=f"line_item_{src_item.index}_quantity",
                    source_value=str(src_item.quantity),
                    target_value=str(tgt_item.quantity),
                    severity="warning",
                    message=f"Quantity mismatch for: {src_item.description[:50]}",
                ))

        # Compare unit prices
        price_match = True
        if src_item.unit_price is not None and tgt_item.unit_price is not None:
            if abs(src_item.unit_price - tgt_item.unit_price) > amount_tolerance:
                price_match = False
                discrepancies.append(Discrepancy(
                    field=f"line_item_{src_item.index}_unit_price",
                    source_value=str(src_item.unit_price),
                    target_value=str(tgt_item.unit_price),
                    severity="critical",
                    message=f"Price mismatch for: {src_item.description[:50]}",
                ))

        # Compare totals
        total_match = True
        if src_item.total is not None and tgt_item.total is not None:
            if abs(src_item.total - tgt_item.total) > amount_tolerance:
                total_match = False
                discrepancies.append(Discrepancy(
                    field=f"line_item_{src_item.index}_total",
                    source_value=str(src_item.total),
                    target_value=str(tgt_item.total),
                    severity="critical",
                    message=f"Total mismatch for: {src_item.description[:50]}",
                ))

        matched.append(MatchedLineItem(
            source_item=src_item,
            target_item=tgt_item,
            description_similarity=sim,
            quantity_match=qty_match,
            price_match=price_match,
            total_match=total_match,
        ))

        used_source.add(si)
        used_target.add(ti)

    # Collect unmatched items
    unmatched_source = [item for i, item in enumerate(source_items) if i not in used_source]
    unmatched_target = [item for i, item in enumerate(target_items) if i not in used_target]

    # Add discrepancies for unmatched items
    for item in unmatched_source:
        discrepancies.append(Discrepancy(
            field="unmatched_source_item",
            source_value=item.description[:80],
            target_value="(no match)",
            severity="warning",
            message=f"Source line item not found in target: {item.description[:50]}",
        ))

    for item in unmatched_target:
        discrepancies.append(Discrepancy(
            field="unmatched_target_item",
            source_value="(no match)",
            target_value=item.description[:80],
            severity="warning",
            message=f"Target line item not found in source: {item.description[:50]}",
        ))

    return matched, unmatched_source, unmatched_target


def _calculate_match_score(
    header_match: bool,
    matched_items: list[MatchedLineItem],
    source_items: list[LineItem],
    target_items: list[LineItem],
    discrepancies: list[Discrepancy],
) -> float:
    """Calculate an overall match confidence score.

    Components:
    - Header match (20% weight)
    - Item coverage (40% weight)
    - Field accuracy of matched items (40% weight)

    Returns:
        Score between 0.0 and 1.0.
    """
    # Header score
    header_score = 1.0 if header_match else 0.3

    # Coverage score
    total_items = max(len(source_items), len(target_items), 1)
    coverage = len(matched_items) / total_items

    # Field accuracy of matched items
    if matched_items:
        field_scores = []
        for match in matched_items:
            item_score = (
                (1.0 if match.quantity_match else 0.0)
                + (1.0 if match.price_match else 0.0)
                + (1.0 if match.total_match else 0.0)
                + (match.description_similarity / 100.0)
            ) / 4.0
            field_scores.append(item_score)
        accuracy = sum(field_scores) / len(field_scores)
    else:
        accuracy = 0.0

    # Penalty for critical discrepancies
    critical_count = sum(1 for d in discrepancies if d.severity == "critical")
    penalty = min(critical_count * 0.1, 0.3)

    overall = (header_score * 0.2) + (coverage * 0.4) + (accuracy * 0.4) - penalty
    return max(0.0, min(1.0, overall))


def find_discrepancies(matched_items: list[MatchedLineItem]) -> list[Discrepancy]:
    """Extract all discrepancies from matched line item pairs.

    Convenience function for reporting.

    Args:
        matched_items: List of matched line item pairs.

    Returns:
        List of discrepancies found.
    """
    discrepancies: list[Discrepancy] = []
    for match in matched_items:
        src = match.source_item
        tgt = match.target_item

        if not match.quantity_match:
            discrepancies.append(Discrepancy(
                field="quantity",
                source_value=str(src.quantity),
                target_value=str(tgt.quantity),
                severity="warning",
                message=f"Qty diff for '{src.description[:40]}'",
            ))
        if not match.price_match:
            discrepancies.append(Discrepancy(
                field="unit_price",
                source_value=str(src.unit_price),
                target_value=str(tgt.unit_price),
                severity="critical",
                message=f"Price diff for '{src.description[:40]}'",
            ))
        if not match.total_match:
            discrepancies.append(Discrepancy(
                field="total",
                source_value=str(src.total),
                target_value=str(tgt.total),
                severity="critical",
                message=f"Total diff for '{src.description[:40]}'",
            ))

    return discrepancies
