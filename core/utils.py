"""
Shared utilities for the Document Intelligence System.

Provides logging setup, debug image rendering, document hashing,
and text sanitization helpers.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure structured logging for the extraction pipeline.

    Args:
        level: Logging level (default: INFO).

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger("doc_intelligence")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = setup_logging()


def hash_document(pdf_path: str | Path) -> str:
    """Compute SHA256 hash of a PDF file for deduplication.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Hex-encoded SHA256 hash string.
    """
    sha256 = hashlib.sha256()
    path = Path(pdf_path)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def sanitize_text(text: str) -> str:
    """Normalize and clean extracted text.

    - Normalize Unicode to NFC
    - Replace various dash characters with standard hyphen
    - Collapse multiple whitespace to single space
    - Strip leading/trailing whitespace per line

    Args:
        text: Raw extracted text.

    Returns:
        Cleaned text string.
    """
    if not text:
        return ""

    # Normalize Unicode
    text = unicodedata.normalize("NFC", text)

    # Replace fancy quotes and dashes
    replacements = {
        "\u2018": "'", "\u2019": "'",  # Smart single quotes
        "\u201c": '"', "\u201d": '"',  # Smart double quotes
        "\u2013": "-", "\u2014": "-",  # En/em dash
        "\u00a0": " ",                  # Non-breaking space
        "\u200b": "",                   # Zero-width space
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    # Collapse whitespace within lines
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def save_debug_image(
    image: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    output_path: str | Path,
    color: str = "red",
    width: int = 2,
) -> Path:
    """Render bounding boxes on an image and save for debugging.

    Args:
        image: PIL Image to annotate.
        boxes: List of (x0, y0, x1, y1) bounding boxes.
        output_path: Where to save the annotated image.
        color: Box outline color.
        width: Box outline width in pixels.

    Returns:
        Path to the saved debug image.
    """
    from PIL import ImageDraw

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    debug_img = image.copy()
    draw = ImageDraw.Draw(debug_img)
    for box in boxes:
        draw.rectangle(box, outline=color, width=width)
    debug_img.save(output_path)
    logger.info("Debug image saved to %s", output_path)
    return output_path


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it doesn't exist and return the Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
