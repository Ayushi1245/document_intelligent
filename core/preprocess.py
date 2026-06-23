"""
Image preprocessing for OCR and table detection.

Converts PDF pages to high-resolution images and applies
enhancement filters to improve OCR accuracy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from core.utils import logger


def pdf_to_images(pdf_path: str | Path, dpi: int = 300) -> list[Image.Image]:
    """Convert all pages of a PDF to high-resolution PIL Images.

    Args:
        pdf_path: Path to the PDF file.
        dpi: Resolution for rendering (300+ recommended for OCR).

    Returns:
        List of PIL Image objects, one per page.
    """
    from pdf2image import convert_from_path

    pdf_path = Path(pdf_path)
    logger.info("Converting %s to images at %d DPI", pdf_path.name, dpi)

    images = convert_from_path(str(pdf_path), dpi=dpi)
    logger.info("Converted %d pages", len(images))
    return images


def enhance_for_ocr(image: Image.Image) -> Image.Image:
    """Apply image enhancement pipeline to improve OCR accuracy.

    Pipeline:
    1. Convert to grayscale
    2. Apply adaptive thresholding
    3. Denoise with morphological operations
    4. Deskew if rotated

    Args:
        image: Input PIL Image (typically from pdf_to_images).

    Returns:
        Enhanced PIL Image ready for OCR.
    """
    # Convert PIL → OpenCV
    img_array = np.array(image)

    # To grayscale
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array.copy()

    # Adaptive thresholding for varying lighting/backgrounds
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15,
        C=8,
    )

    # Denoise with morphological closing (fills small gaps in text)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Deskew
    cleaned = _deskew(cleaned)

    return Image.fromarray(cleaned)


def _deskew(image: np.ndarray, max_angle: float = 5.0) -> np.ndarray:
    """Correct slight rotation in scanned documents.

    Args:
        image: Grayscale/binary image as numpy array.
        max_angle: Maximum deskew angle to apply (degrees).

    Returns:
        Deskewed image.
    """
    # Find all non-zero points (text pixels)
    coords = np.column_stack(np.where(image < 128))
    if len(coords) < 100:
        return image

    # Get the minimum area rectangle
    angle = cv2.minAreaRect(coords)[-1]

    # Adjust angle
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Only deskew if within reasonable range
    if abs(angle) > max_angle or abs(angle) < 0.1:
        return image

    logger.debug("Deskewing by %.2f degrees", angle)
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image, matrix, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated


def detect_table_regions(
    image: Image.Image,
    min_area_ratio: float = 0.01,
) -> list[tuple[int, int, int, int]]:
    """Detect rectangular table regions in a page image using contour detection.

    Args:
        image: PIL Image of a document page.
        min_area_ratio: Minimum contour area as fraction of image area.

    Returns:
        List of (x0, y0, x1, y1) bounding boxes for detected table regions.
    """
    img_array = np.array(image.convert("L"))
    img_area = img_array.shape[0] * img_array.shape[1]

    # Edge detection
    edges = cv2.Canny(img_array, 50, 150, apertureSize=3)

    # Dilate to connect nearby edges (table borders)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(edges, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    table_boxes = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < img_area * min_area_ratio:
            continue

        # Approximate to polygon
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

        # Tables are roughly rectangular (4-8 vertices after approximation)
        if 4 <= len(approx) <= 8:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h > 0 else 0

            # Filter: tables are wider than tall, or roughly square
            if aspect_ratio > 0.3:
                table_boxes.append((x, y, x + w, y + h))

    # Sort by y-coordinate (top to bottom)
    table_boxes.sort(key=lambda b: b[1])
    logger.info("Detected %d table regions", len(table_boxes))
    return table_boxes
