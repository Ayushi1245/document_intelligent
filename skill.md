Description

Use this skill for building, improving, or maintaining intelligent document processing systems especially for invoices, POs, and business documents. Triggers include building document extraction pipeline from scratch, fixing OCR/table extraction issues, PDF table reconstruction, line-item parsing, document matching engine, or creating full document intelligence projects.

Document Intelligence System Skill
This skill provides comprehensive guidance for building a robust end-to-end document intelligence system from scratch, focusing on high-accuracy extraction from PDFs (invoices, purchase orders, receipts, etc.).

Core Objectives
High accuracy table reconstruction and line-item extraction
Reliable numeric parsing (quantity, price, totals)
Duplicate detection and aggregation logic
Cross-document matching (e.g., PO vs Invoice)
Human-in-the-loop review interface
When to Use This Skill
User wants to build a new document processing project
Diagnosing accuracy issues in existing OCR/table pipelines
Implementing or improving PDF extraction workflows
Recommended Tech Stack
PDF: pdfplumber, pypdf, pdf2image
OCR: pytesseract + PaddleOCR (with preprocessing)
Tables: pdfplumber + custom post-processing + OpenCV
Data: Pandas + Pydantic
Backend: FastAPI
Frontend: Streamlit (MVP) or React
Matching: RapidFuzz + rules
Project Structure (Recommended)
/project-root/
├── backend/              # FastAPI app
├── core/                 # Extraction pipeline
│   ├── preprocess.py
│   ├── extractor.py
│   ├── parser.py
│   ├── matcher.py
│   └── utils.py
├── frontend/             # UI
├── tests/                # Test samples + validation
├── samples/              # Problematic PDFs + ground truth
├── models/               # Pydantic schemas
└── requirements.txt
Step-by-Step Implementation Guide
1. Environment Setup
mkdir document-intelligence && cd document-intelligence
python -m venv venv
source venv/bin/activate
pip install pdfplumber pytesseract pdf2image pillow opencv-python pandas pydantic fastapi uvicorn python-multipart rapidfuzz
Install system packages:

apt-get install -y tesseract-ocr poppler-utils
2. Core Extraction Pipeline (core/extractor.py)
Key functions to implement:

preprocess_pdf(pdf_path) → enhanced images
extract_with_pdfplumber(pdf_path)
fallback_ocr_on_image(image)
post_process_table(table_df) → fix merged rows, classify columns
parse_line_items(df) → qty, description, unit_price, total
3. Critical Improvements for Common Issues
Merged rows: Align by x-coordinates of bounding boxes, merge cells with similar vertical position.
Numeric parsing: Use locale-aware parsing, handle different thousand/decimal separators.
Table reconstruction: Use pdfplumber with tuned table_settings + contour detection via OpenCV.
Deduplication: Fuzzy matching on description + amount tolerance.
Validation: Line totals == document total (with tolerance).
4. Matching Engine
Exact match on invoice number + date + vendor
Fuzzy line-item matching (description + quantity + price)
Confidence scoring
5. Testing Framework
Create tests/test_extraction.py with your sample PDFs.

Best Practices
Always work with 300+ DPI images
Implement confidence scores per field
Log intermediate visuals (bounding boxes on rendered pages)
Start rule-based, add VLMs only for hardest cases
Next Actions
Upload sample PDFs to samples/
Run create_project_skeleton() (if available) or ask me to generate files
Begin with extraction pipeline prototype
Proceed iteratively — share progress or specific issues for targeted help.