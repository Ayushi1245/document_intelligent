# 📄 Document Intelligence System

An end-to-end document intelligence pipeline for extracting structured data from invoices, purchase orders, receipts, and business documents with high accuracy.

## ✨ Features

- **Multi-strategy extraction**: pdfplumber (primary) with automatic OCR fallback for scanned documents
- **Intelligent table reconstruction**: Handles merged rows, column classification, and locale-aware numeric parsing
- **Cross-document matching**: Compare invoices against purchase orders with fuzzy line-item matching
- **Human-in-the-loop review**: Approve, reject, or flag extraction results
- **Quality scoring**: Confidence scores at field level and document level
- **Total validation**: Automatic cross-checking of line item totals against document grand total

## 🏗️ Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  Streamlit   │────▶│  FastAPI      │────▶│  Core       │
│  Frontend    │◀────│  Backend      │◀────│  Pipeline   │
└─────────────┘     └──────────────┘     └─────────────┘
                                               │
                                    ┌──────────┼──────────┐
                                    ▼          ▼          ▼
                              pdfplumber    OCR       Matcher
                                         (fallback)  (RapidFuzz)
```

## 📁 Project Structure

```
├── backend/              # FastAPI REST API
│   ├── main.py           # App entry point
│   └── routes/           # API endpoints (upload, extract, match)
├── core/                 # Extraction pipeline
│   ├── preprocess.py     # Image enhancement & table detection
│   ├── extractor.py      # Multi-strategy PDF extraction
│   ├── parser.py         # Line-item parsing & normalization
│   ├── matcher.py        # Cross-document matching engine
│   └── utils.py          # Logging, hashing, text cleanup
├── models/
│   └── schemas.py        # Pydantic v2 data models
├── frontend/
│   └── app.py            # Streamlit dashboard
├── tests/
│   └── test_extraction.py
├── samples/              # Test PDFs & ground truth
├── uploads/              # Uploaded documents (auto-created)
├── outputs/              # Extraction results (auto-created)
└── requirements.txt
```

## 🚀 Quick Start

### Prerequisites

**System dependencies** (macOS):
```bash
brew install tesseract poppler
```

**System dependencies** (Ubuntu/Debian):
```bash
apt-get install -y tesseract-ocr poppler-utils
```

### Installation

```bash
cd document-intelligent
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run the Backend

```bash
uvicorn backend.main:app --reload --port 8000
```

API docs will be at: http://localhost:8000/docs

### Run the Frontend

```bash
streamlit run frontend/app.py
```

Dashboard will be at: http://localhost:8501

### Run Tests

```bash
python -m pytest tests/ -v
```

## 📖 Usage

1. **Upload** a PDF invoice/PO via the sidebar
2. **Extract** — click "Run Extraction" to process the document
3. **Review** — view and edit extracted header fields and line items
4. **Match** — select two extracted documents to compare (Match tab)

## 🔧 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/upload` | Upload a PDF document |
| GET | `/api/documents` | List all documents |
| POST | `/api/extract/{doc_id}` | Run extraction pipeline |
| GET | `/api/results/{doc_id}` | Get extraction results |
| PUT | `/api/results/{doc_id}/review` | Update review status |
| POST | `/api/match` | Match two documents |

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| PDF Processing | pdfplumber, pypdf, pdf2image |
| OCR | pytesseract + OpenCV preprocessing |
| Data Models | Pydantic v2 |
| Backend | FastAPI |
| Frontend | Streamlit |
| Matching | RapidFuzz |
| Testing | pytest |

## 📝 License

MIT
