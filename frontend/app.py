"""
Document Intelligence System — Streamlit Frontend.

A modern split-pane dashboard for uploading PDFs, viewing extraction
results, editing line items, and matching documents.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# ──────────────────────────── Config ────────────────────────────

st.set_page_config(
    page_title="Document Intelligence",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "http://localhost:8000/api"

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"


# ──────────────────────────── Custom CSS ────────────────────────────

st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #6C63FF 0%, #3B3FD8 50%, #2D2B55 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(108, 99, 255, 0.3);
    }
    .main-header h1 {
        color: white;
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: rgba(255,255,255,0.8);
        margin: 0.3rem 0 0 0;
        font-size: 0.95rem;
    }

    /* Status badges */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .badge-success { background: #10B981; color: white; }
    .badge-warning { background: #F59E0B; color: #1a1a1a; }
    .badge-danger  { background: #EF4444; color: white; }
    .badge-info    { background: #6C63FF; color: white; }
    .badge-pending { background: #6B7280; color: white; }

    /* Confidence meter */
    .confidence-bar {
        height: 6px;
        border-radius: 3px;
        background: #1f2937;
        overflow: hidden;
        margin-top: 4px;
    }
    .confidence-fill {
        height: 100%;
        border-radius: 3px;
        transition: width 0.5s ease;
    }

    /* Card styling */
    .metric-card {
        background: linear-gradient(135deg, #1A1D29 0%, #252836 100%);
        border: 1px solid rgba(108, 99, 255, 0.2);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(108, 99, 255, 0.15);
    }
    .metric-card .value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #6C63FF;
    }
    .metric-card .label {
        font-size: 0.8rem;
        color: #9CA3AF;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.3rem;
    }

    /* Discrepancy cards */
    .discrepancy-critical {
        border-left: 4px solid #EF4444;
        background: rgba(239, 68, 68, 0.08);
        padding: 0.8rem 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.5rem;
    }
    .discrepancy-warning {
        border-left: 4px solid #F59E0B;
        background: rgba(245, 158, 11, 0.08);
        padding: 0.8rem 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.5rem;
    }

    /* Hide Streamlit branding */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    /* Smooth tab transitions */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 20px;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────── Helper Functions ────────────────────────────

def api_call(method: str, endpoint: str, **kwargs):
    """Make an API call with error handling."""
    try:
        resp = getattr(requests, method)(f"{API_BASE}{endpoint}", **kwargs, timeout=120)
        resp.raise_for_status()
        return resp.json()
    except requests.ConnectionError:
        return None
    except requests.HTTPError as e:
        st.error(f"API error: {e.response.text}")
        return None


def confidence_badge(score: float) -> str:
    """Render a confidence score as a colored badge."""
    if score >= 0.9:
        cls = "badge-success"
        label = "HIGH"
    elif score >= 0.7:
        cls = "badge-warning"
        label = "MEDIUM"
    else:
        cls = "badge-danger"
        label = "LOW"
    return f'<span class="badge {cls}">{label} {score:.0%}</span>'


def review_badge(status: str) -> str:
    """Render review status as a badge."""
    cls_map = {
        "pending": "badge-pending",
        "approved": "badge-success",
        "rejected": "badge-danger",
        "needs_review": "badge-warning",
    }
    cls = cls_map.get(status, "badge-info")
    return f'<span class="badge {cls}">{status.upper()}</span>'


def load_local_result(doc_id: str) -> dict | None:
    """Load extraction result from local files (when API is offline)."""
    result_path = OUTPUTS_DIR / f"{doc_id}_result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    return None


def get_local_documents() -> list[dict]:
    """List documents from local filesystem (when API is offline)."""
    docs = []
    if UPLOADS_DIR.exists():
        for meta_file in sorted(UPLOADS_DIR.glob("*_meta.json")):
            try:
                meta = json.loads(meta_file.read_text())
                meta["has_results"] = (OUTPUTS_DIR / f"{meta['doc_id']}_result.json").exists()
                docs.append(meta)
            except (json.JSONDecodeError, KeyError):
                pass
    return docs


# ──────────────────────────── Sidebar ────────────────────────────

with st.sidebar:
    st.markdown("### 📄 Document Intelligence")
    st.caption("Upload, extract, review & match documents")
    st.divider()

    # Check API health
    health = api_call("get", "/health")
    api_online = health is not None

    if api_online:
        st.success("🟢 API Online", icon="✅")
    else:
        st.warning("🔴 API Offline — using local files", icon="⚠️")
        st.caption("Start the API: `uvicorn backend.main:app --reload`")

    st.divider()

    # File uploader
    st.markdown("#### Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"],
        help="Upload invoices, purchase orders, or receipts",
        key="pdf_uploader",
    )

    if uploaded_file:
        if api_online:
            with st.spinner("Uploading..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                result = api_call("post", "/upload", files=files)
                if result:
                    st.success(f"✅ Uploaded: `{result['doc_id']}`")
                    st.session_state["selected_doc"] = result["doc_id"]
                    st.rerun()
        else:
            # Save locally when API is offline
            import uuid
            doc_id = str(uuid.uuid4())[:8]
            safe_name = uploaded_file.name
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            save_path = UPLOADS_DIR / f"{doc_id}_{safe_name}"
            save_path.write_bytes(uploaded_file.getvalue())

            meta = {
                "doc_id": doc_id,
                "file_name": safe_name,
                "file_path": str(save_path),
                "file_size": len(uploaded_file.getvalue()),
                "file_hash": "",
                "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            (UPLOADS_DIR / f"{doc_id}_meta.json").write_text(json.dumps(meta, indent=2))
            st.success(f"✅ Saved locally: `{doc_id}`")
            st.session_state["selected_doc"] = doc_id
            st.rerun()

    st.divider()

    # Document list
    st.markdown("#### Documents")
    if api_online:
        docs = api_call("get", "/documents") or []
    else:
        docs = get_local_documents()

    if not docs:
        st.info("No documents uploaded yet")
    else:
        for doc in docs:
            doc_id = doc["doc_id"] if isinstance(doc, dict) else doc.get("doc_id", "?")
            file_name = doc.get("file_name", "Unknown")
            has_results = doc.get("has_results", False)

            icon = "✅" if has_results else "📄"
            if st.button(f"{icon} {file_name}", key=f"doc_{doc_id}", use_container_width=True):
                st.session_state["selected_doc"] = doc_id
                st.rerun()


# ──────────────────────────── Main Content ────────────────────────────

# Header
st.markdown("""
<div class="main-header">
    <h1>📄 Document Intelligence System</h1>
    <p>Extract, validate, and match data from invoices, purchase orders, and business documents</p>
</div>
""", unsafe_allow_html=True)

# Tabs
tab_extract, tab_match, tab_raw = st.tabs(["🔍 Extract & Review", "🔗 Match Documents", "📝 Raw Text"])

# ──────────── Extract & Review Tab ────────────
with tab_extract:
    selected_doc = st.session_state.get("selected_doc")

    if not selected_doc:
        st.markdown("""
        <div style="text-align: center; padding: 4rem 2rem;">
            <div style="font-size: 4rem; margin-bottom: 1rem;">📤</div>
            <h3 style="color: #9CA3AF;">Upload a Document to Get Started</h3>
            <p style="color: #6B7280;">Use the sidebar to upload a PDF invoice, purchase order, or receipt.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Load or run extraction
        result = None
        if api_online:
            result = api_call("get", f"/results/{selected_doc}")

        if not result:
            result = load_local_result(selected_doc)

        # Show extract button if no results
        if not result:
            st.info(f"📄 Document `{selected_doc}` — no extraction results yet.")
            col_btn, _ = st.columns([1, 3])
            with col_btn:
                if st.button("🚀 Run Extraction", type="primary", use_container_width=True):
                    if api_online:
                        with st.status("Extracting document...", expanded=True) as status:
                            st.write("📖 Reading PDF...")
                            time.sleep(0.3)
                            st.write("🔍 Extracting tables...")
                            result = api_call("post", f"/extract/{selected_doc}")
                            if result:
                                st.write("✅ Parsing line items...")
                                time.sleep(0.2)
                                status.update(label="Extraction complete!", state="complete")
                                st.rerun()
                            else:
                                status.update(label="Extraction failed", state="error")
                    else:
                        # Run extraction locally (import pipeline)
                        with st.status("Extracting (local mode)...", expanded=True) as status:
                            try:
                                sys.path.insert(0, str(BASE_DIR))
                                from core.extractor import extract_document
                                from core.parser import extract_header, extract_totals, parse_line_items

                                # Find PDF path
                                meta_path = UPLOADS_DIR / f"{selected_doc}_meta.json"
                                if meta_path.exists():
                                    meta = json.loads(meta_path.read_text())
                                    pdf_path = Path(meta["file_path"])

                                    st.write("📖 Reading PDF...")
                                    tables, full_text, ext_meta = extract_document(pdf_path)

                                    st.write("🔍 Parsing data...")
                                    header = extract_header(full_text)
                                    all_items = []
                                    for table in tables:
                                        all_items.extend(parse_line_items(table))
                                    for i, item in enumerate(all_items):
                                        item.index = i + 1
                                    totals = extract_totals(full_text)

                                    from models.schemas import ExtractionResult, ReviewStatus
                                    result_obj = ExtractionResult(
                                        doc_id=selected_doc,
                                        header=header,
                                        line_items=all_items,
                                        subtotal=totals.get("subtotal"),
                                        tax_amount=totals.get("tax_amount"),
                                        grand_total=totals.get("grand_total"),
                                        raw_text=full_text[:5000],
                                        metadata=ext_meta,
                                        review_status=ReviewStatus.PENDING,
                                    )

                                    # Save result
                                    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
                                    result_path = OUTPUTS_DIR / f"{selected_doc}_result.json"
                                    result_path.write_text(result_obj.model_dump_json(indent=2))
                                    status.update(label="Extraction complete!", state="complete")
                                    st.rerun()
                            except Exception as e:
                                st.error(f"Local extraction failed: {e}")
                                status.update(label="Failed", state="error")

        if result:
            # ──── Split pane: PDF viewer (left) + Results (right) ────
            left_col, right_col = st.columns([1, 1], gap="large")

            with left_col:
                st.markdown("#### 📄 Document Preview")

                # Load and display PDF
                pdf_path = None
                if UPLOADS_DIR.exists():
                    for f in UPLOADS_DIR.glob(f"{selected_doc}_*.pdf"):
                        pdf_path = f
                        break
                    if not pdf_path:
                        for f in UPLOADS_DIR.glob(f"{selected_doc}_*"):
                            if f.suffix == ".pdf" or not f.suffix.endswith("json"):
                                if not f.name.endswith("_meta.json"):
                                    pdf_path = f
                                    break

                if pdf_path and pdf_path.exists():
                    try:
                        from streamlit_pdf_viewer import pdf_viewer
                        pdf_viewer(str(pdf_path), height=650, width=None)
                    except ImportError:
                        pdf_bytes = pdf_path.read_bytes()
                        st.download_button("📥 Download PDF", pdf_bytes, file_name=pdf_path.name)
                        st.info("Install `streamlit-pdf-viewer` for inline preview.")
                else:
                    st.warning("PDF file not found for preview.")

            with right_col:
                st.markdown("#### 📊 Extraction Results")

                # Metrics row
                header_data = result.get("header", {})
                items = result.get("line_items", [])
                metadata = result.get("metadata", {})

                mc1, mc2, mc3, mc4 = st.columns(4)
                with mc1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="value">{len(items)}</div>
                        <div class="label">Line Items</div>
                    </div>
                    """, unsafe_allow_html=True)
                with mc2:
                    grand_total = result.get("grand_total")
                    currency = header_data.get("currency", "USD")
                    total_display = f"{currency} {grand_total:,.2f}" if grand_total else "—"
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="value" style="font-size:1.3rem">{total_display}</div>
                        <div class="label">Grand Total</div>
                    </div>
                    """, unsafe_allow_html=True)
                with mc3:
                    method = metadata.get("extraction_method", "unknown")
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="value" style="font-size:1.2rem">{method.upper()}</div>
                        <div class="label">Method</div>
                    </div>
                    """, unsafe_allow_html=True)
                with mc4:
                    proc_time = metadata.get("processing_time_seconds", 0)
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="value">{proc_time:.1f}s</div>
                        <div class="label">Process Time</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # Header fields
                with st.expander("📋 Document Header", expanded=True):
                    hc1, hc2 = st.columns(2)
                    with hc1:
                        st.text_input("Document Type", value=header_data.get("document_type", ""), key="hdr_type")
                        st.text_input("Document #", value=header_data.get("document_number", ""), key="hdr_num")
                        st.text_input("Date", value=header_data.get("date", ""), key="hdr_date")
                        st.text_input("Currency", value=header_data.get("currency", "USD"), key="hdr_currency")
                    with hc2:
                        st.text_input("Vendor", value=header_data.get("vendor_name", ""), key="hdr_vendor")
                        st.text_input("Buyer", value=header_data.get("buyer_name", ""), key="hdr_buyer")
                        st.text_input("PO Reference", value=header_data.get("po_reference", ""), key="hdr_po")
                        conf = header_data.get("confidence", 1.0)
                        st.markdown(f"**Confidence:** {confidence_badge(conf)}", unsafe_allow_html=True)

                # Line items table
                with st.expander("📦 Line Items", expanded=True):
                    if items:
                        # Build editable DataFrame
                        rows = []
                        for item in items:
                            rows.append({
                                "#": item.get("index", 0),
                                "Description": item.get("description", ""),
                                "Qty": item.get("quantity"),
                                "Unit Price": item.get("unit_price"),
                                "Total": item.get("total"),
                                "Confidence": item.get("confidence", 1.0),
                            })

                        df = pd.DataFrame(rows)
                        edited_df = st.data_editor(
                            df,
                            use_container_width=True,
                            num_rows="dynamic",
                            column_config={
                                "#": st.column_config.NumberColumn(width="small"),
                                "Description": st.column_config.TextColumn(width="large"),
                                "Qty": st.column_config.NumberColumn(format="%.2f"),
                                "Unit Price": st.column_config.NumberColumn(format="%.2f"),
                                "Total": st.column_config.NumberColumn(format="%.2f"),
                                "Confidence": st.column_config.ProgressColumn(
                                    min_value=0, max_value=1, format="%.0%%"
                                ),
                            },
                            key="line_items_editor",
                        )

                        # Totals validation
                        items_sum = sum(item.get("total", 0) or 0 for item in items)
                        validation_ok = result.get("total_validation_ok", True)

                        if validation_ok:
                            st.success(f"✅ Line items total: **{items_sum:,.2f}** — matches grand total")
                        else:
                            grand = result.get("grand_total", 0) or 0
                            st.warning(
                                f"⚠️ Mismatch: items sum = **{items_sum:,.2f}** "
                                f"vs grand total = **{grand:,.2f}** "
                                f"(diff: {abs(items_sum - grand):,.2f})"
                            )
                    else:
                        st.info("No line items extracted.")

                # Warnings
                warnings = metadata.get("warnings", [])
                if warnings:
                    with st.expander("⚠️ Warnings", expanded=False):
                        for w in warnings:
                            st.warning(w)

                # Review actions
                st.divider()
                review_status = result.get("review_status", "pending")
                st.markdown(f"**Review Status:** {review_badge(review_status)}", unsafe_allow_html=True)

                rc1, rc2, rc3 = st.columns(3)
                with rc1:
                    if st.button("✅ Approve", type="primary", use_container_width=True):
                        if api_online:
                            api_call("put", f"/results/{selected_doc}/review",
                                     json={"status": "approved"})
                        st.success("Approved!")
                        st.rerun()
                with rc2:
                    if st.button("🔍 Needs Review", use_container_width=True):
                        if api_online:
                            api_call("put", f"/results/{selected_doc}/review",
                                     json={"status": "needs_review"})
                        st.info("Flagged for review")
                        st.rerun()
                with rc3:
                    if st.button("❌ Reject", use_container_width=True):
                        if api_online:
                            api_call("put", f"/results/{selected_doc}/review",
                                     json={"status": "rejected"})
                        st.error("Rejected")
                        st.rerun()


# ──────────── Match Documents Tab ────────────
with tab_match:
    st.markdown("#### 🔗 Cross-Document Matching")
    st.caption("Compare an invoice against a purchase order to identify discrepancies.")

    if api_online:
        docs = api_call("get", "/documents") or []
    else:
        docs = get_local_documents()

    docs_with_results = [d for d in docs if d.get("has_results")]

    if len(docs_with_results) < 2:
        st.info("💡 Upload and extract at least **2 documents** to use matching.")
    else:
        mc1, mc2 = st.columns(2)
        doc_options = {d["doc_id"]: f"{d['file_name']} ({d['doc_id']})" for d in docs_with_results}

        with mc1:
            source_id = st.selectbox("📄 Source Document (e.g., Invoice)", options=list(doc_options.keys()),
                                     format_func=lambda x: doc_options[x], key="match_source")
        with mc2:
            target_id = st.selectbox("📄 Target Document (e.g., PO)", options=list(doc_options.keys()),
                                     format_func=lambda x: doc_options[x], key="match_target")

        if source_id == target_id:
            st.warning("Select two different documents to match.")
        else:
            if st.button("🔍 Run Match", type="primary"):
                with st.spinner("Matching documents..."):
                    if api_online:
                        match_result = api_call("post", "/match", json={
                            "source_doc_id": source_id,
                            "target_doc_id": target_id,
                        })
                    else:
                        # Local matching
                        try:
                            sys.path.insert(0, str(BASE_DIR))
                            from core.matcher import match_documents as do_match
                            from models.schemas import ExtractionResult as ER

                            src_data = load_local_result(source_id)
                            tgt_data = load_local_result(target_id)
                            if src_data and tgt_data:
                                src = ER(**src_data)
                                tgt = ER(**tgt_data)
                                mr = do_match(src, tgt)
                                match_result = json.loads(mr.model_dump_json())
                            else:
                                match_result = None
                                st.error("Could not load results for one or both documents.")
                        except Exception as e:
                            match_result = None
                            st.error(f"Matching error: {e}")

                    if match_result:
                        st.session_state["match_result"] = match_result

            # Display match results
            match_result = st.session_state.get("match_result")
            if match_result:
                score = match_result.get("overall_match_score", 0)
                matched = match_result.get("matched_items", [])
                unmatched_src = match_result.get("unmatched_source_items", [])
                unmatched_tgt = match_result.get("unmatched_target_items", [])
                discrepancies = match_result.get("discrepancies", [])

                # Score display
                st.markdown("<br>", unsafe_allow_html=True)
                sc1, sc2, sc3, sc4 = st.columns(4)
                with sc1:
                    color = "#10B981" if score >= 0.8 else "#F59E0B" if score >= 0.5 else "#EF4444"
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="value" style="color:{color}">{score:.0%}</div>
                        <div class="label">Match Score</div>
                    </div>
                    """, unsafe_allow_html=True)
                with sc2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="value">{len(matched)}</div>
                        <div class="label">Matched Items</div>
                    </div>
                    """, unsafe_allow_html=True)
                with sc3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="value">{len(unmatched_src) + len(unmatched_tgt)}</div>
                        <div class="label">Unmatched</div>
                    </div>
                    """, unsafe_allow_html=True)
                with sc4:
                    critical_count = sum(1 for d in discrepancies if d.get("severity") == "critical")
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="value" style="color:#EF4444">{critical_count}</div>
                        <div class="label">Critical Issues</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # Discrepancies
                if discrepancies:
                    st.markdown("##### ⚠️ Discrepancies")
                    for d in discrepancies:
                        severity = d.get("severity", "info")
                        cls = "discrepancy-critical" if severity == "critical" else "discrepancy-warning"
                        st.markdown(f"""
                        <div class="{cls}">
                            <strong>{d.get('field', '')}</strong>: {d.get('message', '')}
                            <br><small>Source: <code>{d.get('source_value', '')}</code> → Target: <code>{d.get('target_value', '')}</code></small>
                        </div>
                        """, unsafe_allow_html=True)

                # Matched items detail
                if matched:
                    with st.expander("📋 Matched Line Items", expanded=False):
                        for m in matched:
                            src_item = m.get("source_item", {})
                            tgt_item = m.get("target_item", {})
                            sim = m.get("description_similarity", 0)
                            st.markdown(f"""
                            **{src_item.get('description', '?')[:60]}** ↔ **{tgt_item.get('description', '?')[:60]}**
                            — Similarity: `{sim:.0f}%`
                            | Qty: {'✅' if m.get('quantity_match') else '❌'}
                            | Price: {'✅' if m.get('price_match') else '❌'}
                            | Total: {'✅' if m.get('total_match') else '❌'}
                            """)
                            st.divider()


# ──────────── Raw Text Tab ────────────
with tab_raw:
    st.markdown("#### 📝 Raw Extracted Text")
    selected_doc = st.session_state.get("selected_doc")

    if selected_doc:
        result = None
        if api_online:
            result = api_call("get", f"/results/{selected_doc}")
        if not result:
            result = load_local_result(selected_doc)

        if result:
            raw_text = result.get("raw_text", "")
            if raw_text:
                st.code(raw_text, language="text")

                st.download_button(
                    "📥 Download Text",
                    raw_text,
                    file_name=f"{selected_doc}_text.txt",
                    mime="text/plain",
                )

                # Also show full JSON
                with st.expander("📋 Full JSON Result"):
                    st.json(result)
            else:
                st.info("No text extracted yet.")
        else:
            st.info("Run extraction first to see raw text.")
    else:
        st.info("Select a document from the sidebar.")
