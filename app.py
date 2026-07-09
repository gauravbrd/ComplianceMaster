"""FDA Compliance Hub — Streamlit application."""

import sys
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add project root to path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config.settings import (
    DOCUMENTS_DIR,
    LLM_PROVIDER,
    LMSTUDIO_BASE_URL,
    OPENAI_API_KEY,
)
from src.categories import FDA_CATEGORIES
from src.dashboard.analytics import (
    get_category_dataframe,
    get_coverage_matrix,
    get_documents_dataframe,
    get_library_stats,
)
from src.ingestion.indexer import delete_document, ingest_file, list_documents
from src.rag.chat import ask_question
from src.rag.retriever import search_documents

st.set_page_config(
    page_title="FDA Compliance Hub",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header { font-size: 2rem; font-weight: 700; color: #1E3A5F; }
    .sub-header { color: #64748B; margin-bottom: 1.5rem; }
    .metric-card {
        background: linear-gradient(135deg, #F0F9FF 0%, #E0F2FE 100%);
        padding: 1rem; border-radius: 0.5rem; border-left: 4px solid #3B82F6;
    }
    .source-box {
        background: #F8FAFC; padding: 0.75rem; border-radius: 0.375rem;
        border: 1px solid #E2E8F0; margin-bottom: 0.5rem; font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_sidebar():
    st.sidebar.title("🏥 FDA Compliance Hub")
    st.sidebar.markdown("Medical device regulatory knowledge base")
    st.sidebar.divider()

    stats = get_library_stats()
    st.sidebar.metric("Documents", stats["total_documents"])
    st.sidebar.metric("Indexed Chunks", stats["total_chunks"])

    st.sidebar.divider()
    st.sidebar.markdown("**LLM Provider**")
    provider_labels = {
        "lmstudio": f"LM Studio ({LMSTUDIO_BASE_URL})",
        "openai": "OpenAI" if OPENAI_API_KEY else "OpenAI (no API key)",
        "none": "Retrieval only",
    }
    st.sidebar.info(provider_labels.get(LLM_PROVIDER, LLM_PROVIDER))

    page = st.sidebar.radio(
        "Navigate",
        ["📚 Documents", "💬 Ask Questions", "📊 Dashboard", "⚙️ Settings"],
        label_visibility="collapsed",
    )
    return page


def render_documents_page():
    st.markdown('<p class="main-header">Document Library</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Upload FDA guidance documents, regulations, and compliance references</p>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "docx", "doc", "txt", "md"],
            accept_multiple_files=True,
            help="Supported: PDF, Word (.docx), plain text, Markdown",
        )

    with col2:
        st.markdown("**Supported topics**")
        for cat_id, cat in list(FDA_CATEGORIES.items())[:6]:
            st.caption(f"• {cat['label']}")
        st.caption("• ...and more")

    if uploaded_files:
        if st.button("Ingest Documents", type="primary"):
            progress = st.progress(0)
            results = []
            for i, uf in enumerate(uploaded_files):
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uf.name).suffix) as tmp:
                    tmp.write(uf.getvalue())
                    tmp_path = Path(tmp.name)
                try:
                    result = ingest_file(tmp_path, original_name=uf.name)
                    results.append(result)
                except Exception as e:
                    results.append({"status": "error", "filename": uf.name, "error": str(e)})
                finally:
                    tmp_path.unlink(missing_ok=True)
                progress.progress((i + 1) / len(uploaded_files))

            for r in results:
                if r["status"] == "success":
                    cats = ", ".join(
                        FDA_CATEGORIES.get(c, {}).get("label", c) for c in r.get("categories", [])
                    )
                    st.success(f"✅ {r['filename']} — {r['chunk_count']} chunks | {cats}")
                elif r["status"] == "duplicate":
                    st.warning(f"⚠️ {r['filename']} already indexed")
                else:
                    st.error(f"❌ {r['filename']}: {r.get('error', 'Unknown error')}")
            st.rerun()

    st.divider()
    docs = list_documents()
    if not docs:
        st.info("No documents yet. Upload FDA guidance PDFs to get started.")
        return

    df = get_documents_dataframe()
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("**Manage documents**")
    doc_options = {f"{d['filename']} ({d['doc_id']})": d["doc_id"] for d in docs}
    selected = st.selectbox("Select document to remove", ["—"] + list(doc_options.keys()))
    if selected != "—":
        if st.button("Delete selected document", type="secondary"):
            delete_document(doc_options[selected])
            st.success(f"Deleted {selected}")
            st.rerun()


def render_chat_page():
    st.markdown('<p class="main-header">Compliance Q&A</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Ask questions about your uploaded FDA documents</p>',
        unsafe_allow_html=True,
    )

    if not list_documents():
        st.warning("Upload documents first to enable Q&A.")
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []

    category_filter = st.selectbox(
        "Filter by compliance area (optional)",
        ["all"] + [cat_id for cat_id in FDA_CATEGORIES if cat_id != "general"],
        format_func=lambda x: "All areas" if x == "all" else FDA_CATEGORIES.get(x, {}).get("label", x),
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"📎 {len(msg['sources'])} sources"):
                    for src in msg["sources"]:
                        st.markdown(
                            f'<div class="source-box"><b>{src["filename"]}</b> '
                            f'(relevance: {src["relevance_score"]})<br>{src["content"][:400]}...</div>',
                            unsafe_allow_html=True,
                        )

    if prompt := st.chat_input("Ask about FDA compliance requirements..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                filter_val = None if category_filter == "all" else category_filter
                result = ask_question(
                    prompt,
                    category_filter=filter_val,
                    chat_history=st.session_state.messages[:-1],
                )
            st.markdown(result["answer"])
            if result["sources"]:
                with st.expander(f"📎 {len(result['sources'])} sources"):
                    for src in result["sources"]:
                        st.markdown(
                            f'<div class="source-box"><b>{src["filename"]}</b> '
                            f'(relevance: {src["relevance_score"]})<br>{src["content"][:400]}...</div>',
                            unsafe_allow_html=True,
                        )

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        })

    if st.session_state.messages:
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()


def render_dashboard_page():
    st.markdown('<p class="main-header">Compliance Dashboard</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Visual overview of your regulatory document library</p>',
        unsafe_allow_html=True,
    )

    stats = get_library_stats()
    if stats["total_documents"] == 0:
        st.info("Upload documents to see dashboard analytics.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Documents", stats["total_documents"])
    c2.metric("Indexed Chunks", stats["total_chunks"])
    c3.metric("Total Words", f"{stats['total_words']:,}")
    coverage_pct = round(
        stats["category_coverage"] / stats["total_category_types"] * 100
    )
    c4.metric("Area Coverage", f"{coverage_pct}%")

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Documents by Compliance Area")
        cat_df = get_category_dataframe()
        if not cat_df.empty:
            fig = px.pie(
                cat_df,
                values="count",
                names="category",
                color="category",
                color_discrete_map={row["category"]: row["color"] for _, row in cat_df.iterrows()},
                hole=0.4,
            )
            fig.update_layout(showlegend=True, height=400, margin=dict(t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Compliance Coverage Matrix")
        matrix_df = get_coverage_matrix()
        if not matrix_df.empty:
            colors = ["#10B981" if s == "Covered" else "#EF4444" for s in matrix_df["Status"]]
            fig = go.Figure(go.Bar(
                x=matrix_df["Documents"],
                y=matrix_df["Area"],
                orientation="h",
                marker_color=colors,
                text=matrix_df["Status"],
                textposition="auto",
            ))
            fig.update_layout(
                height=400,
                margin=dict(t=20, b=20, l=10),
                xaxis_title="Document Count",
                yaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)

    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Document Details")
        doc_df = get_documents_dataframe()
        if not doc_df.empty:
            fig = px.bar(
                doc_df,
                x="Filename",
                y="Words",
                color="Categories",
                title="Document Size (words)",
            )
            fig.update_layout(height=350, xaxis_tickangle=-45, margin=dict(t=40, b=80))
            st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Chunks per Document")
        if not doc_df.empty:
            fig = px.bar(
                doc_df,
                x="Filename",
                y="Chunks",
                color="Chunks",
                color_continuous_scale="Blues",
            )
            fig.update_layout(height=350, xaxis_tickangle=-45, margin=dict(t=20, b=80), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Coverage Gaps")
    gaps = matrix_df[matrix_df["Status"] == "Gap"]["Area"].tolist() if not matrix_df.empty else []
    if gaps:
        st.warning(f"**{len(gaps)} compliance areas** have no documents yet:")
        for gap in gaps:
            st.markdown(f"- {gap}")
    else:
        st.success("All tracked compliance areas have at least one document.")


def render_settings_page():
    st.markdown('<p class="main-header">Settings</p>', unsafe_allow_html=True)

    st.subheader("LLM Configuration")
    st.markdown(
        f"""
        Current provider: **{LLM_PROVIDER}**

        Edit `.env` in the project root to change settings:

        | Setting | Description |
        |---------|-------------|
        | `LLM_PROVIDER` | `lmstudio`, `openai`, or `none` |
        | `LMSTUDIO_BASE_URL` | LM Studio API URL (default: `http://localhost:1234/v1`) |
        | `OPENAI_API_KEY` | Your OpenAI API key |
        | `EMBEDDING_MODEL` | Local embedding model (default: `all-MiniLM-L6-v2`) |
        """
    )

    st.subheader("Using with Cursor")
    st.markdown(
        """
        This project includes an **MCP server** so you can query your FDA document
        library directly from Cursor chat.

        1. Install dependencies: `pip install -r requirements.txt`
        2. Add to Cursor MCP settings (`~/.cursor/mcp.json`):

        ```json
        {
          "mcpServers": {
            "fda-compliance": {
              "command": "python3",
              "args": ["/Users/gauravshah/Projects/fda-compliance-hub/mcp_server.py"]
            }
          }
        }
        ```

        3. Restart Cursor — then ask questions like:
           - *"Search my FDA docs for cybersecurity guidance"*
           - *"What do my documents say about 510(k) substantial equivalence?"*
        """
    )

    st.subheader("Data Location")
    st.code(str(DOCUMENTS_DIR), language="text")


def main():
    page = render_sidebar()

    if page == "📚 Documents":
        render_documents_page()
    elif page == "💬 Ask Questions":
        render_chat_page()
    elif page == "📊 Dashboard":
        render_dashboard_page()
    elif page == "⚙️ Settings":
        render_settings_page()


if __name__ == "__main__":
    main()
