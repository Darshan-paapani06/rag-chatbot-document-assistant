"""Streamlit user interface for the RAG chatbot."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import DOCUMENTS_DIR, ensure_project_directories
from src.rag_pipeline import RAGPipeline


st.set_page_config(
    page_title="AI Chatbot with RAG",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 AI Chatbot with RAG")
st.caption("Ask questions from your own documents with grounded answers and source citations.")

ensure_project_directories()

if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline()
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Document Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, MD, or DOCX files",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        for uploaded_file in uploaded_files:
            output_path = DOCUMENTS_DIR / uploaded_file.name
            output_path.write_bytes(uploaded_file.getbuffer())
        st.success(f"Saved {len(uploaded_files)} file(s).")

    if st.button("Build / Refresh Vector Index", use_container_width=True):
        with st.spinner("Chunking documents and building embeddings..."):
            result = st.session_state.pipeline.ingest_directory(DOCUMENTS_DIR)
        st.success("Knowledge base indexed successfully.")
        st.json(result)

    st.divider()
    st.subheader("Current files")
    files = sorted([p.name for p in DOCUMENTS_DIR.glob("*") if p.is_file()])
    if files:
        for file_name in files:
            st.write(f"• {file_name}")
    else:
        st.info("No files uploaded yet. Sample documents are included in the repository.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                st.json(message["sources"])

question = st.chat_input("Ask a question from your documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant chunks and generating answer..."):
            response = st.session_state.pipeline.ask(question)
        st.markdown(response.answer)
        st.metric("Retrieval confidence", response.confidence)
        with st.expander("Sources used"):
            st.json(response.sources)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.answer,
            "sources": response.sources,
        }
    )
