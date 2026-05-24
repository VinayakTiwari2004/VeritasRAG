import streamlit as st
import asyncio
import sys
import os

from graph_workflow import build_graph


# =========================
# WINDOWS FIX
# =========================
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(
        asyncio.WindowsProactorEventLoopPolicy()
    )


# =========================
# UI CONFIG
# =========================
st.set_page_config(
    page_title="Verification-Aware RAG",
    layout="wide"
)

st.title("📄 Verification-Aware RAG System")
st.caption("PDF & Website Question Answering")


# =========================
# LOAD GRAPH
# =========================
graph = build_graph()


# =========================
# CONTROLS
# =========================
source_type = st.radio(
    "Select Knowledge Source",
    ["PDF", "Website"]
)

run_mode = st.radio(
    "Select Execution Mode",
    ["Baseline RAG", "Verified RAG"]
)

query = st.text_input("Enter your question")


# =========================
# PDF MODE
# =========================
if source_type == "PDF":
    uploaded = st.file_uploader(
        "Upload document",
        type=["pdf", "docx", "doc", "txt"]
    )

    if uploaded and st.button("Ask PDF Agent"):
        os.makedirs("./storage", exist_ok=True)
        file_path = f"./storage/{uploaded.name}"

        with open(file_path, "wb") as f:
            f.write(uploaded.getbuffer())

        state = {
            "query": query,
            "source_type": "pdf",
            "source_input": file_path,
            "run_mode": "baseline"
            if run_mode == "Baseline RAG"
            else "verified"
        }

        with st.spinner("Processing PDF..."):
            result = graph.invoke(state)

        st.subheader("📝 Answer")
        st.write(result["answer"])

        st.subheader("📊 Diagnostics")
        st.json(result["metrics"])


# =========================
# WEBSITE MODE
# =========================
if source_type == "Website":
    url = st.text_input(
        "Enter website URL",
        value="https://docs.streamlit.io/"
    )

    if url and st.button("Ask Website Agent"):
        state = {
            "query": query,
            "source_type": "website",
            "source_input": url,
            "run_mode": "baseline"
            if run_mode == "Baseline RAG"
            else "verified"
        }

        with st.spinner("Crawling website..."):
            result = graph.invoke(state)

        st.subheader("📝 Answer")
        st.write(result["answer"])

        st.subheader("📊 Diagnostics")
        st.json(result["metrics"])
