# core/utils.py
import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import uuid
from chromadb import PersistentClient
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_core.documents import Document

from core.constants import (
    CHROMA_PATH,
    EMBEDDING_MODEL,
    UNIVERSAL_COLLECTION
)
from agents.preprocessor_agent import preprocess_documents
from retrievers.hybrid_retriever import HybridRetriever


# =========================
# Chroma Setup
# =========================

# NOTE:
# UNIVERSAL_COLLECTION is retained for legacy / early experiments.
# In this project, all documents are stored in source-specific
# collections (PDF- or URL-specific) to avoid context leakage.
chroma_client = PersistentClient(path=CHROMA_PATH)

embedding_func = SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_MODEL
)


def get_or_create_collection(name: str = UNIVERSAL_COLLECTION):
    """
    Get or create a ChromaDB collection.

    NOTE:
    Although a default UNIVERSAL_COLLECTION exists,
    the current system explicitly passes collection names
    to ensure isolation between experiments.
    """
    return chroma_client.get_or_create_collection(
        name=name,
        embedding_function=embedding_func
    )


# =========================
# Store Documents
# =========================
def store_documents(docs, collection_name: str, metadatas=None):
    """
    Store cleaned documents into a specified ChromaDB collection.

    Design choice:
    - Each data source (PDF / Website) uses its own collection
    - Prevents cross-document contamination
    - Ensures experimental reproducibility
    """

    collection = get_or_create_collection(collection_name)

    if isinstance(docs, list) and docs and isinstance(docs[0], str):
        docs = [Document(page_content=d, metadata={}) for d in docs]

    cleaned_docs = preprocess_documents(docs)

    for i, doc in enumerate(cleaned_docs):

        meta = doc.metadata or {}

        if metadatas and i < len(metadatas):
            meta.update(metadatas[i])

        collection.add(
            documents=[doc.page_content],
            metadatas=[meta],
            ids=[f"{collection_name}_{uuid.uuid4()}"]
        )

    return collection


# =========================
# Retrieve Context
# =========================
def retrieve_context(query: str, collection_name: str, top_k: int = 3):
    """
    Retrieve top-k relevant chunks using hybrid retrieval
    (dense + sparse + cross-encoder reranking).

    The retrieval is strictly scoped to the provided collection,
    ensuring no leakage from unrelated sources.
    """

    collection = get_or_create_collection(collection_name)

    existing = collection.get(include=["documents", "metadatas"])

    docs = []

    if existing and existing.get("documents"):
        for text, meta in zip(existing["documents"], existing["metadatas"]):
            docs.append(
                Document(
                    page_content=text,
                    metadata=meta or {}
                )
            )

    if not docs:
        return "", []

    # =========================
    # Hybrid Retrieval
    # =========================
    retriever = HybridRetriever(collection, docs)
    results = retriever.retrieve(query, top_k=top_k)

    combined_parts = []
    ret_docs = []

    for d in results:

        text = d.page_content[:1200]
        meta = d.metadata or {}

        source = meta.get("source", meta.get("filename", "unknown"))

        header = (
            f"[source:{source} "
            f"chunk:{meta.get('chunk_id','?')}] "
        )

        combined_parts.append(header + text)

        ret_docs.append({
            "page_content": d.page_content,
            "metadata": meta
        })


    # =========================
    # TEMP DEBUG OUTPUT
    # =========================
    print("\n===== HYBRID RETRIEVAL RESULTS =====\n")

    print("User Query:")
    print(query)

    print("\nRetrieved Context Chunks:\n")

    if combined_parts:
        print("\n\n".join(combined_parts))
    else:
        print("No relevant chunks retrieved.")

    print("\n=====================================\n")


    # =========================
    # Return Context
    # =========================
    return "\n\n".join(combined_parts), ret_docs