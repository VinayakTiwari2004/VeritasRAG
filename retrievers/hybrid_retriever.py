# retrievers/hybrid_retriever.py

import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document


class HybridRetriever:
    def __init__(self, collection, documents):
        self.collection = collection
        self.documents = documents or []

        if self.documents:
            corpus = [doc.page_content.split() for doc in self.documents]
            self.bm25 = BM25Okapi(corpus)
        else:
            self.bm25 = None

        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    def normalize_query(self, query: str) -> str:
        print("\n===== QUERY PROCESSING =====\n")
        print("Original Query:", query)
        
        normalized = query.lower().strip()
        normalized = re.sub(r"[^\w\s]", "", normalized)
        
        print("Normalized Query:", normalized)
        print("\n============================\n")
        return normalized

    def retrieve(self, query: str, top_k: int = 3):
        query = self.normalize_query(query)
        candidates = []

        # Dense retrieval
        try:
            dense = self.collection.query(
                query_texts=[query],
                n_results=top_k * 2
            )
            for doc, meta in zip(
                dense["documents"][0],
                dense["metadatas"][0]
            ):
                candidates.append(
                    Document(page_content=doc, metadata=meta)
                )
        except Exception as e:
            print("[Dense error]", e)

        # Sparse BM25
        if self.bm25:
            scores = self.bm25.get_scores(query.split())
            idxs = np.argsort(scores)[::-1][:top_k * 2]
            for i in idxs:
                if i < len(self.documents):
                    candidates.append(self.documents[i])

        # Deduplicate
        unique = {}
        for d in candidates:
            unique[d.page_content] = d

        candidates = list(unique.values())

        # Re-rank
        if candidates:
            pairs = [(query, d.page_content) for d in candidates]
            scores = self.reranker.predict(pairs)
            ranked = sorted(
                zip(candidates, scores),
                key=lambda x: x[1],
                reverse=True
            )
            return [d for d, _ in ranked[:top_k]]

        return []
