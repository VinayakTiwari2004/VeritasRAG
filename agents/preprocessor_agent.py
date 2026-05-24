# agents/preprocessor_agent.py

import re
from langchain_core.documents import Document


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<[^>]+>", "", text)
    return text.strip()


def preprocess_documents(docs):
    processed = []

    for i, d in enumerate(docs):
        if isinstance(d, str):
            processed.append(
                Document(
                    page_content=clean_text(d),
                    metadata={"chunk_id": i}
                )
            )
        elif isinstance(d, Document):
            d.page_content = clean_text(d.page_content)
            d.metadata = d.metadata or {}
            d.metadata["chunk_id"] = i
            processed.append(d)

    return processed
