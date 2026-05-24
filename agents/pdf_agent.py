import os
import uuid
import fitz
import pytesseract
from PIL import Image
from pdf2image import convert_from_path
import docx2txt
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from core.utils import store_documents


def extract_text(file_path: str) -> str:

    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":

        doc = fitz.open(file_path)

        text = "".join(p.get_text() for p in doc)

        if text.strip():
            return text

        images = convert_from_path(file_path)

        return "".join(
            pytesseract.image_to_string(img)
            for img in images
        )

    elif ext in [".jpg", ".jpeg", ".png"]:

        return pytesseract.image_to_string(
            Image.open(file_path)
        )

    elif ext in [".doc", ".docx"]:

        return docx2txt.process(file_path)

    elif ext == ".txt":

        return Path(file_path).read_text(
            encoding="utf-8",
            errors="ignore"
        )

    return ""


def ingest_pdf(file_path: str) -> str:

    text = extract_text(file_path)

    print("\n===== EXTRACTED PDF TEXT =====\n")
    print(text[:1000])
    print("\n==============================\n")

    if not text.strip():
        raise ValueError("No text extracted from file")


    # UPDATED CHUNK SIZE
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_text(text)

    print("\n===== DOCUMENT CHUNKS =====\n")
    print("Number of chunks:", len(chunks))

    if len(chunks) > 0:
        print("\nChunk 1:\n", chunks[0])

    if len(chunks) > 1:
        print("\nChunk 2:\n", chunks[1])

    print("\n===========================\n")


    collection_name = f"pdf_{uuid.uuid4().hex[:8]}"

    store_documents(
        chunks,
        collection_name
    )

    return collection_name