# core/constants.py

# =========================
# VECTOR DB CONFIG
# =========================
CHROMA_PATH = "./storage/chroma_storage"
UNIVERSAL_COLLECTION = "universal_kb"

# Embedding model
EMBEDDING_MODEL = "BAAI/bge-large-en"

# =========================
# OLLAMA CONFIG
# =========================
OLLAMA_API_URL = "http://localhost:11434/api/chat"

# Choose a stable local model
# (granite / llama / mistral – whichever you already pulled)
OLLAMA_MODEL = "granite3.1-moe"

# =========================
# RAG SAFETY
# =========================
MAX_CONTEXT_CHARS = 3000
