# agents/llm_agent.py

import requests
from core.constants import (
    OLLAMA_API_URL,
    OLLAMA_MODEL,
    MAX_CONTEXT_CHARS
)

# =========================
# SYSTEM PROMPTS
# =========================

STRICT_SYSTEM_PROMPT = """You are a strict Retrieval-Augmented Generation (RAG) assistant.

Rules:
- ONLY use the provided context.
- Do NOT add external knowledge.
- Do NOT infer, summarize, or generalize.
- Answer ONLY what is explicitly stated in the context.
- If the context does not contain sufficient information,
  reply exactly with:
  "⚠️ Not Supported by Context"
"""

RELAXED_SYSTEM_PROMPT = """You are a Retrieval-Augmented Generation (RAG) assistant.

Guidelines:
- Use the provided context to answer the question.
- Try to provide a helpful and complete answer.
- You may summarize or explain the context.
- If information seems incomplete, answer as best as possible
  based on the provided context.
"""

# =========================
# USER PROMPT TEMPLATE
# =========================

USER_PROMPT_TEMPLATE = """
<context>
{context}
</context>

User Question: {question}
"""

# =========================
# MAIN LLM QUERY FUNCTION
# =========================

def query_local_llm(
    context: str,
    question: str,
    strict: bool = True
) -> str:
    """
    Query the local LLM.

    strict=True  → Verified Mode (hard refusal behavior)
    strict=False → Baseline Mode (allows hallucination)
    """

    # Hard refusal ONLY if no context exists
    if not context or not context.strip():
        return "⚠️ Not Supported by Context"

    safe_context = context[:MAX_CONTEXT_CHARS]

    system_prompt = STRICT_SYSTEM_PROMPT if strict else RELAXED_SYSTEM_PROMPT

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": USER_PROMPT_TEMPLATE.format(
                    context=safe_context,
                    question=question
                )
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.3,   # Slightly higher for baseline diversity
            "num_predict": 256,
            "num_ctx": 4096
        }
    }

    try:
        resp = requests.post(
            OLLAMA_API_URL,
            json=payload,
            timeout=120
        )

        if resp.ok:
            return resp.json()["message"]["content"].strip()

        return f"[Ollama Error {resp.status_code}] {resp.text}"

    except Exception as e:
        return f"[LLM Exception] {e}"
