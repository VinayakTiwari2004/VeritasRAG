import re
from typing import List, Union, Dict
from sentence_transformers import SentenceTransformer, util

# =========================
# EMBEDDING MODEL
# =========================
EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")


# =========================
# UTILS
# =========================
def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    sentences = re.split(r"[.?!]", text)
    return [s.strip() for s in sentences if s.strip()]


# =========================
# CLAIM VERIFICATION (FIXED)
# =========================
def verify_claims(
    answer: str,
    contexts: List[Union[str, Dict]],
    threshold: float = 0.45,   # 🔥 UPDATED DEFAULT
):

    if answer.strip() == "⚠️ Not Supported by Context":
        return 0, 0, answer

    if not answer or not answer.strip() or not contexts:
        return 0, 0, answer

    context_chunks = []
    for c in contexts:
        if isinstance(c, dict):
            context_chunks.append(clean_text(c.get("page_content", "")))
        else:
            context_chunks.append(clean_text(str(c)))

    # 🔥 FIX 1: REMOVE SHORT SENTENCES
    sentences = [s for s in split_sentences(answer) if len(s.split()) > 5]

    total_claims = len(sentences)

    if total_claims == 0:
        return 0, 0, answer

    unsupported = 0
    annotated = []

    for sent in sentences:
        sent_emb = EMBEDDER.encode(sent, convert_to_tensor=True)

        scores = []
        for chunk in context_chunks:
            if not chunk:
                continue
            chunk_emb = EMBEDDER.encode(chunk, convert_to_tensor=True)
            scores.append(util.cos_sim(sent_emb, chunk_emb).item())

        # 🔥 FIX 2: USE AVERAGE INSTEAD OF MAX
        score = sum(scores) / len(scores) if scores else 0.0

        if score >= threshold:
            annotated.append(sent)
        else:
            unsupported += 1
            annotated.append(f"⚠️ [Unsupported] {sent}")

    print("\n===== CLAIM VERIFICATION OUTPUT =====\n")
    print(". ".join(annotated))
    print("\n=====================================\n")

    return unsupported, total_claims, ". ".join(annotated)


# =========================
# CONTEXT PRECISION
# =========================
def compute_context_precision(answer: str, contexts, threshold: float = 0.6):

    if not contexts or not answer.strip():
        return 0.0

    answer_emb = EMBEDDER.encode(answer, convert_to_tensor=True)

    relevant = 0
    total = len(contexts)

    for c in contexts:
        chunk = c.get("page_content", "") if isinstance(c, dict) else str(c)

        if not chunk:
            continue

        chunk_emb = EMBEDDER.encode(chunk, convert_to_tensor=True)
        score = util.cos_sim(answer_emb, chunk_emb).item()

        if score >= threshold:
            relevant += 1

    return round(relevant / total, 3)


# =========================
# ANSWER RELEVANCE
# =========================
def compute_answer_relevance(question: str, answer: str):

    if not answer or answer.strip() == "⚠️ Not Supported by Context":
        return 0.0

    q_emb = EMBEDDER.encode(question, convert_to_tensor=True)
    a_emb = EMBEDDER.encode(answer, convert_to_tensor=True)

    score = util.cos_sim(q_emb, a_emb).item()

    return round(score, 3)


# =========================
# AUTO EVAL
# =========================
def auto_eval(
    unsupported_claims: int,
    total_claims: int,
    refused: bool,
    context_precision: float = 0.0,
    answer_relevance: float = 0.0,
):

    if refused or total_claims == 0:
        return {
            "unsupported_claims": 0,
            "total_claims": 0,
            "unsupported_claim_ratio": 0.0,
            "context_precision": 0.0,
            "answer_relevance": 0.0,
            "answer_refused": True,
        }

    return {
        "unsupported_claims": unsupported_claims,
        "total_claims": total_claims,
        "unsupported_claim_ratio": round(unsupported_claims / total_claims, 3),
        "context_precision": context_precision,
        "answer_relevance": answer_relevance,
        "answer_refused": False,
    }