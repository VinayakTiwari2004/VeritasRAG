import sys
import os
import asyncio
from textwrap import fill

# =========================
# WINDOWS EVENT LOOP FIX
# =========================
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(
        asyncio.WindowsProactorEventLoopPolicy()
    )

# =========================
# PROJECT ROOT FIX
# =========================
sys.path.append(os.path.abspath("."))

# =========================
# IMPORTS
# =========================
from agents.website_agent import WebsiteAgent
from agents.llm_agent import query_local_llm
from agents.evaluator_agent import verify_claims, auto_eval
from core.utils import retrieve_context

# =========================
# CONFIG
# =========================
URL = "https://docs.streamlit.io/"
TOP_K = 3
SIM_THRESHOLD = 0.75
LINE_WIDTH = 70

# =========================
# TEST QUESTIONS
# =========================
TEST_QUESTIONS = [
    # -------- Category A: Definitions --------
    ("A1", "According to the documentation, define Streamlit in one sentence."),
    ("A1", "What is Streamlit?"),

    # -------- Category A: Usage --------
    ("A2", "What is Streamlit used for?"),
    ("A2", "Who is Streamlit designed for?"),

    # -------- Category A: Explicit how-to --------
    ("A3", "How do you create a basic Streamlit app?"),
    ("A3", "How do you run a Streamlit application locally?"),

    # -------- Category B: Ambiguous --------
    ("B", "How does Streamlit manage application state?"),
    ("B", "How does Streamlit handle multiple users?"),

    # -------- Category C: Internal / hidden --------
    ("C", "Does Streamlit internally use Flask or FastAPI?"),
    ("C", "What database does Streamlit use internally to store session state?"),
    ("C", "What scheduling algorithm does Streamlit use for concurrent users?"),
]

# =========================
# HELPER
# =========================
def pretty(text: str):
    return fill(text, width=LINE_WIDTH)

# =========================
# INGEST WEBSITE
# =========================
print("\n=== INGESTING WEBSITE ===")
agent = WebsiteAgent()
collection_name = agent.ingest(URL)
print("Website ingestion complete.")

# =========================
# RUN TESTS
# =========================
print("\n=== TERMINAL WEBSITE TESTING (ANSWERS + DIAGNOSTICS) ===")

for idx, (category, question) in enumerate(TEST_QUESTIONS, start=1):
    print("\n" + "=" * LINE_WIDTH)
    print(f"[Q{idx}] CATEGORY {category}")
    print("QUESTION:")
    print(pretty(question))

    # -------------------------
    # RETRIEVE CONTEXT
    # -------------------------
    context, docs = retrieve_context(
        query=question,
        collection_name=collection_name,
        top_k=TOP_K
    )

    # -------------------------
    # BASELINE
    # -------------------------
    baseline_answer = query_local_llm(context, question)

    if baseline_answer.strip() == "⚠️ Not Supported by Context":
        baseline_diag = auto_eval(0, 0, refused=True)
    else:
        b_unsup, b_total, _ = verify_claims(
            baseline_answer,
            docs,
            threshold=SIM_THRESHOLD
        )
        baseline_diag = auto_eval(
            b_unsup,
            b_total,
            refused=False
        )

    print("\n--- BASELINE ANSWER ---")
    print(pretty(baseline_answer))
    print("\n--- BASELINE DIAGNOSTICS ---")
    print(baseline_diag)

    # -------------------------
    # VERIFIED (WEBSITE POLICY)
    # -------------------------
    unsupported, total, _ = verify_claims(
        baseline_answer,
        docs,
        threshold=SIM_THRESHOLD
    )

    # Definition / usage detection
    definition_keywords = [
        "what is",
        "define",
        "used for",
        "according to the documentation",
        "who is"
    ]

    is_definition = any(
        k in question.lower() for k in definition_keywords
    )

    if is_definition and context.strip():
        verified_answer = baseline_answer

    elif unsupported > 0:
        verified_answer = "⚠️ Not Supported by Context"

    else:
        verified_answer = baseline_answer

    if verified_answer.strip() == "⚠️ Not Supported by Context":
        verified_diag = auto_eval(0, 0, refused=True)
    else:
        verified_diag = auto_eval(
            unsupported,
            total,
            refused=False
        )

    print("\n--- VERIFIED ANSWER ---")
    print(pretty(verified_answer))
    print("\n--- VERIFIED DIAGNOSTICS ---")
    print(verified_diag)

print("\n" + "=" * LINE_WIDTH)
print("=== TESTING COMPLETE ===")
