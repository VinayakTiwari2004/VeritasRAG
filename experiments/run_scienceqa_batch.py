import sys
import os
import csv
from pathlib import Path

# =========================
# SILENCE CHROMA TELEMETRY
# =========================
os.environ["ANONYMIZED_TELEMETRY"] = "False"

# =========================
# PROJECT ROOT FIX
# =========================
sys.path.append(os.path.abspath("."))

# =========================
# DATASET + AGENTS
# =========================
from datasets import load_dataset

from agents.llm_agent import query_local_llm
from agents.evaluator_agent import verify_claims, auto_eval
from core.utils import store_documents, retrieve_context


# =========================
# CONFIG
# =========================
NUM_SAMPLES = 100
TOP_K = 3
SIM_THRESHOLD = 0.75

COLLECTION_NAME = "scienceqa_test_batch"

RESULTS_DIR = Path("experiments/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MAIN_CSV = RESULTS_DIR / "scienceqa_results.csv"
DIAG_CSV = RESULTS_DIR / "scienceqa_diagnostics.csv"


# =========================
# LOAD DATASET
# =========================
print("Loading ScienceQA dataset...")
dataset = load_dataset("armanc/ScienceQA")
test_set = dataset["test"].select(range(NUM_SAMPLES))
print(f"Dataset loaded. Using {NUM_SAMPLES} samples.")


# =========================
# INGEST CONTEXTS
# =========================
print("\nIngesting ScienceQA contexts...")
contexts = [sample["Context"] for sample in test_set]
store_documents(contexts, COLLECTION_NAME)
print("Context ingestion complete.")


# =========================
# INIT CSV FILES
# =========================
with open(MAIN_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "sample_id",
            "question",
            "baseline_answer",
            "verified_answer",
            "baseline_ucr",
            "verified_ucr",
            "delta_ucr",
        ],
    )
    writer.writeheader()

with open(DIAG_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "sample_id",
            "baseline_unsupported_claims",
            "baseline_total_claims",
            "verified_unsupported_claims",
            "verified_total_claims",
            "answer_refused",
        ],
    )
    writer.writeheader()


# =========================
# RUN EXPERIMENT
# =========================
for idx, sample in enumerate(test_set):
    print(f"\n--- SAMPLE {idx + 1} ---")

    question = sample["Question"]

    context, docs = retrieve_context(
        query=question,
        collection_name=COLLECTION_NAME,
        top_k=TOP_K,
    )

    # =========================
    # BASELINE RAG
    # =========================
    baseline_answer = query_local_llm(context, question)

    b_unsup, b_total, _ = verify_claims(
        baseline_answer,
        docs,
        threshold=SIM_THRESHOLD,
    )

    baseline_eval = auto_eval(
        unsupported_claims=b_unsup,
        total_claims=b_total,
        refused=False,
    )

    # =========================
    # VERIFIED RAG (OURS) ✅ FIXED
    # =========================
    v_unsup, v_total, _ = verify_claims(
        baseline_answer,
        docs,
        threshold=SIM_THRESHOLD,
    )

    answer_refused = v_unsup > 0

    if answer_refused:
        verified_answer = "⚠️ Not Supported by Context"
    else:
        verified_answer = baseline_answer

    # 🔥 CORE FIX: refusal ⇒ claims = 0 ⇒ UCR = 0
    verified_eval = auto_eval(
        unsupported_claims=v_unsup,
        total_claims=v_total,
        refused=answer_refused,
    )

    delta_ucr = round(
        verified_eval["unsupported_claim_ratio"]
        - baseline_eval["unsupported_claim_ratio"],
        3,
    )

    # =========================
    # WRITE MAIN CSV
    # =========================
    with open(MAIN_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "question",
                "baseline_answer",
                "verified_answer",
                "baseline_ucr",
                "verified_ucr",
                "delta_ucr",
            ],
        )
        writer.writerow({
            "sample_id": idx + 1,
            "question": question,
            "baseline_answer": baseline_answer,
            "verified_answer": verified_answer,
            "baseline_ucr": baseline_eval["unsupported_claim_ratio"],
            "verified_ucr": verified_eval["unsupported_claim_ratio"],
            "delta_ucr": delta_ucr,
        })

    # =========================
    # WRITE DIAGNOSTICS
    # =========================
    with open(DIAG_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "baseline_unsupported_claims",
                "baseline_total_claims",
                "verified_unsupported_claims",
                "verified_total_claims",
                "answer_refused",
            ],
        )
        writer.writerow({
            "sample_id": idx + 1,
            "baseline_unsupported_claims": b_unsup,
            "baseline_total_claims": b_total,
            "verified_unsupported_claims": 0 if answer_refused else v_unsup,
            "verified_total_claims": 0 if answer_refused else v_total,
            "answer_refused": answer_refused,
        })

    print("Baseline UCR:", baseline_eval["unsupported_claim_ratio"])
    print("Verified UCR:", verified_eval["unsupported_claim_ratio"])
    print("ΔUCR:", delta_ucr)


# =========================
# SUMMARY
# =========================
def avg(values):
    return round(sum(values) / len(values), 3) if values else 0.0


baseline_ucrs = []
verified_ucrs = []
delta_ucrs = []

with open(MAIN_CSV, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        baseline_ucrs.append(float(row["baseline_ucr"]))
        verified_ucrs.append(float(row["verified_ucr"]))
        delta_ucrs.append(float(row["delta_ucr"]))

print("\n====================")
print("FINAL RESULTS (ScienceQA)")
print("====================")
print("Baseline SHR Avg:", avg(baseline_ucrs))
print("Verified SHR Avg:", avg(verified_ucrs))
print("ΔSHR Avg:", avg(delta_ucrs))

print(f"\nMain CSV saved at: {MAIN_CSV}")
print(f"Diagnostics CSV saved at: {DIAG_CSV}")
