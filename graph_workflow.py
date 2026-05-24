from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END

from agents.pdf_agent import ingest_pdf
from agents.website_agent import WebsiteAgent
from agents.llm_agent import query_local_llm
from agents.evaluator_agent import (
    verify_claims,
    auto_eval,
    compute_context_precision,
    compute_answer_relevance
)
from core.utils import retrieve_context


class AgentState(TypedDict):
    query: str
    source_type: Literal["pdf", "website"]
    source_input: str

    collection_name: str
    context: str
    answer: str
    metrics: dict

    next: str
    run_mode: Literal["baseline", "verified"]


def router_node(state: AgentState):

    if state["source_type"] == "pdf":
        state["next"] = "pdf"

    elif state["source_type"] == "website":
        state["next"] = "website"

    else:
        raise ValueError("Unsupported source type")

    return state


def pdf_node(state: AgentState):
    state["collection_name"] = ingest_pdf(state["source_input"])
    return state


def website_node(state: AgentState):
    agent = WebsiteAgent()
    state["collection_name"] = agent.ingest(state["source_input"])
    return state


def llm_node(state: AgentState):

    context, docs = retrieve_context(
        state["query"],
        state["collection_name"],
        top_k=5
    )

    state["context"] = context

    # =========================
    # NO CONTEXT
    # =========================
    if not context.strip():

        state["answer"] = "⚠️ Not Supported by Context"

        state["metrics"] = {
            "diagnostics": auto_eval(
                0, 0, refused=True,
                context_precision=0.0,
                answer_relevance=0.0
            )
        }

        return state

    # =========================
    # BASELINE MODE
    # =========================
    if state["run_mode"] == "baseline":

        raw_answer = query_local_llm(
            context,
            state["query"],
            strict=False
        )

        unsupported, total, _ = verify_claims(
            raw_answer,
            docs,
            threshold=0.45   # 🔥 FIXED
        )

        cp = compute_context_precision(raw_answer, docs)
        ar = compute_answer_relevance(state["query"], raw_answer)

        state["answer"] = raw_answer

        state["metrics"] = {
            "diagnostics": auto_eval(
                unsupported,
                total,
                refused=False,
                context_precision=cp,
                answer_relevance=ar
            )
        }

        return state

    # =========================
    # VERIFIED MODE
    # =========================
    raw_answer = query_local_llm(
        context,
        state["query"],
        strict=False
    )

    unsupported, total, _ = verify_claims(
        raw_answer,
        docs,
        threshold=0.45   # 🔥 FIXED
    )

    ratio = (unsupported / total) if total > 0 else 1

    # 🔥 BALANCED RULE
    refused = (ratio > 0.5) or (unsupported >= 3)

    final_answer = (
        "⚠️ Not Supported by Context"
        if refused else raw_answer
    )

    if refused:
        cp = 0.0
        ar = 0.0
    else:
        cp = compute_context_precision(final_answer, docs)
        ar = compute_answer_relevance(state["query"], final_answer)

    state["answer"] = final_answer

    state["metrics"] = {
        "diagnostics": auto_eval(
            unsupported,
            total,
            refused=refused,
            context_precision=cp,
            answer_relevance=ar
        )
    }

    return state


def build_graph():

    workflow = StateGraph(AgentState)

    workflow.add_node("router", router_node)
    workflow.add_node("pdf", pdf_node)
    workflow.add_node("website", website_node)
    workflow.add_node("llm", llm_node)

    workflow.set_entry_point("router")

    workflow.add_conditional_edges(
        "router",
        lambda s: s["next"],
        {
            "pdf": "pdf",
            "website": "website"
        }
    )

    workflow.add_edge("pdf", "llm")
    workflow.add_edge("website", "llm")
    workflow.add_edge("llm", END)

    return workflow.compile()