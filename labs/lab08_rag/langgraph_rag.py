"""
Lab 08 - RAG Agent (LangGraph)

Retrieval-Augmented Generation with Corrective RAG:
  1. Retrieve relevant documents via BM25 keyword search
  2. Evaluate relevance of retrieved context
  3. If relevance < 0.5, refine query and re-retrieve (max 2 refinements)
  4. Generate a grounded answer citing document IDs

Uses LangGraph StateGraph with Langfuse tracing.
"""

import sys, os, json, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from prompt_loader import load_prompt, load_user_inputs

_lab08_data = load_user_inputs("lab08_rag.json")
DOCUMENTS = _lab08_data["documents"]
QUERIES = _lab08_data["queries"]
FRAMEWORK = "langgraph"
MAX_REFINEMENTS = 2

SYSTEM_PROMPT = load_prompt("lab08_rag_system.txt")
EVALUATE_PROMPT = load_prompt("lab08_evaluate_relevance.txt")
GENERATE_PROMPT = load_prompt("lab08_generate_answer.txt")


# ── BM25 retrieval ───────────────────────────────────────────────────────

def bm25_search(query, documents, top_k=3):
    """Simple BM25-style keyword retrieval."""
    query_terms = set(query.lower().split())
    scores = []
    for doc in documents:
        text = doc["content"].lower()
        # Term frequency with diminishing returns
        score = sum(min(text.count(term), 3) for term in query_terms if len(term) > 2)
        if score > 0:
            scores.append((score, doc))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scores[:top_k]]


# ── Graph state ──────────────────────────────────────────────────────────

class RAGState(TypedDict):
    query: str
    original_query: str
    documents: list
    context: str
    relevance_score: float
    answer: str
    iteration: int
    converged: bool


# ── Graph nodes ──────────────────────────────────────────────────────────

@observe(name="retrieve", as_type="retriever")
def retrieve_node(state: RAGState) -> dict:
    query = state["query"]
    docs = bm25_search(query, DOCUMENTS)
    context = "\n\n".join(
        f"[{doc['id']}] {doc['title']}: {doc['content']}" for doc in docs
    )
    langfuse.update_current_span(
        input=query,
        output=context[:500],
        metadata={"doc_count": len(docs), "doc_ids": [d["id"] for d in docs]},
    )
    return {"documents": docs, "context": context}


@observe(name="evaluate-relevance", as_type="evaluator")
def evaluate_relevance_node(state: RAGState) -> dict:
    query = state["original_query"]
    context = state["context"]
    messages = [
        {"role": "system", "content": EVALUATE_PROMPT},
        {"role": "user", "content": f"Query: {query}\n\nRetrieved chunks:\n{context}"},
    ]
    content = traced_llm_call(messages, temperature=0.1)

    # Parse relevance score from JSON response
    score = 0.0
    try:
        # Try to extract JSON from the response
        import re
        json_match = re.search(r'\{[^}]+\}', content)
        if json_match:
            parsed = json.loads(json_match.group())
            score = float(parsed.get("score", 0.0))
    except (json.JSONDecodeError, ValueError, TypeError):
        # If parsing fails, check for numeric value
        try:
            score = float(content.strip())
        except ValueError:
            score = 0.3  # Default to low relevance if unparseable

    converged = score >= 0.5
    langfuse.update_current_span(
        output={"score": score, "converged": converged, "raw": content[:200]},
    )
    return {"relevance_score": score, "converged": converged}


@observe(name="refine-query")
def refine_query_node(state: RAGState) -> dict:
    original = state["original_query"]
    current = state["query"]
    context = state["context"]
    iteration = state["iteration"]

    messages = [
        {"role": "system", "content": (
            "You are a search query optimizer. The current search query did not retrieve "
            "sufficiently relevant documents. Rewrite the query to better match the "
            "knowledge base. Output ONLY the refined query, nothing else."
        )},
        {"role": "user", "content": (
            f"Original question: {original}\n"
            f"Current search query: {current}\n"
            f"Retrieved context (not relevant enough):\n{context[:500]}\n\n"
            f"Write a better search query:"
        )},
    ]
    refined = traced_llm_call(messages, temperature=0.3)
    refined = refined.strip().strip('"').strip("'")

    langfuse.update_current_span(
        input=current,
        output=refined,
        metadata={"iteration": iteration + 1},
    )
    return {"query": refined, "iteration": iteration + 1}


@observe(name="generate-answer")
def generate_node(state: RAGState) -> dict:
    query = state["original_query"]
    context = state["context"]

    messages = [
        {"role": "system", "content": GENERATE_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
    ]
    answer = traced_llm_call(messages)

    langfuse.update_current_span(output=answer[:500])
    return {"answer": answer}


# ── Conditional edges ────────────────────────────────────────────────────

@observe(name="after_evaluate")
def after_evaluate(state: RAGState) -> str:
    if state.get("converged", False):
        result = "generate"
    elif state.get("iteration", 0) >= MAX_REFINEMENTS:
        result = "generate"
    else:
        result = "refine_query"
    langfuse.update_current_span(
        output=result,
        metadata={"converged": state.get("converged", False), "iteration": state.get("iteration", 0)},
    )
    return result


# ── Build graph ──────────────────────────────────────────────────────────

graph = StateGraph(RAGState)
graph.add_node("retrieve", retrieve_node)
graph.add_node("evaluate_relevance", evaluate_relevance_node)
graph.add_node("refine_query", refine_query_node)
graph.add_node("generate", generate_node)

graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "evaluate_relevance")
graph.add_conditional_edges("evaluate_relevance", after_evaluate, {
    "generate": "generate",
    "refine_query": "refine_query",
})
graph.add_edge("refine_query", "retrieve")
graph.add_edge("generate", END)

rag_agent = graph.compile()


# ── Agent entry point ────────────────────────────────────────────────────

@observe(name="rag-agent", as_type="agent")
def run_rag(query_data: dict) -> dict:
    query = query_data["query"]
    expected_ids = query_data.get("expected_doc_ids", [])
    expected_terms = query_data.get("expected_answer_contains", [])

    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "rag", "framework": FRAMEWORK, "difficulty": query_data.get("difficulty")},
    )

    t0 = time.perf_counter()
    result = rag_agent.invoke({
        "query": query,
        "original_query": query,
        "documents": [],
        "context": "",
        "relevance_score": 0.0,
        "answer": "",
        "iteration": 0,
        "converged": False,
    })
    elapsed = time.perf_counter() - t0

    answer = result.get("answer", "(no answer)")
    relevance = result.get("relevance_score", 0.0)
    iteration = result.get("iteration", 0)
    docs = result.get("documents", [])

    # Score: retrieval-relevance (NUMERIC)
    score_trace(
        "retrieval-relevance", relevance,
        comment=f"Relevance score from evaluator",
    )

    # Score: answer-grounded (BOOLEAN) — check if expected terms appear
    grounded = all(term.lower() in answer.lower() for term in expected_terms) if expected_terms else True
    score_trace(
        "answer-grounded", grounded,
        data_type="BOOLEAN",
        comment=f"Expected terms found: {expected_terms}" if expected_terms else "No expected terms (unanswerable)",
    )

    # Score: retrieval-iterations (NUMERIC)
    score_trace(
        "retrieval-iterations", float(iteration),
        comment=f"Query refinement iterations: {iteration}",
    )

    # Score: chunk-count (NUMERIC)
    score_trace(
        "chunk-count", float(len(docs)),
        comment=f"Retrieved {len(docs)} documents",
    )

    langfuse.update_current_span(
        output=answer,
        metadata={
            "relevance_score": relevance,
            "iterations": iteration,
            "doc_count": len(docs),
            "doc_ids": [d["id"] for d in docs],
            "elapsed_s": round(elapsed, 2),
        },
    )

    return {
        "answer": answer,
        "relevance_score": relevance,
        "iterations": iteration,
        "doc_ids": [d["id"] for d in docs],
        "grounded": grounded,
    }


# ── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print_header(8, "RAG Agent", FRAMEWORK)

    for i, query_data in enumerate(QUERIES, 1):
        query = query_data["query"]
        expected_terms = query_data.get("expected_answer_contains", [])
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)} [{query_data.get('difficulty', '?')}]")
        print(f"  Input: {query}")

        with propagate_attributes(
            tags=["lab-08", "rag", FRAMEWORK],
            metadata={"pattern": "rag"},
        ):
            with Timer("rag"):
                result = run_rag(query_data)

        print(f"  Retrieved docs: {result['doc_ids']}")
        print(f"  Relevance: {result['relevance_score']:.2f} | Iterations: {result['iterations']}")
        print_result("Answer", result["answer"])
        if expected_terms:
            found = [t for t in expected_terms if t.lower() in result["answer"].lower()]
            missing = [t for t in expected_terms if t.lower() not in result["answer"].lower()]
            print(f"  Expected terms found: {found}")
            if missing:
                print(f"  Expected terms MISSING: {missing}")
        print(f"  Grounded: {result['grounded']}")

    print_footer()
