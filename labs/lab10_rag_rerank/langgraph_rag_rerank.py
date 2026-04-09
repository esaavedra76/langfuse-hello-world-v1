"""
Lab 10 - RAG with Reranking (LangGraph)

Two-stage retrieve-then-rerank pipeline:
  1. Broad BM25 retrieval (top-8 candidates)
  2. LLM cross-encoder reranking (score each candidate)
  3. Reciprocal Rank Fusion to combine BM25 + rerank scores
  4. Select top-3 after fusion
  5. Generate a grounded answer citing document IDs

Uses LangGraph StateGraph with Langfuse tracing.
"""

import sys, os, json, time, re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from prompt_loader import load_prompt, load_user_inputs

_lab10_data = load_user_inputs("lab10_rag_rerank.json")
DOCUMENTS = _lab10_data["documents"]
QUERIES = _lab10_data["queries"]
FRAMEWORK = "langgraph"

SYSTEM_PROMPT = load_prompt("lab10_rerank_system.txt")
RERANK_PROMPT = load_prompt("lab10_rerank_score.txt")
GENERATE_PROMPT = load_prompt("lab10_generate_answer.txt")

BROAD_TOP_K = 8
FINAL_TOP_K = 3
RRF_K = 60


# ── BM25 retrieval ───────────────────────────────────────────────────────

def bm25_search(query, documents, top_k=BROAD_TOP_K):
    """Broad BM25-style keyword retrieval returning more candidates for reranking."""
    query_terms = set(query.lower().split())
    scores = []
    for doc in documents:
        text = doc["content"].lower()
        score = sum(min(text.count(term), 3) for term in query_terms if len(term) > 2)
        if score > 0:
            scores.append((score, doc))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [(score, doc) for score, doc in scores[:top_k]]


# ── Reciprocal Rank Fusion ───────────────────────────────────────────────

def reciprocal_rank_fusion(ranked_lists, k=RRF_K):
    """Merge multiple ranked lists using RRF: score(d) = sum(1/(k + rank_i(d)))."""
    rrf_scores = {}
    for ranked_list in ranked_lists:
        for rank, (score, doc) in enumerate(ranked_list, start=1):
            doc_id = doc["id"]
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = {"doc": doc, "score": 0.0}
            rrf_scores[doc_id]["score"] += 1.0 / (k + rank)
    fused = sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)
    return fused


# ── Graph state ──────────────────────────────────────────────────────────

class RerankState(TypedDict):
    query: str
    bm25_candidates: list       # [(score, doc), ...]
    rerank_scores: list         # [(score, doc), ...]
    fused_results: list         # [{"doc": doc, "score": rrf_score}, ...]
    top_documents: list         # final top-K docs
    context: str
    answer: str
    bm25_rank_map: dict         # doc_id -> bm25_rank
    rerank_rank_map: dict       # doc_id -> rerank_rank


# ── Graph nodes ──────────────────────────────────────────────────────────

@observe(name="broad-retrieve", as_type="retriever")
def retrieve_node(state: RerankState) -> dict:
    query = state["query"]
    candidates = bm25_search(query, DOCUMENTS, top_k=BROAD_TOP_K)
    bm25_rank_map = {doc["id"]: rank for rank, (_, doc) in enumerate(candidates, 1)}
    langfuse.update_current_span(
        input=query,
        output=f"Retrieved {len(candidates)} candidates",
        metadata={
            "candidate_count": len(candidates),
            "doc_ids": [doc["id"] for _, doc in candidates],
            "bm25_scores": {doc["id"]: score for score, doc in candidates},
        },
    )
    return {"bm25_candidates": candidates, "bm25_rank_map": bm25_rank_map}


@observe(name="llm-rerank", as_type="evaluator")
def rerank_node(state: RerankState) -> dict:
    query = state["query"]
    candidates = state["bm25_candidates"]
    rerank_scored = []

    for bm25_score, doc in candidates:
        messages = [
            {"role": "system", "content": RERANK_PROMPT},
            {"role": "user", "content": (
                f"Query: {query}\n\n"
                f"Document [{doc['id']}] {doc['title']}:\n{doc['content']}"
            )},
        ]
        content = traced_llm_call(messages, temperature=0.1)

        score = 0.0
        try:
            json_match = re.search(r'\{[^}]+\}', content)
            if json_match:
                parsed = json.loads(json_match.group())
                score = float(parsed.get("score", 0.0))
        except (json.JSONDecodeError, ValueError, TypeError):
            try:
                score = float(content.strip())
            except ValueError:
                score = 0.3

        rerank_scored.append((score, doc))

    rerank_scored.sort(key=lambda x: x[0], reverse=True)
    rerank_rank_map = {doc["id"]: rank for rank, (_, doc) in enumerate(rerank_scored, 1)}

    langfuse.update_current_span(
        output={
            "rerank_scores": {doc["id"]: round(s, 3) for s, doc in rerank_scored},
            "reranked_order": [doc["id"] for _, doc in rerank_scored],
        },
    )
    return {"rerank_scores": rerank_scored, "rerank_rank_map": rerank_rank_map}


@observe(name="rank-fusion", as_type="retriever")
def fusion_node(state: RerankState) -> dict:
    bm25_list = state["bm25_candidates"]
    rerank_list = state["rerank_scores"]
    fused = reciprocal_rank_fusion([bm25_list, rerank_list], k=RRF_K)
    top_docs = [entry["doc"] for entry in fused[:FINAL_TOP_K]]

    context = "\n\n".join(
        f"[{doc['id']}] {doc['title']}: {doc['content']}" for doc in top_docs
    )

    # Calculate rank shifts
    bm25_map = state["bm25_rank_map"]
    rerank_map = state["rerank_rank_map"]
    rank_shifts = {}
    for entry in fused[:FINAL_TOP_K]:
        doc_id = entry["doc"]["id"]
        bm25_r = bm25_map.get(doc_id, BROAD_TOP_K + 1)
        rerank_r = rerank_map.get(doc_id, BROAD_TOP_K + 1)
        rank_shifts[doc_id] = {"bm25_rank": bm25_r, "rerank_rank": rerank_r, "shift": bm25_r - rerank_r}

    langfuse.update_current_span(
        output={
            "fused_order": [e["doc"]["id"] for e in fused],
            "fused_scores": {e["doc"]["id"]: round(e["score"], 5) for e in fused},
            "top_doc_ids": [d["id"] for d in top_docs],
            "rank_shifts": rank_shifts,
        },
    )
    return {"fused_results": fused, "top_documents": top_docs, "context": context}


@observe(name="generate-answer")
def generate_node(state: RerankState) -> dict:
    query = state["query"]
    context = state["context"]

    messages = [
        {"role": "system", "content": GENERATE_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
    ]
    answer = traced_llm_call(messages)
    langfuse.update_current_span(output=answer[:500])
    return {"answer": answer}


# ── Build graph ──────────────────────────────────────────────────────────

graph = StateGraph(RerankState)
graph.add_node("retrieve", retrieve_node)
graph.add_node("rerank", rerank_node)
graph.add_node("fusion", fusion_node)
graph.add_node("generate", generate_node)

graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "rerank")
graph.add_edge("rerank", "fusion")
graph.add_edge("fusion", "generate")
graph.add_edge("generate", END)

rerank_agent = graph.compile()


# ── Agent entry point ────────────────────────────────────────────────────

@observe(name="rag-rerank-agent", as_type="agent")
def run_rag_rerank(query_data: dict) -> dict:
    query = query_data["query"]
    expected_ids = query_data.get("expected_doc_ids", [])
    expected_terms = query_data.get("expected_answer_contains", [])

    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "rag-rerank", "framework": FRAMEWORK, "difficulty": query_data.get("difficulty")},
    )

    t0 = time.perf_counter()
    result = rerank_agent.invoke({
        "query": query,
        "bm25_candidates": [],
        "rerank_scores": [],
        "fused_results": [],
        "top_documents": [],
        "context": "",
        "answer": "",
        "bm25_rank_map": {},
        "rerank_rank_map": {},
    })
    elapsed = time.perf_counter() - t0

    answer = result.get("answer", "(no answer)")
    top_docs = result.get("top_documents", [])
    fused = result.get("fused_results", [])
    bm25_map = result.get("bm25_rank_map", {})
    rerank_map = result.get("rerank_rank_map", {})

    # Score: rerank-precision (NUMERIC) — fraction of expected docs in top-K
    retrieved_ids = [d["id"] for d in top_docs]
    if expected_ids:
        precision = sum(1 for eid in expected_ids if eid in retrieved_ids) / len(expected_ids)
    else:
        precision = 1.0
    score_trace(
        "rerank-precision", precision,
        comment=f"Expected: {expected_ids}, Retrieved: {retrieved_ids}",
    )

    # Score: mrr (NUMERIC) — Mean Reciprocal Rank of first expected doc
    fused_order = [e["doc"]["id"] for e in fused]
    mrr = 0.0
    for eid in expected_ids:
        if eid in fused_order:
            mrr = 1.0 / (fused_order.index(eid) + 1)
            break
    score_trace("mrr", mrr, comment=f"MRR for first expected doc in fused ranking")

    # Score: answer-grounded (BOOLEAN)
    grounded = all(term.lower() in answer.lower() for term in expected_terms) if expected_terms else True
    score_trace(
        "answer-grounded", grounded,
        data_type="BOOLEAN",
        comment=f"Expected terms found: {expected_terms}" if expected_terms else "No expected terms (unanswerable)",
    )

    # Score: rank-shift (NUMERIC) — avg absolute rank change from BM25 to rerank
    shifts = []
    for doc_id in retrieved_ids:
        bm25_r = bm25_map.get(doc_id, BROAD_TOP_K + 1)
        rerank_r = rerank_map.get(doc_id, BROAD_TOP_K + 1)
        shifts.append(abs(bm25_r - rerank_r))
    avg_shift = sum(shifts) / len(shifts) if shifts else 0.0
    score_trace(
        "rank-shift", avg_shift,
        comment=f"Avg absolute rank change from BM25 to rerank: {avg_shift:.2f}",
    )

    # Score: candidate-count (NUMERIC)
    score_trace(
        "candidate-count", float(len(result.get("bm25_candidates", []))),
        comment=f"BM25 retrieved {len(result.get('bm25_candidates', []))} candidates",
    )

    langfuse.update_current_span(
        output=answer,
        metadata={
            "precision": precision,
            "mrr": mrr,
            "avg_rank_shift": avg_shift,
            "top_doc_ids": retrieved_ids,
            "elapsed_s": round(elapsed, 2),
        },
    )

    return {
        "answer": answer,
        "precision": precision,
        "mrr": mrr,
        "avg_rank_shift": avg_shift,
        "top_doc_ids": retrieved_ids,
        "grounded": grounded,
    }


# ── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print_header(10, "RAG with Reranking", FRAMEWORK)

    for i, query_data in enumerate(QUERIES, 1):
        query = query_data["query"]
        expected_terms = query_data.get("expected_answer_contains", [])
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)} [{query_data.get('difficulty', '?')}]")
        print(f"  Input: {query}")

        with propagate_attributes(
            tags=["lab-10", "rag-rerank", FRAMEWORK],
            metadata={"pattern": "rag-rerank"},
        ):
            with Timer("rag-rerank"):
                result = run_rag_rerank(query_data)

        print(f"  Top docs: {result['top_doc_ids']}")
        print(f"  Precision: {result['precision']:.2f} | MRR: {result['mrr']:.3f} | Rank shift: {result['avg_rank_shift']:.2f}")
        print_result("Answer", result["answer"])
        if expected_terms:
            found = [t for t in expected_terms if t.lower() in result["answer"].lower()]
            missing = [t for t in expected_terms if t.lower() not in result["answer"].lower()]
            print(f"  Expected terms found: {found}")
            if missing:
                print(f"  Expected terms MISSING: {missing}")
        print(f"  Grounded: {result['grounded']}")

    print_footer()
