"""
Lab 10 - RAG with Reranking (smolagents)

Two-stage retrieve-then-rerank pipeline:
  1. Broad BM25 retrieval (top-8 candidates) via tool
  2. LLM cross-encoder reranking via tool
  3. Reciprocal Rank Fusion to combine BM25 + rerank scores
  4. Agent generates a grounded answer citing document IDs

Uses smolagents ToolCallingAgent with Langfuse tracing.
"""

import sys, os, json, time, re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    get_smolagents_model,
    score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool
from prompt_loader import load_prompt, load_user_inputs

_lab10_data = load_user_inputs("lab10_rag_rerank.json")
DOCUMENTS = _lab10_data["documents"]
QUERIES = _lab10_data["queries"]
FRAMEWORK = "smolagents"

SYSTEM_PROMPT = load_prompt("lab10_rerank_system.txt")
RERANK_PROMPT = load_prompt("lab10_rerank_score.txt")
GENERATE_PROMPT = load_prompt("lab10_generate_answer.txt")

sm_model = get_smolagents_model()

BROAD_TOP_K = 8
FINAL_TOP_K = 3
RRF_K = 60


# ── BM25 retrieval ───────────────────────────────────────────────────────

def _bm25_search(query, documents, top_k=BROAD_TOP_K):
    """Broad BM25-style keyword retrieval."""
    query_terms = set(query.lower().split())
    scores = []
    for doc in documents:
        text = doc["content"].lower()
        score = sum(min(text.count(term), 3) for term in query_terms if len(term) > 2)
        if score > 0:
            scores.append((score, doc))
    scores.sort(key=lambda x: x[0], reverse=True)
    return scores[:top_k]


# ── Reciprocal Rank Fusion ───────────────────────────────────────────────

def _reciprocal_rank_fusion(ranked_lists, k=RRF_K):
    """Merge multiple ranked lists using RRF."""
    rrf_scores = {}
    for ranked_list in ranked_lists:
        for rank, (score, doc) in enumerate(ranked_list, start=1):
            doc_id = doc["id"]
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = {"doc": doc, "score": 0.0}
            rrf_scores[doc_id]["score"] += 1.0 / (k + rank)
    return sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)


# ── Reranking state ─────────────────────────────────────────────────────

_last_rerank_info = {}


# ── Tools ────────────────────────────────────────────────────────────────

@tool
def search_and_rerank(query: str) -> str:
    """Search the document knowledge base using broad keyword retrieval, then rerank each candidate using an LLM cross-encoder. Returns the top documents after Reciprocal Rank Fusion of BM25 and rerank scores. Use this to find the most relevant information for the user's question.

    Args:
        query: The search query to find and rerank relevant documents.

    Returns:
        Top-ranked document chunks with IDs, titles, and content after reranking.
    """
    global _last_rerank_info

    # Stage 1: Broad BM25 retrieval
    bm25_results = _bm25_search(query, DOCUMENTS, top_k=BROAD_TOP_K)
    if not bm25_results:
        _last_rerank_info = {"bm25_count": 0, "reranked_count": 0, "top_ids": []}
        return "No documents matched the query."

    # Stage 2: LLM reranking
    rerank_scored = []
    for bm25_score, doc in bm25_results:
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

    # Stage 3: RRF fusion
    fused = _reciprocal_rank_fusion([bm25_results, rerank_scored], k=RRF_K)
    top_docs = [entry["doc"] for entry in fused[:FINAL_TOP_K]]

    _last_rerank_info = {
        "bm25_count": len(bm25_results),
        "reranked_count": len(rerank_scored),
        "top_ids": [d["id"] for d in top_docs],
        "bm25_order": [doc["id"] for _, doc in bm25_results],
        "rerank_order": [doc["id"] for _, doc in rerank_scored],
        "fused_order": [e["doc"]["id"] for e in fused],
    }

    result_parts = []
    for doc in top_docs:
        result_parts.append(f"[{doc['id']}] {doc['title']}: {doc['content']}")
    return "\n\n".join(result_parts)


# ── Agent ────────────────────────────────────────────────────────────────

agent = ToolCallingAgent(
    tools=[search_and_rerank],
    model=sm_model,
    max_steps=8,
)


# ── Tool-call extractor ──────────────────────────────────────────────────

def _get_tools_used(agent_obj) -> dict:
    search_count = 0
    for step in agent_obj.memory.steps:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                if tc.name == "search_and_rerank":
                    search_count += 1
    return {"search_rerank_count": search_count}


# ── Agent entry point ────────────────────────────────────────────────────

@observe(name="rag-rerank-agent", as_type="agent")
def run_rag_rerank(query_data: dict) -> dict:
    global _last_rerank_info
    _last_rerank_info = {}

    query = query_data["query"]
    expected_ids = query_data.get("expected_doc_ids", [])
    expected_terms = query_data.get("expected_answer_contains", [])

    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "rag-rerank", "framework": FRAMEWORK, "difficulty": query_data.get("difficulty")},
    )

    t0 = time.perf_counter()
    result = agent.run(
        f"Answer this question by searching and reranking the knowledge base. "
        f"Cite document IDs in your answer. Ground your answer ONLY in retrieved documents.\n\n"
        f"Question: {query}"
    )
    elapsed = time.perf_counter() - t0

    answer = str(result) if result else "(no answer)"
    tool_info = _get_tools_used(agent)
    top_ids = _last_rerank_info.get("top_ids", [])

    # Score: rerank-precision (NUMERIC)
    if expected_ids:
        precision = sum(1 for eid in expected_ids if eid in top_ids) / len(expected_ids)
    else:
        precision = 1.0
    score_trace(
        "rerank-precision", precision,
        comment=f"Expected: {expected_ids}, Retrieved: {top_ids}",
    )

    # Score: mrr (NUMERIC)
    fused_order = _last_rerank_info.get("fused_order", [])
    mrr = 0.0
    for eid in expected_ids:
        if eid in fused_order:
            mrr = 1.0 / (fused_order.index(eid) + 1)
            break
    score_trace("mrr", mrr, comment="MRR for first expected doc in fused ranking")

    # Score: answer-grounded (BOOLEAN)
    grounded = all(term.lower() in answer.lower() for term in expected_terms) if expected_terms else True
    score_trace(
        "answer-grounded", grounded,
        data_type="BOOLEAN",
        comment=f"Expected terms found: {expected_terms}" if expected_terms else "No expected terms",
    )

    # Score: candidate-count (NUMERIC)
    score_trace(
        "candidate-count", float(_last_rerank_info.get("bm25_count", 0)),
        comment=f"BM25 retrieved {_last_rerank_info.get('bm25_count', 0)} candidates",
    )

    langfuse.update_current_span(
        output=answer,
        metadata={
            "precision": precision,
            "mrr": mrr,
            "tool_calls": tool_info,
            "top_doc_ids": top_ids,
            "elapsed_s": round(elapsed, 2),
        },
    )

    return {
        "answer": answer,
        "precision": precision,
        "mrr": mrr,
        "top_doc_ids": top_ids,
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
        print(f"  Precision: {result['precision']:.2f} | MRR: {result['mrr']:.3f}")
        print_result("Answer", result["answer"])
        if expected_terms:
            found = [t for t in expected_terms if t.lower() in result["answer"].lower()]
            missing = [t for t in expected_terms if t.lower() not in result["answer"].lower()]
            print(f"  Expected terms found: {found}")
            if missing:
                print(f"  Expected terms MISSING: {missing}")
        print(f"  Grounded: {result['grounded']}")

    print_footer()
