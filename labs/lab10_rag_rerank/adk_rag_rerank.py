"""
Lab 10 - RAG with Reranking (Google ADK)

Two-stage retrieve-then-rerank pipeline exposed as a single tool to an ADK
LlmAgent:
  1. Broad BM25 retrieval (top-8 candidates).
  2. LLM cross-encoder reranking.
  3. Reciprocal Rank Fusion merges BM25 + rerank rankings.
  4. Agent generates a grounded answer citing document IDs.
"""

import sys, os, json, re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    get_adk_model, run_adk_agent_sync,
    score_trace, print_header, print_result, print_footer, Timer,
)
from google.adk.agents import LlmAgent
from prompt_loader import load_prompt, load_user_inputs

_lab10_data = load_user_inputs("lab10_rag_rerank.json")
DOCUMENTS = _lab10_data["documents"]
QUERIES = _lab10_data["queries"]
FRAMEWORK = "google-adk"

RERANK_PROMPT = load_prompt("lab10_rerank_score.txt")

BROAD_TOP_K = 8
FINAL_TOP_K = 3
RRF_K = 60

_last_rerank_info: dict = {}


def _bm25_search(query, documents, top_k=BROAD_TOP_K):
    query_terms = set(query.lower().split())
    scores = []
    for doc in documents:
        text = doc["content"].lower()
        score = sum(min(text.count(term), 3) for term in query_terms if len(term) > 2)
        if score > 0:
            scores.append((score, doc))
    scores.sort(key=lambda x: x[0], reverse=True)
    return scores[:top_k]


def _reciprocal_rank_fusion(ranked_lists, k=RRF_K):
    rrf_scores = {}
    for ranked_list in ranked_lists:
        for rank, (_, doc) in enumerate(ranked_list, start=1):
            doc_id = doc["id"]
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = {"doc": doc, "score": 0.0}
            rrf_scores[doc_id]["score"] += 1.0 / (k + rank)
    return sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)


def search_and_rerank(query: str) -> str:
    """Search and rerank the document knowledge base using BM25 + LLM reranking + RRF.

    Args:
        query: The search query to find and rerank relevant documents.

    Returns:
        Top-ranked document chunks with IDs, titles, and content.
    """
    global _last_rerank_info

    bm25_results = _bm25_search(query, DOCUMENTS)
    if not bm25_results:
        _last_rerank_info = {"bm25_count": 0, "reranked_count": 0, "top_ids": []}
        return "No documents matched the query."

    rerank_scored = []
    for _, doc in bm25_results:
        content = traced_llm_call(
            [{"role": "system", "content": RERANK_PROMPT},
             {"role": "user", "content": f"Query: {query}\n\nDocument [{doc['id']}] {doc['title']}:\n{doc['content']}"}],
            temperature=0.1,
        )
        score = 0.0
        try:
            m = re.search(r'\{[^}]+\}', content)
            if m:
                score = float(json.loads(m.group()).get("score", 0.0))
        except (json.JSONDecodeError, ValueError, TypeError):
            try:
                score = float(content.strip())
            except ValueError:
                score = 0.3
        rerank_scored.append((score, doc))

    rerank_scored.sort(key=lambda x: x[0], reverse=True)
    fused = _reciprocal_rank_fusion([bm25_results, rerank_scored])
    top_docs = [entry["doc"] for entry in fused[:FINAL_TOP_K]]

    _last_rerank_info = {
        "bm25_count": len(bm25_results),
        "reranked_count": len(rerank_scored),
        "top_ids": [d["id"] for d in top_docs],
        "fused_order": [e["doc"]["id"] for e in fused],
    }

    return "\n\n".join(f"[{d['id']}] {d['title']}: {d['content']}" for d in top_docs)


model = get_adk_model()
agent = LlmAgent(
    name="rag_rerank_agent",
    model=model,
    instruction=load_prompt("lab10_rerank_system.txt"),
    tools=[search_and_rerank],
)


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

    prompt = (f"Answer this question by searching and reranking the knowledge base. "
              f"Cite document IDs. Ground answer only in retrieved docs.\n\nQuestion: {query}")
    answer = run_adk_agent_sync(agent, prompt, app_name="lab10-rag-rerank")

    top_ids = _last_rerank_info.get("top_ids", [])
    precision = (sum(1 for eid in expected_ids if eid in top_ids) / len(expected_ids)) if expected_ids else 1.0
    score_trace("rerank-precision", precision, comment=f"Expected: {expected_ids}, Got: {top_ids}")

    fused_order = _last_rerank_info.get("fused_order", [])
    mrr = 0.0
    for eid in expected_ids:
        if eid in fused_order:
            mrr = 1.0 / (fused_order.index(eid) + 1)
            break
    score_trace("mrr", mrr)

    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN")

    langfuse.update_current_span(output=answer, metadata={"top_doc_ids": top_ids, "precision": precision, "mrr": mrr})
    return {"answer": answer, "precision": precision, "mrr": mrr, "top_doc_ids": top_ids, "grounded": grounded}


if __name__ == "__main__":
    print_header(10, "RAG with Reranking", FRAMEWORK)

    for i, query_data in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)} [{query_data.get('difficulty', '?')}]")
        print(f"  Input: {query_data['query']}")

        with propagate_attributes(tags=["lab-10", "rag-rerank", FRAMEWORK], metadata={"pattern": "rag-rerank"}):
            with Timer("rag-rerank"):
                result = run_rag_rerank(query_data)

        print(f"  Top docs: {result['top_doc_ids']}")
        print(f"  Precision: {result['precision']:.2f} | MRR: {result['mrr']:.3f}")
        print_result("Answer", result["answer"])
        print(f"  Grounded: {result['grounded']}")

    print_footer()
