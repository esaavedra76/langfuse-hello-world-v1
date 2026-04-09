"""
Lab 10 - RAG with Reranking (LangGraph) [BAREBONE]

Two-stage retrieve-then-rerank pipeline:
  1. Broad BM25 retrieval (top-8 candidates)
  2. LLM cross-encoder reranking (score each candidate)
  3. Reciprocal Rank Fusion to combine BM25 + rerank scores
  4. Select top-3 after fusion
  5. Generate a grounded answer citing document IDs

Self-contained script -- no imports from shared project modules.
Uses LangGraph StateGraph with raw Ollama HTTP calls and Langfuse tracing.
"""

import os, sys, json, re, time
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()

# ── Prompt loading (supports PROMPT_SOURCE=langfuse) ─────────────────────

def _load_prompt(name: str, default: str) -> str:
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            prompt = langfuse.get_prompt(name)
            return prompt.prompt
        except Exception:
            pass
    return default

_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

import requests
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# ── Test data ────────────────────────────────────────────────────────────

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab10_rag_rerank.json")
with open(_data_path, encoding="utf-8") as f:
    _lab10_data = json.load(f)
DOCUMENTS = _lab10_data["documents"]
QUERIES = _lab10_data["queries"]

FRAMEWORK = "langgraph"
BROAD_TOP_K = 8
FINAL_TOP_K = 3
RRF_K = 60

# ── Inline prompts ───────────────────────────────────────────────────────

SYSTEM_PROMPT = _load_prompt("lab10_rerank_system", """You are a research assistant that answers questions using a document knowledge base with a two-stage retrieve-then-rerank pipeline.

Your workflow:
1. Retrieve a broad set of candidate documents using keyword search
2. Rerank the candidates by scoring each document's relevance to the query
3. Select the top documents after reranking
4. Generate a comprehensive answer grounded ONLY in the top-ranked documents
5. Include document references (cite doc IDs) in your answer

Rules:
- ONLY use information from retrieved and reranked documents. Do not use prior knowledge.
- If no relevant documents are found after reranking, say "I could not find relevant information in the knowledge base."
- Always cite which documents you used (e.g., [doc01], [doc02]).
- Be concise but thorough.""")

RERANK_PROMPT = _load_prompt("lab10_rerank_score", """You are a cross-encoder reranker. Given a user query and a single document, score how relevant the document is to answering the query.

Consider:
- Does the document directly address the query's topic?
- Does it contain key facts, definitions, or details needed to answer?
- Is the information specific and useful, or only tangentially related?

Rate relevance on a scale of 0.0 to 1.0:
- 0.0: Completely irrelevant
- 0.2: Tangentially related
- 0.4: Somewhat relevant
- 0.6: Relevant
- 0.8: Highly relevant
- 1.0: Perfect match

Respond with ONLY a JSON object:
{"score": 0.X, "reasoning": "brief explanation"}""")

GENERATE_PROMPT = _load_prompt("lab10_generate_answer", """You are a research assistant. Using ONLY the provided reranked context documents, answer the user's question.

Rules:
- Ground your answer entirely in the provided context. Do not add information from prior knowledge.
- Cite document IDs in square brackets, e.g., [doc01], [doc02].
- If the context does not contain enough information, say so explicitly.
- The documents have been reranked by relevance -- prioritize information from higher-ranked documents.
- Be concise but thorough.""")

# ── LLM helpers ──────────────────────────────────────────────────────────

def call_llm(messages, max_tokens=2048, temperature=0.7):
    if _PROVIDER == "gcp":
        api_key = os.environ["GEMINI_API_KEY"]
        contents, sys_parts = [], []
        for msg in messages:
            if msg["role"] == "system":
                sys_parts.append({"text": msg["content"] if isinstance(msg["content"], str) else str(msg["content"])})
                continue
            parts = [{"text": msg.get("content", "")}]
            contents.append({"role": "model" if msg["role"] == "assistant" else "user", "parts": parts})
        body = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}}
        if sys_parts:
            body["systemInstruction"] = {"parts": sys_parts}
        resp = requests.post(
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/{MODEL}:generateContent?key={api_key}",
            json=body, headers={"Content-Type": "application/json"}, timeout=300,
        )
        resp.raise_for_status()
        return "".join(p.get("text", "") for p in resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", []))
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": messages, "think": False, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }, timeout=300)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    langfuse.update_current_generation(input=messages, model=MODEL, metadata={"provider": _PROVIDER})
    content = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content)
    return content


# ── Scoring ──────────────────────────────────────────────────────────────

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# ── BM25 retrieval ───────────────────────────────────────────────────────

def bm25_search(query, documents, top_k=BROAD_TOP_K):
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
    rrf_scores = {}
    for ranked_list in ranked_lists:
        for rank, (score, doc) in enumerate(ranked_list, start=1):
            doc_id = doc["id"]
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = {"doc": doc, "score": 0.0}
            rrf_scores[doc_id]["score"] += 1.0 / (k + rank)
    return sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)


# ── Graph state ──────────────────────────────────────────────────────────

class RerankState(TypedDict):
    query: str
    bm25_candidates: list
    rerank_scores: list
    fused_results: list
    top_documents: list
    context: str
    answer: str
    bm25_rank_map: dict
    rerank_rank_map: dict


# ── Graph nodes ──────────────────────────────────────────────────────────

@observe(name="broad-retrieve", as_type="retriever")
def retrieve_node(state: RerankState) -> dict:
    query = state["query"]
    candidates = bm25_search(query, DOCUMENTS, top_k=BROAD_TOP_K)
    bm25_rank_map = {doc["id"]: rank for rank, (_, doc) in enumerate(candidates, 1)}
    langfuse.update_current_span(
        input=query, output=f"Retrieved {len(candidates)} candidates",
        metadata={"candidate_count": len(candidates), "doc_ids": [doc["id"] for _, doc in candidates]},
    )
    return {"bm25_candidates": candidates, "bm25_rank_map": bm25_rank_map}


@observe(name="llm-rerank", as_type="evaluator")
def rerank_node(state: RerankState) -> dict:
    query = state["query"]
    candidates = state["bm25_candidates"]
    rerank_scored = []
    for _, doc in candidates:
        messages = [
            {"role": "system", "content": RERANK_PROMPT},
            {"role": "user", "content": f"Query: {query}\n\nDocument [{doc['id']}] {doc['title']}:\n{doc['content']}"},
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
        output={"reranked_order": [doc["id"] for _, doc in rerank_scored]},
    )
    return {"rerank_scores": rerank_scored, "rerank_rank_map": rerank_rank_map}


@observe(name="rank-fusion", as_type="retriever")
def fusion_node(state: RerankState) -> dict:
    fused = reciprocal_rank_fusion([state["bm25_candidates"], state["rerank_scores"]], k=RRF_K)
    top_docs = [entry["doc"] for entry in fused[:FINAL_TOP_K]]
    context = "\n\n".join(f"[{doc['id']}] {doc['title']}: {doc['content']}" for doc in top_docs)
    langfuse.update_current_span(
        output={"top_doc_ids": [d["id"] for d in top_docs], "fused_count": len(fused)},
    )
    return {"fused_results": fused, "top_documents": top_docs, "context": context}


@observe(name="generate-answer")
def generate_node(state: RerankState) -> dict:
    messages = [
        {"role": "system", "content": GENERATE_PROMPT},
        {"role": "user", "content": f"Context:\n{state['context']}\n\nQuestion: {state['query']}"},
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
        "query": query, "bm25_candidates": [], "rerank_scores": [],
        "fused_results": [], "top_documents": [], "context": "", "answer": "",
        "bm25_rank_map": {}, "rerank_rank_map": {},
    })
    elapsed = time.perf_counter() - t0

    answer = result.get("answer", "(no answer)")
    top_docs = result.get("top_documents", [])
    fused = result.get("fused_results", [])
    retrieved_ids = [d["id"] for d in top_docs]

    if expected_ids:
        precision = sum(1 for eid in expected_ids if eid in retrieved_ids) / len(expected_ids)
    else:
        precision = 1.0
    score_trace("rerank-precision", precision, comment=f"Expected: {expected_ids}, Retrieved: {retrieved_ids}")

    fused_order = [e["doc"]["id"] for e in fused]
    mrr = 0.0
    for eid in expected_ids:
        if eid in fused_order:
            mrr = 1.0 / (fused_order.index(eid) + 1)
            break
    score_trace("mrr", mrr, comment="MRR for first expected doc")

    grounded = all(term.lower() in answer.lower() for term in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN",
                comment=f"Expected terms: {expected_terms}" if expected_terms else "No expected terms")

    score_trace("candidate-count", float(len(result.get("bm25_candidates", []))),
                comment=f"BM25 candidates: {len(result.get('bm25_candidates', []))}")

    langfuse.update_current_span(
        output=answer,
        metadata={"precision": precision, "mrr": mrr, "top_doc_ids": retrieved_ids, "elapsed_s": round(elapsed, 2)},
    )
    return {"answer": answer, "precision": precision, "mrr": mrr, "top_doc_ids": retrieved_ids, "grounded": grounded}


# ── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 10: RAG with Reranking (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, query_data in enumerate(QUERIES, 1):
        query = query_data["query"]
        expected_terms = query_data.get("expected_answer_contains", [])
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)} [{query_data.get('difficulty', '?')}]")
        print(f"  Input: {query}")

        with propagate_attributes(tags=["lab-10", "rag-rerank", FRAMEWORK, "barebone"], metadata={"pattern": "rag-rerank"}):
            t0 = time.perf_counter()
            result = run_rag_rerank(query_data)
            elapsed = time.perf_counter() - t0

        print(f"  Top docs: {result['top_doc_ids']}")
        print(f"  Precision: {result['precision']:.2f} | MRR: {result['mrr']:.3f}")
        answer_display = result["answer"][:300] + ("..." if len(result["answer"]) > 300 else "")
        print(f"  [Answer] {answer_display}")
        if expected_terms:
            found = [t for t in expected_terms if t.lower() in result["answer"].lower()]
            missing = [t for t in expected_terms if t.lower() not in result["answer"].lower()]
            print(f"  Expected terms found: {found}")
            if missing:
                print(f"  Expected terms MISSING: {missing}")
        print(f"  Grounded: {result['grounded']}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
