"""
Lab 10 - RAG with Reranking (Pydantic AI) [BAREBONE]

Two-stage retrieve-then-rerank pipeline:
  1. Broad BM25 retrieval (top-8 candidates) via tool
  2. LLM cross-encoder reranking via tool
  3. Reciprocal Rank Fusion to combine BM25 + rerank scores
  4. Agent generates a grounded answer citing document IDs

Self-contained script -- no imports from shared project modules.
Uses Pydantic AI Agent with raw Ollama HTTP calls and Langfuse tracing.
"""

import os, sys, json, re, time
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()

def _load_prompt(name: str, default: str) -> str:
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            return langfuse.get_prompt(name).prompt
        except Exception:
            pass
    return default

_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

import requests
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel

# ── Model setup ──────────────────────────────────────────────────────────

if _PROVIDER == "ollama":
    from pydantic_ai.providers.ollama import OllamaProvider
    _pyd_model = OpenAIChatModel(MODEL, provider=OllamaProvider(base_url=f"{OLLAMA_BASE.rstrip('/')}/v1"))
elif _PROVIDER == "gcp":
    from pydantic_ai.providers.openai import OpenAIProvider
    _pyd_model = OpenAIChatModel(MODEL, provider=OpenAIProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=os.environ["GEMINI_API_KEY"],
    ))
else:
    from pydantic_ai.providers.openai import OpenAIProvider
    _pyd_model = OpenAIChatModel(MODEL, provider=OpenAIProvider())

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab10_rag_rerank.json")
with open(_data_path, encoding="utf-8") as f:
    _lab10_data = json.load(f)
DOCUMENTS = _lab10_data["documents"]
QUERIES = _lab10_data["queries"]

FRAMEWORK = "pydantic-ai"
BROAD_TOP_K = 8
FINAL_TOP_K = 3
RRF_K = 60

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

Rate relevance on a scale of 0.0 to 1.0.

Respond with ONLY a JSON object:
{"score": 0.X, "reasoning": "brief explanation"}""")

GENERATE_PROMPT = _load_prompt("lab10_generate_answer", """You are a research assistant. Using ONLY the provided reranked context documents, answer the user's question.

Rules:
- Ground your answer entirely in the provided context. Do not add information from prior knowledge.
- Cite document IDs in square brackets, e.g., [doc01], [doc02].
- If the context does not contain enough information, say so explicitly.
- Be concise but thorough.""")


# ── LLM helpers ──────────────────────────────────────────────────────────

def call_llm(messages, max_tokens=2048, temperature=0.7):
    if _PROVIDER == "gcp":
        api_key = os.environ["GEMINI_API_KEY"]
        contents, sys_parts = [], []
        for msg in messages:
            if msg["role"] == "system":
                sys_parts.append({"text": msg["content"]})
                continue
            contents.append({"role": "model" if msg["role"] == "assistant" else "user", "parts": [{"text": msg.get("content", "")}]})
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


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# ── BM25 + RRF ──────────────────────────────────────────────────────────

def bm25_search(query, documents, top_k=BROAD_TOP_K):
    query_terms = set(query.lower().split())
    scores = []
    for doc in documents:
        text = doc["content"].lower()
        score = sum(min(text.count(term), 3) for term in query_terms if len(term) > 2)
        if score > 0:
            scores.append((score, doc))
    scores.sort(key=lambda x: x[0], reverse=True)
    return scores[:top_k]


def reciprocal_rank_fusion(ranked_lists, k=RRF_K):
    rrf_scores = {}
    for ranked_list in ranked_lists:
        for rank, (score, doc) in enumerate(ranked_list, start=1):
            doc_id = doc["id"]
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = {"doc": doc, "score": 0.0}
            rrf_scores[doc_id]["score"] += 1.0 / (k + rank)
    return sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)


_last_rerank_info = {}

# ── Agent ────────────────────────────────────────────────────────────────

agent = Agent(_pyd_model, system_prompt=SYSTEM_PROMPT)

@agent.tool_plain
def search_and_rerank(query: str) -> str:
    """Search the document knowledge base using broad keyword retrieval, then rerank each candidate using an LLM cross-encoder. Returns the top documents after Reciprocal Rank Fusion."""
    global _last_rerank_info
    bm25_results = bm25_search(query, DOCUMENTS, top_k=BROAD_TOP_K)
    if not bm25_results:
        _last_rerank_info = {"bm25_count": 0, "top_ids": [], "fused_order": []}
        return "No documents matched the query."
    rerank_scored = []
    for _, doc in bm25_results:
        messages = [
            {"role": "system", "content": RERANK_PROMPT},
            {"role": "user", "content": f"Query: {query}\n\nDocument [{doc['id']}] {doc['title']}:\n{doc['content']}"},
        ]
        content = traced_llm_call(messages, temperature=0.1)
        score = 0.0
        try:
            m = re.search(r'\{[^}]+\}', content)
            if m:
                score = float(json.loads(m.group()).get("score", 0.0))
        except (json.JSONDecodeError, ValueError, TypeError):
            score = 0.3
        rerank_scored.append((score, doc))
    rerank_scored.sort(key=lambda x: x[0], reverse=True)
    fused = reciprocal_rank_fusion([bm25_results, rerank_scored], k=RRF_K)
    top_docs = [e["doc"] for e in fused[:FINAL_TOP_K]]
    _last_rerank_info = {
        "bm25_count": len(bm25_results), "top_ids": [d["id"] for d in top_docs],
        "fused_order": [e["doc"]["id"] for e in fused],
    }
    return "\n\n".join(f"[{d['id']}] {d['title']}: {d['content']}" for d in top_docs)


# ── Entry point ──────────────────────────────────────────────────────────

@observe(name="rag-rerank-agent", as_type="agent")
def run_rag_rerank(query_data: dict) -> dict:
    global _last_rerank_info
    _last_rerank_info = {}
    query = query_data["query"]
    expected_ids = query_data.get("expected_doc_ids", [])
    expected_terms = query_data.get("expected_answer_contains", [])
    langfuse.update_current_span(input=query, metadata={"pattern": "rag-rerank", "framework": FRAMEWORK, "difficulty": query_data.get("difficulty")})

    from pydantic_ai import ModelSettings
    t0 = time.perf_counter()
    result = agent.run_sync(
        f"Answer this question by searching and reranking the knowledge base. Cite document IDs.\n\nQuestion: {query}",
        model_settings=ModelSettings(max_tokens=2048, temperature=0.7),
    )
    elapsed = time.perf_counter() - t0

    answer = result.output or "(no answer)"
    top_ids = _last_rerank_info.get("top_ids", [])
    fused_order = _last_rerank_info.get("fused_order", [])

    precision = sum(1 for eid in expected_ids if eid in top_ids) / len(expected_ids) if expected_ids else 1.0
    score_trace("rerank-precision", precision, comment=f"Expected: {expected_ids}, Retrieved: {top_ids}")

    mrr = 0.0
    for eid in expected_ids:
        if eid in fused_order:
            mrr = 1.0 / (fused_order.index(eid) + 1)
            break
    score_trace("mrr", mrr, comment="MRR for first expected doc")

    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN", comment=f"Expected terms: {expected_terms}" if expected_terms else "No expected terms")
    score_trace("candidate-count", float(_last_rerank_info.get("bm25_count", 0)), comment=f"BM25 candidates: {_last_rerank_info.get('bm25_count', 0)}")

    langfuse.update_current_span(output=answer, metadata={"precision": precision, "mrr": mrr, "top_doc_ids": top_ids, "elapsed_s": round(elapsed, 2)})
    return {"answer": answer, "precision": precision, "mrr": mrr, "top_doc_ids": top_ids, "grounded": grounded}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 10: RAG with Reranking (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, qd in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)} [{qd.get('difficulty', '?')}]")
        print(f"  Input: {qd['query']}")
        with propagate_attributes(tags=["lab-10", "rag-rerank", FRAMEWORK, "barebone"], metadata={"pattern": "rag-rerank"}):
            result = run_rag_rerank(qd)
        print(f"  Top docs: {result['top_doc_ids']}")
        print(f"  Precision: {result['precision']:.2f} | MRR: {result['mrr']:.3f}")
        answer_display = result["answer"][:300] + ("..." if len(result["answer"]) > 300 else "")
        print(f"  [Answer] {answer_display}")
        print(f"  Grounded: {result['grounded']}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
