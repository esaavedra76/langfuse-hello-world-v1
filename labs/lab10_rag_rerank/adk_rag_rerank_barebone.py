"""
Lab 10 - RAG with Reranking (Google ADK) [BAREBONE]

Two-stage retrieve-then-rerank pipeline (BM25 + LLM cross-encoder + RRF)
exposed as a single tool to a Google ADK LlmAgent. Self-contained.
"""

import asyncio
import json
import os
import re
import sys
import time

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
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

DOCUMENTS = [
    {"id": "D01", "title": "Python", "content": "Python is a high-level programming language created by Guido van Rossum in 1991."},
    {"id": "D02", "title": "Docker", "content": "Docker is a containerization platform first released in 2013."},
    {"id": "D03", "title": "Kubernetes", "content": "Kubernetes is an open-source container orchestration system originally developed by Google."},
    {"id": "D04", "title": "Rust", "content": "Rust is a systems programming language focused on memory safety without a garbage collector."},
    {"id": "D05", "title": "Langfuse", "content": "Langfuse is an open-source observability platform for LLM applications."},
    {"id": "D06", "title": "Go", "content": "Go is a statically typed compiled language developed at Google."},
]

QUERIES = [
    {"query": "Who created Python and in what year?", "expected_doc_ids": ["D01"], "expected_answer_contains": ["Guido", "1991"]},
    {"query": "Which container orchestration system was developed by Google?", "expected_doc_ids": ["D03"], "expected_answer_contains": ["Kubernetes"]},
]

RERANK_PROMPT = _load_prompt("lab10_rerank_score", 'Score relevance of this document to the query from 0.0 to 1.0. Output JSON: {"score": <float>}')
SYSTEM_PROMPT = _load_prompt("lab10_rerank_system", "You are a RAG agent with reranking. Use search_and_rerank once for each user question. Ground answers only in retrieved docs and cite document IDs.")

FRAMEWORK = "google-adk"
BROAD_TOP_K = 8
FINAL_TOP_K = 3
RRF_K = 60

_last_rerank_info: dict = {}


def call_llm(messages, max_tokens=2048, temperature=0.7):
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


def _bm25_search(query, documents, top_k=BROAD_TOP_K):
    terms = set(query.lower().split())
    scored = []
    for doc in documents:
        text = doc["content"].lower()
        s = sum(min(text.count(t), 3) for t in terms if len(t) > 2)
        if s > 0:
            scored.append((s, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


def _rrf(ranked_lists, k=RRF_K):
    out = {}
    for lst in ranked_lists:
        for rank, (_, doc) in enumerate(lst, start=1):
            d = doc["id"]
            out.setdefault(d, {"doc": doc, "score": 0.0})
            out[d]["score"] += 1.0 / (k + rank)
    return sorted(out.values(), key=lambda x: x["score"], reverse=True)


def search_and_rerank(query: str) -> str:
    """Search and rerank the knowledge base.

    Args:
        query: The search query.
    """
    global _last_rerank_info
    bm25 = _bm25_search(query, DOCUMENTS)
    if not bm25:
        _last_rerank_info = {"top_ids": [], "fused_order": []}
        return "No documents matched the query."

    rerank = []
    for _, doc in bm25:
        c = traced_llm_call(
            [{"role": "system", "content": RERANK_PROMPT},
             {"role": "user", "content": f"Query: {query}\n\nDocument [{doc['id']}] {doc['title']}:\n{doc['content']}"}],
            temperature=0.1,
        )
        score = 0.3
        m = re.search(r'\{[^}]+\}', c)
        if m:
            try:
                score = float(json.loads(m.group()).get("score", 0.0))
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
        rerank.append((score, doc))
    rerank.sort(key=lambda x: x[0], reverse=True)

    fused = _rrf([bm25, rerank])
    top = [e["doc"] for e in fused[:FINAL_TOP_K]]
    _last_rerank_info = {"top_ids": [d["id"] for d in top], "fused_order": [e["doc"]["id"] for e in fused]}
    return "\n\n".join(f"[{d['id']}] {d['title']}: {d['content']}" for d in top)


model = LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA_BASE)
agent = LlmAgent(
    name="rag_rerank_agent",
    model=model,
    instruction=SYSTEM_PROMPT,
    tools=[search_and_rerank],
)


def run_agent(agent, text: str, *, app: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name=app)

    async def _run():
        session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
        content = types.Content(role="user", parts=[types.Part(text=text)])
        out = ""
        async for event in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
            if event.is_final_response() and event.content and event.content.parts:
                out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


@observe(name="rag-rerank-agent", as_type="agent")
def run_rag_rerank(qd: dict) -> dict:
    global _last_rerank_info
    _last_rerank_info = {}

    query = qd["query"]
    expected_ids = qd.get("expected_doc_ids", [])
    expected_terms = qd.get("expected_answer_contains", [])

    langfuse.update_current_span(input=query, metadata={"pattern": "rag-rerank", "framework": FRAMEWORK})

    t0 = time.perf_counter()
    prompt = f"Answer using search_and_rerank. Cite document IDs.\n\nQuestion: {query}"
    answer = run_agent(agent, prompt, app="lab10-barebone")
    elapsed = time.perf_counter() - t0

    top_ids = _last_rerank_info.get("top_ids", [])
    precision = (sum(1 for eid in expected_ids if eid in top_ids) / len(expected_ids)) if expected_ids else 1.0
    score_trace("rerank-precision", precision)

    fused = _last_rerank_info.get("fused_order", [])
    mrr = 0.0
    for eid in expected_ids:
        if eid in fused:
            mrr = 1.0 / (fused.index(eid) + 1)
            break
    score_trace("mrr", mrr)

    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN")

    langfuse.update_current_span(output=answer, metadata={"top_doc_ids": top_ids, "elapsed_s": round(elapsed, 2)})
    return {"answer": answer, "precision": precision, "mrr": mrr, "top_doc_ids": top_ids, "grounded": grounded}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 10: RAG with Reranking (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, qd in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}  Q{i}: {qd['query']}")
        with propagate_attributes(tags=["lab-10", "rag-rerank", FRAMEWORK, "barebone"]):
            r = run_rag_rerank(qd)
        print(f"  Top docs: {r['top_doc_ids']} | Precision: {r['precision']:.2f} | MRR: {r['mrr']:.3f}")
        print(f"  [Answer] {r['answer'][:300]}")

    langfuse.flush()
    print("=" * 70)
