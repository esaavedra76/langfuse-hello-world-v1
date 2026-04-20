"""
Lab 08 - RAG Agent (Google ADK) [BAREBONE]

Corrective RAG loop: BM25 retrieval + LLM-based relevance evaluation, driven by
Google ADK LlmAgent. Self-contained — no imports from shared project modules.
"""

import asyncio
import os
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
]

QUERIES = [
    {"query": "Who created Python and in what year?", "expected_answer_contains": ["Guido", "1991"]},
    {"query": "What is Langfuse used for?", "expected_answer_contains": ["observability"]},
]

EVALUATE_PROMPT = _load_prompt("lab08_evaluate_relevance", "You evaluate retrieval relevance. Return JSON: {\"score\": 0.0-1.0, \"reason\": \"...\", \"missing\": \"...\"}")
RAG_SYSTEM_PROMPT = _load_prompt("lab08_rag_system", "You are a RAG agent. Use search_documents and evaluate_relevance tools to find and verify relevant information. Cite document IDs in your final answer. Ground your answer only in retrieved documents.")

FRAMEWORK = "google-adk"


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


def _bm25_search(query, documents, top_k=3):
    query_terms = set(query.lower().split())
    scores = []
    for doc in documents:
        text = doc["content"].lower()
        score = sum(min(text.count(t), 3) for t in query_terms if len(t) > 2)
        if score > 0:
            scores.append((score, doc))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scores[:top_k]]


def search_documents(query: str) -> str:
    """Search the document knowledge base using keyword retrieval.

    Args:
        query: The search query to find relevant documents.
    """
    docs = _bm25_search(query, DOCUMENTS)
    if not docs:
        return "No documents matched the query."
    return "\n\n".join(f"[{d['id']}] {d['title']}: {d['content']}" for d in docs)


def evaluate_relevance(query: str, context: str) -> str:
    """Evaluate how relevant the retrieved context is to the query.

    Args:
        query: The original user question.
        context: The retrieved document text.
    """
    return traced_llm_call(
        [{"role": "system", "content": EVALUATE_PROMPT},
         {"role": "user", "content": f"Query: {query}\n\nRetrieved chunks:\n{context}"}],
        temperature=0.1,
    )


model = LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA_BASE)
agent = LlmAgent(
    name="rag_agent",
    model=model,
    instruction=RAG_SYSTEM_PROMPT,
    tools=[search_documents, evaluate_relevance],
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


@observe(name="rag-agent", as_type="agent")
def run_rag(query_data: dict) -> dict:
    query = query_data["query"]
    expected_terms = query_data.get("expected_answer_contains", [])

    langfuse.update_current_span(input=query, metadata={"pattern": "rag", "framework": FRAMEWORK})

    t0 = time.perf_counter()
    prompt = (f"Answer this question by searching the knowledge base and evaluating relevance. "
              f"Cite document IDs. Ground answer only in retrieved docs.\n\nQuestion: {query}")
    answer = run_agent(agent, prompt, app="lab08-barebone")
    elapsed = time.perf_counter() - t0

    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN",
                comment=f"Expected: {expected_terms}")

    langfuse.update_current_span(output=answer, metadata={"elapsed_s": round(elapsed, 2)})
    return {"answer": answer, "grounded": grounded}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 08: RAG Agent (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, qd in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}  Q{i}: {qd['query']}")
        with propagate_attributes(tags=["lab-08", "rag", FRAMEWORK, "barebone"]):
            r = run_rag(qd)
        print(f"  [Answer] {r['answer'][:300]}")
        print(f"  Grounded: {r['grounded']}")

    langfuse.flush()
    print("=" * 70)
