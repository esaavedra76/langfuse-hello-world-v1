"""
Lab 08 - RAG Agent (LangGraph) [BAREBONE]

Retrieval-Augmented Generation with Corrective RAG:
  1. Retrieve relevant documents via BM25 keyword search
  2. Evaluate relevance of retrieved context
  3. If relevance < 0.5, refine query and re-retrieve (max 2 refinements)
  4. Generate a grounded answer citing document IDs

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
    """Load prompt from Langfuse if PROMPT_SOURCE=langfuse, else use default."""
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

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab08_rag.json")
with open(_data_path, encoding="utf-8") as f:
    _lab08_data = json.load(f)
DOCUMENTS = _lab08_data["documents"]
QUERIES = _lab08_data["queries"]

FRAMEWORK = "langgraph"
MAX_REFINEMENTS = 2

# ── Inline prompts ───────────────────────────────────────────────────────

SYSTEM_PROMPT = _load_prompt("lab08_rag_system", """You are a research assistant that answers questions using a document knowledge base.

Your workflow:
1. Search the document knowledge base for relevant information
2. Evaluate whether the retrieved documents are relevant to the question
3. If the retrieved context is insufficient, refine your search query and try again (max 2 refinements)
4. Generate a comprehensive answer grounded ONLY in the retrieved documents
5. Include document references (cite doc IDs) in your answer

Rules:
- ONLY use information from retrieved documents. Do not use prior knowledge.
- If no relevant documents are found, say "I could not find relevant information in the knowledge base."
- Always cite which documents you used (e.g., [doc01], [doc02])
- Be concise but thorough.""")

EVALUATE_PROMPT = _load_prompt("lab08_evaluate_relevance", """You are a relevance evaluator. Given a user query and a set of retrieved document chunks, evaluate how relevant the chunks are to answering the query.

Rate the relevance on a scale of 0.0 to 1.0:
- 0.0: Completely irrelevant -- none of the chunks address the query
- 0.3: Marginally relevant -- some tangential information
- 0.5: Partially relevant -- some useful information but key details missing
- 0.7: Mostly relevant -- good coverage but could be better
- 1.0: Highly relevant -- the chunks fully address the query

Respond with ONLY a JSON object:
{"score": 0.X, "reasoning": "brief explanation", "missing": "what information is still needed or empty string"}""")

GENERATE_PROMPT = _load_prompt("lab08_generate_answer", """You are a research assistant. Using ONLY the provided context documents, answer the user's question.

Rules:
- Ground your answer entirely in the provided context. Do not add information from prior knowledge.
- Cite document IDs in square brackets, e.g., [doc01], [doc02].
- If the context does not contain enough information, say so explicitly.
- Be concise but thorough. Cover all aspects of the question that the context supports.""")

# ── LLM helpers ──────────────────────────────────────────────────────────


def call_llm(messages, max_tokens=2048, temperature=0.7):
    """Call the LLM -- auto-detects provider from LLM_PROVIDER."""
    if _PROVIDER == "gcp":
        api_key = os.environ["GEMINI_API_KEY"]
        contents, sys_parts = [], []
        for msg in messages:
            if msg["role"] == "system":
                sys_parts.append({"text": msg["content"] if isinstance(msg["content"], str) else str(msg["content"])})
                continue
            parts = []
            c = msg.get("content", "")
            if isinstance(c, str):
                parts.append({"text": c})
            for img in msg.get("images", []):
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": img}})
            if parts:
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
    # Default: Ollama native API
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": messages, "think": False, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }, timeout=300)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    """Langfuse-traced LLM call -- logs input, output, model, and token usage."""
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
        metadata={"provider": _PROVIDER},
    )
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

def bm25_search(query, documents, top_k=3):
    """Simple BM25-style keyword retrieval."""
    query_terms = set(query.lower().split())
    scores = []
    for doc in documents:
        text = doc["content"].lower()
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
        json_match = re.search(r'\{[^}]+\}', content)
        if json_match:
            parsed = json.loads(json_match.group())
            score = float(parsed.get("score", 0.0))
    except (json.JSONDecodeError, ValueError, TypeError):
        try:
            score = float(content.strip())
        except ValueError:
            score = 0.3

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

    # Score: answer-grounded (BOOLEAN)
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
    print("=" * 70)
    print("  Lab 08: RAG Agent (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, query_data in enumerate(QUERIES, 1):
        query = query_data["query"]
        expected_terms = query_data.get("expected_answer_contains", [])
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)} [{query_data.get('difficulty', '?')}]")
        print(f"  Input: {query}")

        with propagate_attributes(tags=["lab-08", "rag", FRAMEWORK, "barebone"], metadata={"pattern": "rag"}):
            t0 = time.perf_counter()
            result = run_rag(query_data)
            elapsed = time.perf_counter() - t0

        print(f"  Retrieved docs: {result['doc_ids']}")
        print(f"  Relevance: {result['relevance_score']:.2f} | Iterations: {result['iterations']}")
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
