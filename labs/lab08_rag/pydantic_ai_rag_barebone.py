"""
Lab 08 - RAG Agent (Pydantic AI) [BAREBONE]

Retrieval-Augmented Generation with Corrective RAG:
  1. Search documents via BM25 keyword retrieval (tool)
  2. Evaluate relevance of retrieved context (tool)
  3. Agent's ReAct loop handles the retrieve-evaluate-refine cycle
  4. Generate a grounded answer citing document IDs

Self-contained script -- no imports from shared project modules.
Uses Pydantic AI Agent with Langfuse tracing.
"""

import os, sys, json, time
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
from pydantic_ai import Agent, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

# ── Test data ────────────────────────────────────────────────────────────

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab08_rag.json")
with open(_data_path, encoding="utf-8") as f:
    _lab08_data = json.load(f)
DOCUMENTS = _lab08_data["documents"]
QUERIES = _lab08_data["queries"]

FRAMEWORK = "pydantic-ai"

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


# ── Framework setup ──────────────────────────────────────────────────────

model = OpenAIChatModel(MODEL, provider=OllamaProvider(base_url=f"{OLLAMA_BASE.rstrip('/')}/v1"))
settings = ModelSettings(max_tokens=2048, temperature=0.7)

agent = Agent(
    model,
    system_prompt=SYSTEM_PROMPT,
)


@agent.tool_plain
def search_documents(query: str) -> str:
    """Search the document knowledge base using keyword retrieval. Returns the top matching document chunks with their IDs and content. Use this to find information relevant to the user's question. You may call this multiple times with different queries to improve results."""
    docs = bm25_search(query, DOCUMENTS)
    if not docs:
        return "No documents matched the query."
    result_parts = []
    for doc in docs:
        result_parts.append(f"[{doc['id']}] {doc['title']}: {doc['content']}")
    return "\n\n".join(result_parts)


@agent.tool_plain
def evaluate_relevance(query: str, context: str) -> str:
    """Evaluate how relevant the retrieved document context is to the user's query. Returns a JSON object with score (0.0-1.0), reasoning, and what information is missing. If score < 0.5, consider refining your search query and searching again."""
    messages = [
        {"role": "system", "content": EVALUATE_PROMPT},
        {"role": "user", "content": f"Query: {query}\n\nRetrieved chunks:\n{context}"},
    ]
    return traced_llm_call(messages, temperature=0.1)


# ── Tool-call counter ────────────────────────────────────────────────────

def _count_tool_calls(result) -> dict:
    """Extract tool call info from the agent's message history."""
    search_count = 0
    eval_count = 0
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                if part.tool_name == "search_documents":
                    search_count += 1
                elif part.tool_name == "evaluate_relevance":
                    eval_count += 1
    return {"search_count": search_count, "eval_count": eval_count}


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
    result = agent.run_sync(
        f"Answer this question by searching the knowledge base, evaluating relevance, "
        f"and refining your search if needed (max 2 refinements). "
        f"Cite document IDs in your answer.\n\nQuestion: {query}",
        model_settings=settings,
    )
    elapsed = time.perf_counter() - t0

    answer = result.output or "(no answer)"
    tool_info = _count_tool_calls(result)
    iterations = max(0, tool_info["search_count"] - 1)

    # Score: retrieval-relevance (NUMERIC)
    relevance = 1.0 if tool_info["search_count"] > 0 and tool_info["eval_count"] > 0 else 0.5
    score_trace(
        "retrieval-relevance", relevance,
        comment=f"Searches: {tool_info['search_count']}, Evals: {tool_info['eval_count']}",
    )

    # Score: answer-grounded (BOOLEAN)
    grounded = all(term.lower() in answer.lower() for term in expected_terms) if expected_terms else True
    score_trace(
        "answer-grounded", grounded,
        data_type="BOOLEAN",
        comment=f"Expected terms found: {expected_terms}" if expected_terms else "No expected terms",
    )

    # Score: retrieval-iterations (NUMERIC)
    score_trace(
        "retrieval-iterations", float(iterations),
        comment=f"Query refinement iterations: {iterations}",
    )

    # Score: chunk-count (NUMERIC)
    score_trace(
        "chunk-count", float(tool_info["search_count"]),
        comment=f"Search tool called {tool_info['search_count']} time(s)",
    )

    langfuse.update_current_span(
        output=answer,
        metadata={
            "tool_calls": tool_info,
            "iterations": iterations,
            "elapsed_s": round(elapsed, 2),
        },
    )

    return {
        "answer": answer,
        "iterations": iterations,
        "tool_calls": tool_info,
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

        print(f"  Tool calls: {result['tool_calls']} | Iterations: {result['iterations']}")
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
