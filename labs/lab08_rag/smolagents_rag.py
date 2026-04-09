"""
Lab 08 - RAG Agent (smolagents)

Retrieval-Augmented Generation with Corrective RAG:
  1. Search documents via BM25 keyword retrieval (tool)
  2. Evaluate relevance of retrieved context (tool)
  3. Agent's ToolCallingAgent loop handles retrieve-evaluate-refine cycle
  4. Generate a grounded answer citing document IDs

Uses smolagents ToolCallingAgent with Langfuse tracing.
"""

import sys, os, json, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    get_smolagents_model,
    score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool
from prompt_loader import load_prompt, load_user_inputs

_lab08_data = load_user_inputs("lab08_rag.json")
DOCUMENTS = _lab08_data["documents"]
QUERIES = _lab08_data["queries"]
FRAMEWORK = "smolagents"

SYSTEM_PROMPT = load_prompt("lab08_rag_system.txt")
EVALUATE_PROMPT = load_prompt("lab08_evaluate_relevance.txt")
GENERATE_PROMPT = load_prompt("lab08_generate_answer.txt")

sm_model = get_smolagents_model()


# ── BM25 retrieval ───────────────────────────────────────────────────────

def _bm25_search(query, documents, top_k=3):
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


# ── Tools ────────────────────────────────────────────────────────────────

@tool
def search_documents(query: str) -> str:
    """Search the document knowledge base using keyword retrieval. Returns the top matching document chunks with their IDs and content. Use this to find information relevant to the user's question. You may call this multiple times with different queries to improve results.

    Args:
        query: The search query to find relevant documents.

    Returns:
        Matching document chunks with IDs, titles, and content.
    """
    docs = _bm25_search(query, DOCUMENTS)
    if not docs:
        return "No documents matched the query."
    result_parts = []
    for doc in docs:
        result_parts.append(f"[{doc['id']}] {doc['title']}: {doc['content']}")
    return "\n\n".join(result_parts)


@tool
def evaluate_relevance(query: str, context: str) -> str:
    """Evaluate how relevant the retrieved document context is to the user's query. Returns a JSON object with score (0.0-1.0), reasoning, and what information is missing. If score < 0.5, consider refining your search query and searching again.

    Args:
        query: The original user question.
        context: The retrieved document text to evaluate.

    Returns:
        JSON with relevance score, reasoning, and missing information.
    """
    messages = [
        {"role": "system", "content": EVALUATE_PROMPT},
        {"role": "user", "content": f"Query: {query}\n\nRetrieved chunks:\n{context}"},
    ]
    return traced_llm_call(messages, temperature=0.1)


# ── Agent ────────────────────────────────────────────────────────────────

agent = ToolCallingAgent(
    tools=[search_documents, evaluate_relevance],
    model=sm_model,
    max_steps=8,
)


# ── Tool-call extractor ──────────────────────────────────────────────────

def _get_tools_used(agent_obj) -> dict:
    """Inspect the agent's step log to find which tools were called."""
    search_count = 0
    eval_count = 0
    for step in agent_obj.memory.steps:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                if tc.name == "search_documents":
                    search_count += 1
                elif tc.name == "evaluate_relevance":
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
    result = agent.run(
        f"Answer this question by searching the knowledge base, evaluating relevance, "
        f"and refining your search if needed (max 2 refinements). "
        f"Cite document IDs in your answer. Ground your answer ONLY in retrieved documents.\n\n"
        f"Question: {query}"
    )
    elapsed = time.perf_counter() - t0

    answer = str(result) if result else "(no answer)"
    tool_info = _get_tools_used(agent)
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

        print(f"  Tool calls: {result['tool_calls']} | Iterations: {result['iterations']}")
        print_result("Answer", result["answer"])
        if expected_terms:
            found = [t for t in expected_terms if t.lower() in result["answer"].lower()]
            missing = [t for t in expected_terms if t.lower() not in result["answer"].lower()]
            print(f"  Expected terms found: {found}")
            if missing:
                print(f"  Expected terms MISSING: {missing}")
        print(f"  Grounded: {result['grounded']}")

    print_footer()
