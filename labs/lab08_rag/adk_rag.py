"""
Lab 08 - RAG Agent (Google ADK)

Corrective RAG with Google ADK LlmAgent:
  1. search_documents tool uses BM25 keyword retrieval.
  2. evaluate_relevance tool scores retrieved chunks via LLM.
  3. LlmAgent loop handles the retrieve-evaluate-refine cycle.
"""

import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_adk_model, run_adk_agent_sync, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from google.adk.agents import LlmAgent
from prompt_loader import load_prompt, load_user_inputs

_lab08_data = load_user_inputs("lab08_rag.json")
DOCUMENTS = _lab08_data["documents"]
QUERIES = _lab08_data["queries"]
FRAMEWORK = "google-adk"

EVALUATE_PROMPT = load_prompt("lab08_evaluate_relevance.txt")


def _bm25_search(query, documents, top_k=3):
    query_terms = set(query.lower().split())
    scores = []
    for doc in documents:
        text = doc["content"].lower()
        score = sum(min(text.count(term), 3) for term in query_terms if len(term) > 2)
        if score > 0:
            scores.append((score, doc))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scores[:top_k]]


def search_documents(query: str) -> str:
    """Search the document knowledge base using keyword retrieval.

    Args:
        query: The search query to find relevant documents.

    Returns:
        Matching document chunks with IDs, titles, and content.
    """
    docs = _bm25_search(query, DOCUMENTS)
    if not docs:
        return "No documents matched the query."
    return "\n\n".join(f"[{d['id']}] {d['title']}: {d['content']}" for d in docs)


def evaluate_relevance(query: str, context: str) -> str:
    """Evaluate how relevant the retrieved context is to the query.

    Args:
        query: The original user question.
        context: The retrieved document text to evaluate.

    Returns:
        JSON with relevance score, reasoning, and missing information.
    """
    return traced_llm_call(
        [{"role": "system", "content": EVALUATE_PROMPT},
         {"role": "user", "content": f"Query: {query}\n\nRetrieved chunks:\n{context}"}],
        temperature=0.1,
    )


model = get_adk_model()
agent = LlmAgent(
    name="rag_agent",
    model=model,
    instruction=load_prompt("lab08_rag_system.txt"),
    tools=[search_documents, evaluate_relevance],
)


@observe(name="rag-agent", as_type="agent")
def run_rag(query_data: dict) -> dict:
    query = query_data["query"]
    expected_terms = query_data.get("expected_answer_contains", [])

    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "rag", "framework": FRAMEWORK, "difficulty": query_data.get("difficulty")},
    )

    prompt = (
        f"Answer this question by searching the knowledge base, evaluating relevance, "
        f"and refining your search if needed (max 2 refinements). Cite document IDs. "
        f"Ground your answer ONLY in retrieved documents.\n\nQuestion: {query}"
    )
    answer = run_adk_agent_sync(agent, prompt, app_name="lab08-rag")

    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN",
                comment=f"Expected terms: {expected_terms}" if expected_terms else "No expected terms")

    langfuse.update_current_span(output=answer, metadata={"pattern": "rag"})
    return {"answer": answer, "grounded": grounded}


if __name__ == "__main__":
    print_header(8, "RAG Agent", FRAMEWORK)

    for i, query_data in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)} [{query_data.get('difficulty', '?')}]")
        print(f"  Input: {query_data['query']}")

        with propagate_attributes(tags=["lab-08", "rag", FRAMEWORK], metadata={"pattern": "rag"}):
            with Timer("rag"):
                result = run_rag(query_data)

        print_result("Answer", result["answer"])
        print(f"  Grounded: {result['grounded']}")

    print_footer()
