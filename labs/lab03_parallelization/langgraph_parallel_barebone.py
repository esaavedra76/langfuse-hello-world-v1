"""
Lab 03 - Parallelization - Barebone (LangGraph)

Inline workflow with shared provider configuration.
Fan-out from START to 3 parallel analysis nodes, fan-in to an
aggregator node, then END.

Uses raw HTTP requests to Ollama for LLM calls.
"""

import os, sys, time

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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from labs._lab_common import MODEL, get_provider, traced_llm_call

_PROVIDER = get_provider()

FRAMEWORK = "langgraph"

# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------
REVIEWS = [
    "The laptop's battery life is incredible - easily 12+ hours. The keyboard feels great too. However, the webcam quality is terrible and the speakers are tinny. For the price, I expected better audio.",
    "Fast shipping and the product looks exactly like the photos. Setup was a breeze. The companion app needs work though - it crashes frequently and the UI is confusing.",
]

# ---------------------------------------------------------------------------
# Inline prompts
# ---------------------------------------------------------------------------
SENTIMENT_PROMPT = _load_prompt("lab03_analyze_sentiment", (
    "Analyze the sentiment of this product review. Output exactly:\n"
    "Sentiment: positive|negative|mixed\n"
    "Confidence: 0.0-1.0\n"
    "Explanation: one sentence"
))

FEATURE_PROMPT = _load_prompt("lab03_extract_features", (
    "Extract product features mentioned in this review. List each as:\n"
    "+ feature (positive)\n"
    "- feature (negative)"
))

RECOMMEND_PROMPT = _load_prompt("lab03_recommend_improvements", (
    "Based on this product review, suggest 2-3 specific improvements "
    "the company should make. Be concise."
))

AGGREGATE_PROMPT = _load_prompt("lab03_aggregate_summary", (
    "Combine the analysis results into a structured summary. Format:\n"
    "## Sentiment\n...\n## Features\n...\n## Recommendations\n..."
))

# ---------------------------------------------------------------------------
# Inline helpers
# ---------------------------------------------------------------------------


def score_trace(name: str, value: float, comment: str = "") -> None:
    """Score the current trace."""
    trace_id = langfuse.get_current_trace_id()
    if trace_id:
        langfuse.score_current_trace(name=name, value=value, comment=comment)


# ---------------------------------------------------------------------------
# LangGraph setup
# ---------------------------------------------------------------------------
from langgraph.graph import StateGraph, START, END
from typing import TypedDict


class AnalysisState(TypedDict):
    review: str
    sentiment: str
    features: str
    recommendations: str
    summary: str


def _llm_node(system_prompt: str, user_content: str) -> str:
    return traced_llm_call([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ])


@observe(name="analyze-sentiment")
def sentiment_node(state: AnalysisState) -> dict:
    content = _llm_node(SENTIMENT_PROMPT, state["review"])
    langfuse.update_current_span(output=content)
    return {"sentiment": content}


@observe(name="extract-features")
def feature_node(state: AnalysisState) -> dict:
    content = _llm_node(FEATURE_PROMPT, state["review"])
    langfuse.update_current_span(output=content)
    return {"features": content}


@observe(name="generate-recommendations")
def recommend_node(state: AnalysisState) -> dict:
    content = _llm_node(RECOMMEND_PROMPT, state["review"])
    langfuse.update_current_span(output=content)
    return {"recommendations": content}


@observe(name="aggregate-results")
def aggregate_node(state: AnalysisState) -> dict:
    combined = (
        f"Sentiment Analysis:\n{state['sentiment']}\n\n"
        f"Feature Extraction:\n{state['features']}\n\n"
        f"Recommendations:\n{state['recommendations']}"
    )
    content = _llm_node(
        AGGREGATE_PROMPT,
        f"Review: {state['review']}\n\nAnalysis results:\n{combined}",
    )
    langfuse.update_current_span(output=content)
    return {"summary": content}


# Build graph: fan-out START -> 3 nodes, fan-in -> aggregate -> END
graph = StateGraph(AnalysisState)
graph.add_node("sentiment", sentiment_node)
graph.add_node("features", feature_node)
graph.add_node("recommendations", recommend_node)
graph.add_node("aggregate", aggregate_node)

graph.add_edge(START, "sentiment")
graph.add_edge(START, "features")
graph.add_edge(START, "recommendations")

graph.add_edge("sentiment", "aggregate")
graph.add_edge("features", "aggregate")
graph.add_edge("recommendations", "aggregate")
graph.add_edge("aggregate", END)

analyzer = graph.compile()

# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

@observe(name="parallel-analysis", as_type="chain")
def analyze_review(review: str) -> dict:
    langfuse.update_current_span(
        input=review,
        metadata={"pattern": "parallelization", "framework": FRAMEWORK},
    )

    t0 = time.perf_counter()
    result = analyzer.invoke({
        "review": review,
        "sentiment": "",
        "features": "",
        "recommendations": "",
        "summary": "",
    })
    elapsed = time.perf_counter() - t0

    # Score
    all_present = all([result["sentiment"], result["features"], result["recommendations"]])
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses produced output" if all_present else "Some analyses empty",
    )

    langfuse.update_current_span(
        output=result["summary"],
        metadata={"total_time_s": round(elapsed, 2)},
    )
    return {k: result[k] for k in ("sentiment", "features", "recommendations", "summary")}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"\n{'=' * 60}")
    print(f"  Lab 03 - Parallelization (barebone) [{FRAMEWORK}]")
    print(f"{'=' * 60}")

    for i, review in enumerate(REVIEWS, 1):
        print(f"\n{'─' * 60}")
        print(f"  Review {i}/{len(REVIEWS)}")
        print(f"  Input: {review[:80]}...")

        with propagate_attributes(
            tags=["lab-03", "parallelization", FRAMEWORK, "barebone"],
            metadata={"pattern": "parallelization"},
        ):
            result = analyze_review(review)

        for key in ("sentiment", "features", "recommendations", "summary"):
            print(f"\n  [{key.upper()}]\n  {result[key]}")

    langfuse.flush()
    print(f"\n{'=' * 60}")
    print("  Done.")
    print(f"{'=' * 60}\n")
