"""
Lab 03 - Parallelization (LangGraph)

Product review multi-analysis: fan-out from START to 3 parallel analysis
nodes, then fan-in to an aggregator node.

Uses LangGraph StateGraph fan-out/fan-in with Langfuse tracing.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

REVIEWS = [
    "The laptop's battery life is incredible - easily 12+ hours. The keyboard feels great too. However, the webcam quality is terrible and the speakers are tinny. For the price, I expected better audio.",
    "Fast shipping and the product looks exactly like the photos. Setup was a breeze. The companion app needs work though - it crashes frequently and the UI is confusing.",
]

FRAMEWORK = "langgraph"

SENTIMENT_PROMPT = (
    "Analyze the sentiment of this product review. Output exactly:\n"
    "Sentiment: positive|negative|mixed\nConfidence: 0.0-1.0\nExplanation: one sentence"
)
FEATURE_PROMPT = (
    "Extract product features mentioned in this review. "
    "List each as:\n+ feature (positive)\n- feature (negative)"
)
RECOMMEND_PROMPT = (
    "Based on this product review, suggest 2-3 specific improvements "
    "the company should make. Be concise."
)
AGGREGATE_PROMPT = (
    "Combine the analysis results into a structured summary. Format:\n"
    "## Sentiment\n...\n## Features\n...\n## Recommendations\n..."
)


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
    content = _llm_node(AGGREGATE_PROMPT, f"Review: {state['review']}\n\nAnalysis results:\n{combined}")
    langfuse.update_current_span(output=content)
    return {"summary": content}


# Build graph: fan-out from START -> 3 parallel nodes -> fan-in to aggregate -> END
graph = StateGraph(AnalysisState)
graph.add_node("sentiment", sentiment_node)
graph.add_node("features", feature_node)
graph.add_node("recommendations", recommend_node)
graph.add_node("aggregate", aggregate_node)
# Fan-out from START
graph.add_edge(START, "sentiment")
graph.add_edge(START, "features")
graph.add_edge(START, "recommendations")
# Fan-in to aggregate
graph.add_edge("sentiment", "aggregate")
graph.add_edge("features", "aggregate")
graph.add_edge("recommendations", "aggregate")
graph.add_edge("aggregate", END)
analyzer = graph.compile()


@observe(name="parallel-analysis")
def analyze_review(review: str) -> dict:
    langfuse.update_current_span(
        input=review,
        metadata={"pattern": "parallelization", "framework": FRAMEWORK},
    )
    with Timer("graph-execution") as t:
        result = analyzer.invoke({
            "review": review, "sentiment": "", "features": "",
            "recommendations": "", "summary": "",
        })

    all_present = all([result["sentiment"], result["features"], result["recommendations"]])
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses produced output" if all_present else "Some analyses empty",
    )
    langfuse.update_current_span(
        output=result["summary"],
        metadata={"total_time_s": round(t.elapsed, 2)},
    )
    return {k: result[k] for k in ("sentiment", "features", "recommendations", "summary")}


if __name__ == "__main__":
    print_header(3, "Parallelization", FRAMEWORK)

    for i, review in enumerate(REVIEWS, 1):
        print(f"\n{'─' * 60}")
        print(f"  Review {i}/{len(REVIEWS)}")
        print(f"  Input: {review[:80]}...")

        with propagate_attributes(
            tags=["lab-03", "parallelization", FRAMEWORK],
            metadata={"pattern": "parallelization"},
        ):
            result = analyze_review(review)

        print_result("Sentiment", result["sentiment"])
        print_result("Features", result["features"])
        print_result("Recommendations", result["recommendations"])
        print_result("Summary", result["summary"])

    print_footer()
