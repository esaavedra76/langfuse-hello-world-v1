"""
Lab 03 - Parallelization (smolagents)

Product review multi-analysis: the agent calls 3 analysis tools, then
the agent itself aggregates the results into a final summary.
  1. Sentiment Analyzer   (positive/negative/mixed + confidence)
  2. Feature Extractor    (positive & negative features)
  3. Recommendation Gen.  (improvement suggestions)
  4. Agent aggregates     (combines all 3 into a summary)

smolagents does not natively support parallel tool execution, so the agent
orchestrates the 3 tool calls sequentially and then synthesises a summary.
Uses Langfuse tracing throughout.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_smolagents_model, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool

REVIEWS = [
    "The laptop's battery life is incredible - easily 12+ hours. The keyboard feels great too. However, the webcam quality is terrible and the speakers are tinny. For the price, I expected better audio.",
    "Fast shipping and the product looks exactly like the photos. Setup was a breeze. The companion app needs work though - it crashes frequently and the UI is confusing.",
]

FRAMEWORK = "smolagents"

model = get_smolagents_model()


@tool
def analyze_sentiment(review: str) -> str:
    """Analyze the sentiment of a product review. Returns sentiment (positive/negative/mixed), confidence score, and a brief explanation."""
    return traced_llm_call([
        {
            "role": "system",
            "content": (
                "Analyze the sentiment of this product review. Output exactly:\n"
                "Sentiment: positive|negative|mixed\n"
                "Confidence: 0.0-1.0\n"
                "Explanation: one sentence"
            ),
        },
        {"role": "user", "content": review},
    ])


@tool
def extract_features(review: str) -> str:
    """Extract product features mentioned in a review with positive/negative labels. Returns a list of features prefixed with + or -."""
    return traced_llm_call([
        {
            "role": "system",
            "content": (
                "Extract product features mentioned in this review. "
                "List each as:\n+ feature (positive)\n- feature (negative)"
            ),
        },
        {"role": "user", "content": review},
    ])


@tool
def generate_recommendations(review: str) -> str:
    """Generate 2-3 specific improvement recommendations based on a product review."""
    return traced_llm_call([
        {
            "role": "system",
            "content": (
                "Based on this product review, suggest 2-3 specific improvements "
                "the company should make. Be concise."
            ),
        },
        {"role": "user", "content": review},
    ])


agent = ToolCallingAgent(
    tools=[analyze_sentiment, extract_features, generate_recommendations],
    model=model,
    max_steps=6,
)


@observe(name="parallel-analysis")
def analyze_review(review: str) -> str:
    langfuse.update_current_span(
        input=review,
        metadata={"pattern": "parallelization", "framework": FRAMEWORK},
    )

    with Timer("agent-execution") as t:
        result = agent.run(
            f"Analyze this product review from three perspectives, then combine "
            f"the results into a structured summary.\n"
            f"1. Call analyze_sentiment with the review\n"
            f"2. Call extract_features with the review\n"
            f"3. Call generate_recommendations with the review\n"
            f"After getting all three results, produce a final summary with sections: "
            f"## Sentiment, ## Features, ## Recommendations.\n\n"
            f"Review: {review}"
        )

    result_str = str(result)

    # Score: analysis-completeness
    result_lower = result_str.lower()
    has_sentiment = any(w in result_lower for w in ["positive", "negative", "mixed"])
    has_features = "+" in result_str or "feature" in result_lower
    has_recs = "improve" in result_lower or "recommend" in result_lower or "should" in result_lower
    all_present = has_sentiment and has_features and has_recs
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses reflected in output" if all_present else "Some analyses missing",
    )

    langfuse.update_current_span(
        output=result_str,
        metadata={"total_time_s": round(t.elapsed, 2)},
    )
    return result_str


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

        print_result("Result", result)

    print_footer()
