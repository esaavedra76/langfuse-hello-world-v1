"""
Lab 03 - Parallelization (Pydantic AI)

Product review multi-analysis: run 3 analyses in parallel using asyncio,
then aggregate results into a structured summary.
  1. Sentiment Analyzer   (positive/negative/mixed + confidence)
  2. Feature Extractor    (positive & negative features)
  3. Recommendation Gen.  (improvement suggestions)
  4. Aggregator           (combines all 3 into a summary)

Uses Pydantic AI async agents with Langfuse tracing.
"""

import sys
import os
import asyncio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_pydantic_model, pydantic_model_settings,
    score_trace, print_header, print_result, print_footer, Timer,
)
from pydantic_ai import Agent

REVIEWS = [
    "The laptop's battery life is incredible - easily 12+ hours. The keyboard feels great too. However, the webcam quality is terrible and the speakers are tinny. For the price, I expected better audio.",
    "Fast shipping and the product looks exactly like the photos. Setup was a breeze. The companion app needs work though - it crashes frequently and the UI is confusing.",
]

FRAMEWORK = "pydantic-ai"

model = get_pydantic_model()
settings = pydantic_model_settings()

sentiment_agent = Agent(
    model,
    system_prompt=(
        "Analyze the sentiment of this product review. Output exactly:\n"
        "Sentiment: positive|negative|mixed\n"
        "Confidence: 0.0-1.0\n"
        "Explanation: one sentence"
    ),
)

feature_agent = Agent(
    model,
    system_prompt=(
        "Extract product features mentioned in this review. "
        "List each as:\n+ feature (positive)\n- feature (negative)"
    ),
)

recommend_agent = Agent(
    model,
    system_prompt=(
        "Based on this product review, suggest 2-3 specific improvements "
        "the company should make. Be concise."
    ),
)

aggregator_agent = Agent(
    model,
    system_prompt=(
        "Combine the analysis results into a structured summary. Format:\n"
        "## Sentiment\n...\n## Features\n...\n## Recommendations\n..."
    ),
)


@observe(name="parallel-analysis")
async def analyze_review(review: str) -> dict:
    langfuse.update_current_span(
        input=review,
        metadata={"pattern": "parallelization", "framework": FRAMEWORK},
    )

    # Run 3 analyses in parallel
    with Timer("parallel-phase") as t_parallel:
        sentiment_task = sentiment_agent.run(review, model_settings=settings)
        feature_task = feature_agent.run(review, model_settings=settings)
        recommend_task = recommend_agent.run(review, model_settings=settings)
        sentiment_r, feature_r, recommend_r = await asyncio.gather(
            sentiment_task, feature_task, recommend_task,
        )

    # Sequential aggregation
    combined_input = (
        f"Sentiment Analysis:\n{sentiment_r.output}\n\n"
        f"Feature Extraction:\n{feature_r.output}\n\n"
        f"Recommendations:\n{recommend_r.output}"
    )
    with Timer("aggregate") as t_agg:
        summary = await aggregator_agent.run(
            f"Review: {review}\n\nAnalysis results:\n{combined_input}",
            model_settings=settings,
        )

    # Score: analysis-completeness
    all_present = all([sentiment_r.output, feature_r.output, recommend_r.output])
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses produced output" if all_present else "Some analyses empty",
    )

    langfuse.update_current_span(
        output=summary.output,
        metadata={
            "parallel_time_s": round(t_parallel.elapsed, 2),
            "aggregate_time_s": round(t_agg.elapsed, 2),
        },
    )
    return {
        "sentiment": sentiment_r.output,
        "features": feature_r.output,
        "recommendations": recommend_r.output,
        "summary": summary.output,
    }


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
            result = asyncio.run(analyze_review(review))

        print_result("Sentiment", result["sentiment"])
        print_result("Features", result["features"])
        print_result("Recommendations", result["recommendations"])
        print_result("Summary", result["summary"])

    print_footer()
