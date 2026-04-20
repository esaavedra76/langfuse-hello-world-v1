"""
Lab 03 - Parallelization (Google ADK)

Product review multi-analysis: run 3 analyses in parallel via asyncio.gather,
then aggregate results into a structured summary.

Uses Google ADK ``LlmAgent`` with ``asyncio.gather`` over ``runner.run_async``
for true concurrent execution.
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_adk_model,
    score_trace, print_header, print_result, print_footer, Timer,
)
from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.genai import types
from prompt_loader import load_prompt, load_user_inputs

REVIEWS = load_user_inputs("lab03_reviews.json")

FRAMEWORK = "google-adk"

model = get_adk_model()

sentiment_agent = LlmAgent(name="analyze_sentiment", model=model, instruction=load_prompt("lab03_analyze_sentiment.txt"))
feature_agent = LlmAgent(name="extract_features", model=model, instruction=load_prompt("lab03_extract_features.txt"))
recommend_agent = LlmAgent(name="recommend", model=model, instruction=load_prompt("lab03_recommend_improvements.txt"))
aggregator_agent = LlmAgent(name="aggregate", model=model, instruction=load_prompt("lab03_aggregate_summary.txt"))


async def _run_agent(agent, text: str, *, app: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name=app)
    session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
    content = types.Content(role="user", parts=[types.Part(text=text)])
    out = ""
    async for event in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
        if event.is_final_response() and event.content and event.content.parts:
            out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
    return out


@observe(name="parallel-analysis", as_type="chain")
async def analyze_review(review: str) -> dict:
    langfuse.update_current_span(
        input=review,
        metadata={"pattern": "parallelization", "framework": FRAMEWORK},
    )

    with Timer("parallel-phase") as t_parallel:
        sentiment_r, feature_r, recommend_r = await asyncio.gather(
            _run_agent(sentiment_agent, review, app="lab03-sentiment"),
            _run_agent(feature_agent, review, app="lab03-features"),
            _run_agent(recommend_agent, review, app="lab03-recommend"),
        )

    combined_input = (
        f"Sentiment Analysis:\n{sentiment_r}\n\n"
        f"Feature Extraction:\n{feature_r}\n\n"
        f"Recommendations:\n{recommend_r}"
    )
    with Timer("aggregate") as t_agg:
        summary = await _run_agent(
            aggregator_agent,
            f"Review: {review}\n\nAnalysis results:\n{combined_input}",
            app="lab03-aggregate",
        )

    all_present = all([sentiment_r, feature_r, recommend_r])
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses produced output" if all_present else "Some analyses empty",
    )

    langfuse.update_current_span(
        output=summary,
        metadata={
            "parallel_time_s": round(t_parallel.elapsed, 2),
            "aggregate_time_s": round(t_agg.elapsed, 2),
        },
    )
    return {
        "sentiment": sentiment_r,
        "features": feature_r,
        "recommendations": recommend_r,
        "summary": summary,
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
