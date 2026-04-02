"""
Lab 01 - Pipeline / Prompt Chain (Pydantic AI)

Three-stage customer feedback processing pipeline:
  1. Extract key issues from raw feedback
  2. Classify sentiment and urgency
  3. Generate action summary with recommendations

Uses Pydantic AI Agents with Langfuse tracing.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_pydantic_model, pydantic_model_settings,
    score_trace, print_header, print_result, print_footer, Timer,
)
from pydantic_ai import Agent

FEEDBACK_SAMPLES = [
    "The checkout process kept crashing on mobile. I lost my cart twice and almost gave up. Please fix this ASAP!",
    "Love the new dashboard design! The analytics are much clearer now. Would be great to add export to PDF.",
    "Delivery was on time and packaging was fine. Nothing special but no complaints either.",
]

FRAMEWORK = "pydantic-ai"

model = get_pydantic_model()

extract_agent = Agent(
    model,
    system_prompt=(
        "You extract key issues from customer feedback. "
        "List each issue as a bullet point. Be concise."
    ),
)

classify_agent = Agent(
    model,
    system_prompt=(
        "You classify feedback. Given extracted issues, output exactly:\n"
        "Sentiment: positive|negative|neutral\n"
        "Urgency: high|medium|low\n"
        "Reason: one line explanation"
    ),
)

summarize_agent = Agent(
    model,
    system_prompt=(
        "You write action summaries. Given the original feedback, extracted issues, "
        "and classification, write a 2-3 sentence action summary with specific recommendations."
    ),
)


@observe(name="pipeline-chain")
def run_pipeline(feedback: str) -> dict:
    langfuse.update_current_span(
        input=feedback,
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK},
    )

    # Stage 1 - Extract issues
    with Timer("extract"):
        issues = extract_agent.run_sync(feedback, model_settings=pydantic_model_settings())
    langfuse.update_current_span(metadata={"stage_1_done": True})

    # Stage 2 - Classify sentiment/urgency
    with Timer("classify"):
        classification = classify_agent.run_sync(
            f"Original feedback: {feedback}\n\nExtracted issues:\n{issues.output}",
            model_settings=pydantic_model_settings(),
        )

    # Stage 3 - Generate action summary
    with Timer("summarize"):
        summary = summarize_agent.run_sync(
            f"Feedback: {feedback}\nIssues: {issues.output}\nClassification: {classification.output}",
            model_settings=pydantic_model_settings(),
        )

    # Score: pipeline-completeness
    has_sentiment = any(
        w in classification.output.lower() for w in ["positive", "negative", "neutral"]
    )
    score_trace(
        "pipeline-completeness",
        1.0 if has_sentiment else 0.5,
        comment="All stages produced output" if has_sentiment else "Classification may be incomplete",
    )

    # Score: classification-valid (BOOLEAN)
    has_urgency = any(w in classification.output.lower() for w in ["high", "medium", "low"])
    score_trace(
        "classification-valid",
        has_sentiment and has_urgency,
        data_type="BOOLEAN",
        comment="Format check: sentiment and urgency present",
    )

    langfuse.update_current_span(output=summary.output)
    return {
        "issues": issues.output,
        "classification": classification.output,
        "summary": summary.output,
    }


if __name__ == "__main__":
    print_header(1, "Pipeline / Prompt Chain", FRAMEWORK)

    for i, feedback in enumerate(FEEDBACK_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(FEEDBACK_SAMPLES)}")
        print(f"  Feedback: {feedback[:80]}...")

        with propagate_attributes(
            tags=["lab-01", "pipeline", FRAMEWORK],
            metadata={"pattern": "pipeline-chain"},
        ):
            result = run_pipeline(feedback)

        print_result("Issues", result["issues"])
        print_result("Classification", result["classification"])
        print_result("Summary", result["summary"])

    print_footer()
