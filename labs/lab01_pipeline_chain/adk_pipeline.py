"""
Lab 01 - Pipeline / Prompt Chain (Google ADK)

Three-stage customer feedback processing pipeline:
  1. Extract key issues from raw feedback
  2. Classify sentiment and urgency
  3. Generate action summary with recommendations

Uses Google ADK ``LlmAgent`` instances orchestrated sequentially with a shared
LiteLlm model, and Langfuse tracing.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_adk_model, run_adk_agent_sync,
    score_trace, print_header, print_result, print_footer, Timer,
)
from google.adk.agents import LlmAgent
from prompt_loader import load_prompt, load_user_inputs

FEEDBACK_SAMPLES = load_user_inputs("lab01_feedback_samples.json")

FRAMEWORK = "google-adk"

model = get_adk_model()

extract_agent = LlmAgent(
    name="extract_issues",
    model=model,
    instruction=load_prompt("lab01_extract_issues.txt"),
)

classify_agent = LlmAgent(
    name="classify_feedback",
    model=model,
    instruction=load_prompt("lab01_classify_feedback.txt"),
)

summarize_agent = LlmAgent(
    name="summarize_actions",
    model=model,
    instruction=load_prompt("lab01_summarize_actions.txt"),
)


@observe(name="pipeline-chain", as_type="chain")
def run_pipeline(feedback: str) -> dict:
    langfuse.update_current_span(
        input=feedback,
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK},
    )

    # Stage 1 - Extract issues
    with Timer("extract"):
        issues = run_adk_agent_sync(extract_agent, feedback, app_name="lab01-extract")
    langfuse.update_current_span(metadata={"stage_1_done": True})

    # Stage 2 - Classify sentiment/urgency
    with Timer("classify"):
        classification = run_adk_agent_sync(
            classify_agent,
            f"Original feedback: {feedback}\n\nExtracted issues:\n{issues}",
            app_name="lab01-classify",
        )

    # Stage 3 - Generate action summary
    with Timer("summarize"):
        summary = run_adk_agent_sync(
            summarize_agent,
            f"Feedback: {feedback}\nIssues: {issues}\nClassification: {classification}",
            app_name="lab01-summarize",
        )

    # Score: pipeline-completeness
    has_sentiment = any(
        w in classification.lower() for w in ["positive", "negative", "neutral"]
    )
    score_trace(
        "pipeline-completeness",
        1.0 if has_sentiment else 0.5,
        comment="All stages produced output" if has_sentiment else "Classification may be incomplete",
    )

    # Score: classification-valid (BOOLEAN)
    has_urgency = any(w in classification.lower() for w in ["high", "medium", "low"])
    score_trace(
        "classification-valid",
        has_sentiment and has_urgency,
        data_type="BOOLEAN",
        comment="Format check: sentiment and urgency present",
    )

    langfuse.update_current_span(output=summary)
    return {
        "issues": issues,
        "classification": classification,
        "summary": summary,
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
