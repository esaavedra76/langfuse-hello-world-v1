"""
Lab 01 - Pipeline / Prompt Chain (smolagents)

Three-stage customer feedback processing pipeline:
  1. Extract key issues from raw feedback
  2. Classify sentiment and urgency
  3. Generate action summary with recommendations

Uses smolagents ToolCallingAgent with Langfuse tracing.
Pipeline stages are implemented as tools called in sequence by the agent.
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

FEEDBACK_SAMPLES = [
    "The checkout process kept crashing on mobile. I lost my cart twice and almost gave up. Please fix this ASAP!",
    "Love the new dashboard design! The analytics are much clearer now. Would be great to add export to PDF.",
    "Delivery was on time and packaging was fine. Nothing special but no complaints either.",
]

FRAMEWORK = "smolagents"

model = get_smolagents_model()


@tool
def extract_issues(feedback: str) -> str:
    """Extract key issues from customer feedback text. Call this tool first with the raw feedback."""
    content = traced_llm_call([
        {"role": "system", "content": "Extract key issues from this feedback as bullet points. Be concise."},
        {"role": "user", "content": feedback},
    ])
    return content


@tool
def classify_feedback(feedback: str, issues: str) -> str:
    """Classify feedback sentiment and urgency. Call this after extract_issues with both the original feedback and extracted issues."""
    content = traced_llm_call([
        {
            "role": "system",
            "content": (
                "Classify feedback. Output exactly:\n"
                "Sentiment: positive|negative|neutral\n"
                "Urgency: high|medium|low\n"
                "Reason: one line explanation"
            ),
        },
        {"role": "user", "content": f"Feedback: {feedback}\nIssues: {issues}"},
    ])
    return content


@tool
def summarize_actions(feedback: str, issues: str, classification: str) -> str:
    """Generate an action summary with recommendations. Call this last after classify_feedback with all previous outputs."""
    content = traced_llm_call([
        {
            "role": "system",
            "content": "Write a 2-3 sentence action summary with specific recommendations.",
        },
        {"role": "user", "content": f"Feedback: {feedback}\nIssues: {issues}\nClassification: {classification}"},
    ])
    return content


agent = ToolCallingAgent(
    tools=[extract_issues, classify_feedback, summarize_actions],
    model=model,
    max_steps=6,
)


@observe(name="pipeline-chain")
def run_pipeline(feedback: str) -> str:
    langfuse.update_current_span(
        input=feedback,
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK},
    )

    with Timer("pipeline"):
        result = agent.run(
            f"Process this customer feedback through the pipeline: "
            f"first call extract_issues, then classify_feedback, then summarize_actions. "
            f"Pass the original feedback and each previous output to the next tool. "
            f"Feedback: {feedback}"
        )

    result_str = str(result)

    # Score: pipeline-completeness
    has_output = bool(result_str.strip())
    score_trace(
        "pipeline-completeness",
        1.0 if has_output else 0.0,
        comment="Pipeline produced output" if has_output else "Pipeline returned empty",
    )

    # Score: classification-valid (BOOLEAN)
    result_lower = result_str.lower()
    has_sentiment = any(w in result_lower for w in ["positive", "negative", "neutral"])
    has_urgency = any(w in result_lower for w in ["high", "medium", "low"])
    score_trace(
        "classification-valid",
        has_sentiment and has_urgency,
        data_type="BOOLEAN",
        comment="Format check: sentiment and urgency present in output",
    )

    langfuse.update_current_span(output=result_str)
    return result_str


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

        print_result("Result", result)

    print_footer()
