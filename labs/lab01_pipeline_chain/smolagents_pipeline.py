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
from prompt_loader import load_prompt, load_user_inputs

FEEDBACK_SAMPLES = load_user_inputs("lab01_feedback_samples.json")

FRAMEWORK = "smolagents"

model = get_smolagents_model()


@tool
def extract_issues(feedback: str) -> str:
    """Extract key issues from customer feedback text. Call this tool first with the raw feedback.

    Args:
        feedback: Original customer feedback.
    """
    content = traced_llm_call([
        {"role": "system", "content": load_prompt("lab01_extract_issues_brief.txt")},
        {"role": "user", "content": feedback},
    ])
    return content


@tool
def classify_feedback(feedback: str, issues: str) -> str:
    """Classify feedback sentiment and urgency. Call this after extract_issues with both the original feedback and extracted issues.

    Args:
        feedback: Original customer feedback.
        issues: Issues extracted from the feedback.
    """
    content = traced_llm_call([
        {"role": "system", "content": load_prompt("lab01_classify_feedback.txt")},
        {"role": "user", "content": f"Feedback: {feedback}\nIssues: {issues}"},
    ])
    return content


@tool
def summarize_actions(feedback: str, issues: str, classification: str) -> str:
    """Generate an action summary with recommendations. Call this last after classify_feedback with all previous outputs.

    Args:
        feedback: Original customer feedback.
        issues: Issues extracted from the feedback.
        classification: The sentiment and urgency classification.
    """
    content = traced_llm_call([
        {"role": "system", "content": load_prompt("lab01_summarize_actions_brief.txt")},
        {"role": "user", "content": f"Feedback: {feedback}\nIssues: {issues}\nClassification: {classification}"},
    ])
    return content


agent = ToolCallingAgent(
    tools=[extract_issues, classify_feedback, summarize_actions],
    model=model,
    max_steps=6,
)


@observe(name="pipeline-chain", as_type="chain")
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
            f"Finish by calling final_answer with sentiment, urgency and the action summary. "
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
