"""Lab 01 - Pipeline / Prompt Chain (LangGraph)

Three-stage customer feedback pipeline using LangGraph StateGraph with Langfuse tracing.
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

FEEDBACK_SAMPLES = [
    "The checkout process kept crashing on mobile. I lost my cart twice and almost gave up. Please fix this ASAP!",
    "Love the new dashboard design! The analytics are much clearer now. Would be great to add export to PDF.",
    "Delivery was on time and packaging was fine. Nothing special but no complaints either.",
]

FRAMEWORK = "langgraph"


class PipelineState(TypedDict):
    feedback: str
    issues: str
    classification: str
    summary: str


EXTRACT_SYS = "You extract key issues from customer feedback. List each issue as a bullet point. Be concise."
CLASSIFY_SYS = ("You classify feedback. Given extracted issues, output exactly:\n"
                "Sentiment: positive|negative|neutral\nUrgency: high|medium|low\nReason: one line explanation")
SUMMARIZE_SYS = ("You write action summaries. Given the original feedback, extracted issues, "
                 "and classification, write a 2-3 sentence action summary with specific recommendations.")


@observe(name="extract-issues")
def extract_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": EXTRACT_SYS},
        {"role": "user", "content": state["feedback"]},
    ])
    langfuse.update_current_span(output=content)
    return {"issues": content}


@observe(name="classify-feedback")
def classify_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": CLASSIFY_SYS},
        {"role": "user", "content": f"Original feedback: {state['feedback']}\n\nExtracted issues:\n{state['issues']}"},
    ])
    langfuse.update_current_span(output=content)
    return {"classification": content}


@observe(name="summarize-actions")
def summarize_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": SUMMARIZE_SYS},
        {"role": "user", "content": f"Feedback: {state['feedback']}\nIssues: {state['issues']}\nClassification: {state['classification']}"},
    ])
    langfuse.update_current_span(output=content)
    return {"summary": content}


# Build the graph: extract -> classify -> summarize
graph = StateGraph(PipelineState)
graph.add_node("extract", extract_node)
graph.add_node("classify", classify_node)
graph.add_node("summarize", summarize_node)
graph.add_edge(START, "extract")
graph.add_edge("extract", "classify")
graph.add_edge("classify", "summarize")
graph.add_edge("summarize", END)
pipeline = graph.compile()


@observe(name="pipeline-chain")
def run_pipeline(feedback: str) -> dict:
    langfuse.update_current_span(
        input=feedback,
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK},
    )

    with Timer("pipeline"):
        result = pipeline.invoke(
            {"feedback": feedback, "issues": "", "classification": "", "summary": ""}
        )

    cls = result["classification"]

    # Score: pipeline-completeness
    has_sentiment = any(w in cls.lower() for w in ["positive", "negative", "neutral"])
    score_trace(
        "pipeline-completeness",
        1.0 if has_sentiment else 0.5,
        comment="All stages produced output" if has_sentiment else "Classification may be incomplete",
    )

    # Score: classification-valid (BOOLEAN)
    has_urgency = any(w in cls.lower() for w in ["high", "medium", "low"])
    score_trace(
        "classification-valid",
        has_sentiment and has_urgency,
        data_type="BOOLEAN",
        comment="Format check: sentiment and urgency present",
    )

    langfuse.update_current_span(output=result["summary"])
    return {
        "issues": result["issues"],
        "classification": result["classification"],
        "summary": result["summary"],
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
