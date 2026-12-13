"""
Lab 01 - Pipeline / Prompt Chain (smolagents) [BAREBONE]

Three-stage customer feedback processing pipeline:
  1. Extract key issues from raw feedback
  2. Classify sentiment and urgency
  3. Generate action summary with recommendations

Inline workflow with shared provider configuration.
Uses smolagents ToolCallingAgent with Langfuse tracing.
Pipeline stages are implemented as tools; sub-LLM calls use shared model.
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
from labs._lab_common import workshop_ui, MODEL, get_provider, get_smolagents_model, traced_llm_call

_PROVIDER = get_provider()

from smolagents import ToolCallingAgent, tool

# ── Test data ──────────────────────────────────────────────────────────────

FEEDBACK_SAMPLES = [
    "The checkout process kept crashing on mobile. I lost my cart twice and almost gave up. Please fix this ASAP!",
    "Love the new dashboard design! The analytics are much clearer now. Would be great to add export to PDF.",
    "Delivery was on time and packaging was fine. Nothing special but no complaints either.",
]

# ── Inline prompts ─────────────────────────────────────────────────────────

EXTRACT_PROMPT = _load_prompt("lab01_extract_issues", "You extract key issues from customer feedback. List each issue as a bullet point. Be concise.")
CLASSIFY_PROMPT = _load_prompt("lab01_classify_feedback", "You classify feedback. Given extracted issues, output exactly:\nSentiment: positive|negative|neutral\nUrgency: high|medium|low\nReason: one line explanation")
SUMMARIZE_PROMPT = _load_prompt("lab01_summarize_actions", "You write action summaries. Given the original feedback, extracted issues, and classification, write a 2-3 sentence action summary with specific recommendations.")

# ── Framework setup ────────────────────────────────────────────────────────

FRAMEWORK = "smolagents"

sm_model = get_smolagents_model()


# ── Scoring ────────────────────────────────────────────────────────────────

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# ── Tools ──────────────────────────────────────────────────────────────────

@tool
def extract_issues(feedback: str) -> str:
    """Extract key issues from customer feedback text. Call this tool first with the raw feedback.

    Args:
        feedback: Original customer feedback.
    """
    return traced_llm_call([
        {"role": "system", "content": EXTRACT_PROMPT},
        {"role": "user", "content": feedback},
    ])


@tool
def classify_feedback(feedback: str, issues: str) -> str:
    """Classify feedback sentiment and urgency. Call this after extract_issues with both the original feedback and extracted issues.

    Args:
        feedback: Original customer feedback.
        issues: Issues extracted from the feedback.
    """
    return traced_llm_call([
        {"role": "system", "content": CLASSIFY_PROMPT},
        {"role": "user", "content": f"Feedback: {feedback}\nIssues: {issues}"},
    ])


@tool
def summarize_actions(feedback: str, issues: str, classification: str) -> str:
    """Generate an action summary with recommendations. Call this last after classify_feedback with all previous outputs.

    Args:
        feedback: Original customer feedback.
        issues: Issues extracted from the feedback.
        classification: The sentiment and urgency classification.
    """
    return traced_llm_call([
        {"role": "system", "content": SUMMARIZE_PROMPT},
        {"role": "user", "content": f"Feedback: {feedback}\nIssues: {issues}\nClassification: {classification}"},
    ])


agent = ToolCallingAgent(
    tools=[extract_issues, classify_feedback, summarize_actions],
    model=sm_model,
    max_steps=6,
)


# ── Pipeline ───────────────────────────────────────────────────────────────

@observe(name="pipeline-chain", as_type="chain")
def run_pipeline(feedback: str) -> str:
    langfuse.update_current_span(
        input=feedback,
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK},
    )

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
        1.0 if has_output else 0.5,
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


# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print(f"  Lab 01: Pipeline / Prompt Chain (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, feedback in enumerate(FEEDBACK_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(FEEDBACK_SAMPLES)}")
        print(f"  Feedback: {feedback[:80]}...")

        with propagate_attributes(tags=["lab-01", "pipeline", FRAMEWORK, "barebone"]):
            result = run_pipeline(feedback)

        # smolagents returns a single string result from the agent
        display = result[:300] + ("..." if len(result) > 300 else "")
        print(f"  [result] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print(f"  Done! Open {workshop_ui()} -> Tracing to see results.")
    print("=" * 70)
