"""
Lab 01 - Pipeline / Prompt Chain (Google ADK) [BAREBONE]

Three-stage customer feedback processing pipeline:
  1. Extract key issues from raw feedback
  2. Classify sentiment and urgency
  3. Generate action summary with recommendations

Self-contained script — no imports from shared project modules.
Uses Google ADK LlmAgent with LiteLlm and Langfuse tracing.
"""

import asyncio
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()


def _load_prompt(name: str, default: str) -> str:
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            return langfuse.get_prompt(name).prompt
        except Exception:
            pass
    return default


_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

FEEDBACK_SAMPLES = [
    "The checkout process kept crashing on mobile. I lost my cart twice and almost gave up. Please fix this ASAP!",
    "Love the new dashboard design! The analytics are much clearer now. Would be great to add export to PDF.",
    "Delivery was on time and packaging was fine. Nothing special but no complaints either.",
]

EXTRACT_PROMPT = _load_prompt("lab01_extract_issues", "You extract key issues from customer feedback. List each issue as a bullet point. Be concise.")
CLASSIFY_PROMPT = _load_prompt("lab01_classify_feedback", "You classify feedback. Given extracted issues, output exactly:\nSentiment: positive|negative|neutral\nUrgency: high|medium|low\nReason: one line explanation")
SUMMARIZE_PROMPT = _load_prompt("lab01_summarize_actions", "You write action summaries. Given the original feedback, extracted issues, and classification, write a 2-3 sentence action summary with specific recommendations.")

FRAMEWORK = "google-adk"

model = LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA_BASE)

extract_agent = LlmAgent(name="extract_issues", model=model, instruction=EXTRACT_PROMPT)
classify_agent = LlmAgent(name="classify_feedback", model=model, instruction=CLASSIFY_PROMPT)
summarize_agent = LlmAgent(name="summarize_actions", model=model, instruction=SUMMARIZE_PROMPT)


def run_agent(agent, text: str, *, app: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name=app)

    async def _run():
        session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
        content = types.Content(role="user", parts=[types.Part(text=text)])
        out = ""
        async for event in runner.run_async(
            user_id="lab-user", session_id=session.id, new_message=content,
        ):
            if event.is_final_response() and event.content and event.content.parts:
                out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


@observe(name="pipeline-chain", as_type="chain")
def run_pipeline(feedback: str) -> dict:
    langfuse.update_current_span(
        input=feedback,
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK},
    )

    issues = run_agent(extract_agent, feedback, app="lab01-extract")
    classification = run_agent(
        classify_agent,
        f"Original feedback: {feedback}\n\nExtracted issues:\n{issues}",
        app="lab01-classify",
    )
    summary = run_agent(
        summarize_agent,
        f"Feedback: {feedback}\nIssues: {issues}\nClassification: {classification}",
        app="lab01-summarize",
    )

    has_sentiment = any(w in classification.lower() for w in ["positive", "negative", "neutral"])
    score_trace(
        "pipeline-completeness",
        1.0 if has_sentiment else 0.5,
        comment="All stages produced output" if has_sentiment else "Classification may be incomplete",
    )
    has_urgency = any(w in classification.lower() for w in ["high", "medium", "low"])
    score_trace(
        "classification-valid",
        has_sentiment and has_urgency,
        data_type="BOOLEAN",
        comment="Format check: sentiment and urgency present",
    )

    langfuse.update_current_span(output=summary)
    return {"issues": issues, "classification": classification, "summary": summary}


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

        for key, val in result.items():
            display = val[:300] + ("..." if len(val) > 300 else "")
            print(f"  [{key}] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
