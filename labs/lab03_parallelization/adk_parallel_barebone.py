"""
Lab 03 - Parallelization (Google ADK) [BAREBONE]

Self-contained parallel analysis using asyncio.gather over ADK runners.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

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

REVIEWS = json.loads((Path(__file__).resolve().parents[2] / "synthetic_data" / "user_inputs" / "lab03_reviews.json").read_text(encoding="utf-8"))
FRAMEWORK = "google-adk"

SENTIMENT_PROMPT = _load_prompt("lab03_analyze_sentiment", "Classify the sentiment of the review. Reply: positive, negative, or mixed.")
FEATURE_PROMPT = _load_prompt("lab03_extract_features", "List the positive and negative product features mentioned.")
RECOMMEND_PROMPT = _load_prompt("lab03_recommend_improvements", "Suggest three specific product improvements based on the review.")
AGGREGATE_PROMPT = _load_prompt("lab03_aggregate_summary", "Summarise the combined analyses into a 3-sentence summary.")

model = LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA_BASE)
sentiment_agent = LlmAgent(name="analyze_sentiment", model=model, instruction=SENTIMENT_PROMPT)
feature_agent = LlmAgent(name="extract_features", model=model, instruction=FEATURE_PROMPT)
recommend_agent = LlmAgent(name="recommend", model=model, instruction=RECOMMEND_PROMPT)
aggregator_agent = LlmAgent(name="aggregate", model=model, instruction=AGGREGATE_PROMPT)


async def _run_agent(agent, text: str, *, app: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name=app)
    session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
    content = types.Content(role="user", parts=[types.Part(text=text)])
    out = ""
    async for event in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
        if event.is_final_response() and event.content and event.content.parts:
            out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
    return out


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


@observe(name="parallel-analysis", as_type="chain")
async def analyze_review(review: str) -> dict:
    langfuse.update_current_span(
        input=review,
        metadata={"pattern": "parallelization", "framework": FRAMEWORK},
    )

    sentiment_r, feature_r, recommend_r = await asyncio.gather(
        _run_agent(sentiment_agent, review, app="lab03-sentiment"),
        _run_agent(feature_agent, review, app="lab03-features"),
        _run_agent(recommend_agent, review, app="lab03-recommend"),
    )

    combined = f"Sentiment Analysis:\n{sentiment_r}\n\nFeature Extraction:\n{feature_r}\n\nRecommendations:\n{recommend_r}"
    summary = await _run_agent(
        aggregator_agent,
        f"Review: {review}\n\nAnalysis results:\n{combined}",
        app="lab03-aggregate",
    )

    all_present = all([sentiment_r, feature_r, recommend_r])
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses produced output" if all_present else "Some analyses empty",
    )
    langfuse.update_current_span(output=summary)
    return {"sentiment": sentiment_r, "features": feature_r, "recommendations": recommend_r, "summary": summary}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 03: Parallelization (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, review in enumerate(REVIEWS, 1):
        print(f"\n{'─' * 60}")
        print(f"  Review {i}/{len(REVIEWS)}")
        with propagate_attributes(tags=["lab-03", "parallelization", FRAMEWORK, "barebone"]):
            result = asyncio.run(analyze_review(review))
        for k, v in result.items():
            print(f"  [{k}] {v[:250]}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
