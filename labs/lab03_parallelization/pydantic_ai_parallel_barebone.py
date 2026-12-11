"""
Lab 03 - Parallelization - Barebone (Pydantic AI)

SELF-CONTAINED script -- no shared-module imports.
Runs 3 parallel analyses on product reviews (sentiment, features,
recommendations) then aggregates results via a 4th agent.

Uses asyncio.gather for true async parallelism.
"""

import os, sys, time, asyncio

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

_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

FRAMEWORK = "pydantic-ai"

# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------
REVIEWS = [
    "The laptop's battery life is incredible - easily 12+ hours. The keyboard feels great too. However, the webcam quality is terrible and the speakers are tinny. For the price, I expected better audio.",
    "Fast shipping and the product looks exactly like the photos. Setup was a breeze. The companion app needs work though - it crashes frequently and the UI is confusing.",
]

# ---------------------------------------------------------------------------
# Inline prompts
# ---------------------------------------------------------------------------
SENTIMENT_PROMPT = _load_prompt("lab03_analyze_sentiment", (
    "Analyze the sentiment of this product review. Output exactly:\n"
    "Sentiment: positive|negative|mixed\n"
    "Confidence: 0.0-1.0\n"
    "Explanation: one sentence"
))

FEATURE_PROMPT = _load_prompt("lab03_extract_features", (
    "Extract product features mentioned in this review. List each as:\n"
    "+ feature (positive)\n"
    "- feature (negative)"
))

RECOMMEND_PROMPT = _load_prompt("lab03_recommend_improvements", (
    "Based on this product review, suggest 2-3 specific improvements "
    "the company should make. Be concise."
))

AGGREGATE_PROMPT = _load_prompt("lab03_aggregate_summary", (
    "Combine the analysis results into a structured summary. Format:\n"
    "## Sentiment\n...\n## Features\n...\n## Recommendations\n..."
))

# ---------------------------------------------------------------------------
# Inline helpers
# ---------------------------------------------------------------------------

def score_trace(name: str, value: float, comment: str = "") -> None:
    """Score the current trace."""
    trace_id = langfuse.get_current_trace_id()
    if trace_id:
        langfuse.score_current_trace(name=name, value=value, comment=comment)


# ---------------------------------------------------------------------------
# Pydantic AI setup
# ---------------------------------------------------------------------------
from pydantic_ai import Agent, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

model = OpenAIChatModel(MODEL, provider=OllamaProvider(base_url=f"{OLLAMA_BASE.rstrip('/')}/v1"))
settings = ModelSettings(max_tokens=2048, temperature=0.7)

sentiment_agent = Agent(model, system_prompt=SENTIMENT_PROMPT)
feature_agent = Agent(model, system_prompt=FEATURE_PROMPT)
recommend_agent = Agent(model, system_prompt=RECOMMEND_PROMPT)
aggregator_agent = Agent(model, system_prompt=AGGREGATE_PROMPT)

# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

@observe(name="parallel-analysis", as_type="chain")
async def analyze_review(review: str) -> dict:
    langfuse.update_current_span(
        input=review,
        metadata={"pattern": "parallelization", "framework": FRAMEWORK},
    )

    # ---- Parallel phase: 3 agents at once ----
    t0 = time.perf_counter()
    sentiment_r, feature_r, recommend_r = await asyncio.gather(
        sentiment_agent.run(review, model_settings=settings),
        feature_agent.run(review, model_settings=settings),
        recommend_agent.run(review, model_settings=settings),
    )
    parallel_time = time.perf_counter() - t0

    # ---- Sequential aggregation ----
    combined_input = (
        f"Sentiment Analysis:\n{sentiment_r.output}\n\n"
        f"Feature Extraction:\n{feature_r.output}\n\n"
        f"Recommendations:\n{recommend_r.output}"
    )
    t1 = time.perf_counter()
    summary = await aggregator_agent.run(
        f"Review: {review}\n\nAnalysis results:\n{combined_input}",
        model_settings=settings,
    )
    aggregate_time = time.perf_counter() - t1

    # ---- Score ----
    all_present = all([sentiment_r.output, feature_r.output, recommend_r.output])
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses produced output" if all_present else "Some analyses empty",
    )

    langfuse.update_current_span(
        output=summary.output,
        metadata={
            "parallel_time_s": round(parallel_time, 2),
            "aggregate_time_s": round(aggregate_time, 2),
        },
    )
    return {
        "sentiment": sentiment_r.output,
        "features": feature_r.output,
        "recommendations": recommend_r.output,
        "summary": summary.output,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"\n{'=' * 60}")
    print(f"  Lab 03 - Parallelization (barebone) [{FRAMEWORK}]")
    print(f"{'=' * 60}")

    for i, review in enumerate(REVIEWS, 1):
        print(f"\n{'─' * 60}")
        print(f"  Review {i}/{len(REVIEWS)}")
        print(f"  Input: {review[:80]}...")

        with propagate_attributes(
            tags=["lab-03", "parallelization", FRAMEWORK, "barebone"],
            metadata={"pattern": "parallelization"},
        ):
            result = asyncio.run(analyze_review(review))

        for key in ("sentiment", "features", "recommendations", "summary"):
            print(f"\n  [{key.upper()}]\n  {result[key]}")

    langfuse.flush()
    print(f"\n{'=' * 60}")
    print("  Done.")
    print(f"{'=' * 60}\n")
