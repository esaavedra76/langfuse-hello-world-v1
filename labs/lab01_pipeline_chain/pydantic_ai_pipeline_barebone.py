"""
Lab 01 - Pipeline / Prompt Chain (Pydantic AI) [BAREBONE]

Three-stage customer feedback processing pipeline:
  1. Extract key issues from raw feedback
  2. Classify sentiment and urgency
  3. Generate action summary with recommendations

Self-contained script — no imports from shared project modules.
Uses Pydantic AI Agents with Langfuse tracing.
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


_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

from pydantic_ai import Agent, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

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

FRAMEWORK = "pydantic-ai"

model = OpenAIChatModel(MODEL, provider=OllamaProvider(base_url=f"{OLLAMA_BASE.rstrip('/')}/v1"))
settings = ModelSettings(max_tokens=2048, temperature=0.7)

extract_agent = Agent(model, system_prompt=EXTRACT_PROMPT)
classify_agent = Agent(model, system_prompt=CLASSIFY_PROMPT)
summarize_agent = Agent(model, system_prompt=SUMMARIZE_PROMPT)


# ── Scoring ────────────────────────────────────────────────────────────────

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# ── Pipeline ───────────────────────────────────────────────────────────────

@observe(name="pipeline-chain", as_type="chain")
def run_pipeline(feedback: str) -> dict:
    langfuse.update_current_span(
        input=feedback,
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK},
    )

    # Stage 1 - Extract issues
    issues = extract_agent.run_sync(feedback, model_settings=settings)

    # Stage 2 - Classify sentiment/urgency
    classification = classify_agent.run_sync(
        f"Original feedback: {feedback}\n\nExtracted issues:\n{issues.output}",
        model_settings=settings,
    )

    # Stage 3 - Generate action summary
    summary = summarize_agent.run_sync(
        f"Feedback: {feedback}\nIssues: {issues.output}\nClassification: {classification.output}",
        model_settings=settings,
    )

    # Score: pipeline-completeness
    has_sentiment = any(w in classification.output.lower() for w in ["positive", "negative", "neutral"])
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

        for key, val in result.items():
            display = val[:300] + ("..." if len(val) > 300 else "")
            print(f"  [{key}] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
