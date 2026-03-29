#!/usr/bin/env python3
"""
05_scores_and_feedback.py — Demonstrates scoring and feedback mechanisms.

Shows:
  - Programmatic scoring of traces (numeric, boolean, categorical)
  - Simulating user feedback (thumbs up/down)
  - Observation-level scores
  - Viewing scores in dashboards
"""

import os, sys, random
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from ollama_client import OllamaClient
from prompt_loader import load_prompt

langfuse = get_client()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

openai_client = OllamaClient()


# ---------------------------------------------------------------------------
# Pipeline with scoring
# ---------------------------------------------------------------------------
@observe(as_type="generation", name="scored-generation")
def generate_with_scores(prompt: str, trace_id_holder: dict) -> str:
    """Generate an answer and return it for scoring."""
    messages = [
        {"role": "system", "content": load_prompt("05_scored_generation_system.txt")},
        {"role": "user", "content": prompt},
    ]

    langfuse.update_current_span(metadata={"tags": ["demo-scores"]})
    langfuse.update_current_generation(model=MODEL, input=messages)

    response = openai_client.chat.completions.create(
        model=MODEL, messages=messages, max_tokens=100, temperature=0.5,
    )

    answer = response.choices[0].message.content
    langfuse.update_current_generation(output=answer)
    return answer


@observe(name="scored-pipeline")
def scored_pipeline(prompt: str) -> tuple[str, str]:
    """Run a pipeline and return (answer, trace_id)."""
    langfuse.update_current_span(metadata={"tags": ["demo-scores"]})
    answer = generate_with_scores(prompt, {})
    langfuse.update_current_span(output=answer)

    # Get the current trace ID for scoring after flush
    # We'll use a deterministic trace ID approach
    return answer


# ---------------------------------------------------------------------------
# Score a trace after generation
# ---------------------------------------------------------------------------
def score_traces():
    """Generate several responses and score them with different score types."""

    test_cases = [
        {"prompt": "What is the capital of France?", "user_rating": 1, "quality": "good"},
        {"prompt": "Explain quantum physics in one sentence.", "user_rating": 0, "quality": "poor"},
        {"prompt": "What is 2 + 2?", "user_rating": 1, "quality": "good"},
        {"prompt": "Write a haiku about coding.", "user_rating": 1, "quality": "excellent"},
        {"prompt": "What is the airspeed velocity of an unladen swallow?", "user_rating": 0, "quality": "fair"},
    ]

    for i, tc in enumerate(test_cases):
        print(f"\n❓ {tc['prompt']}")

        # Create a trace with a known ID
        trace_id = langfuse.create_trace_id(seed=f"score-demo-{i}")

        with langfuse.start_as_current_observation(name="scored-pipeline", trace_context={"trace_id": trace_id}) as span:
            langfuse.update_current_span(metadata={"tags": ["demo-scores", "hello-world"]})

            with langfuse.start_as_current_observation(name="llm-call", as_type="generation", model=MODEL) as gen:
                messages = [
                    {"role": "system", "content": load_prompt("05_scored_brief_system.txt")},
                    {"role": "user", "content": tc["prompt"]},
                ]
                gen.update(input=messages)

                response = openai_client.chat.completions.create(
                    model=MODEL, messages=messages, max_tokens=100, temperature=0.5,
                )
                answer = response.choices[0].message.content
                gen.update(output=answer)
                print(f"💬 {answer[:150]}")

            span.update(output=answer)

        # Flush so trace exists in Langfuse
        langfuse.flush()

        # --- Score the trace with different score types ---

        # 1. Numeric score: user rating (0-1)
        langfuse.api.score.create(
            trace_id=trace_id,
            name="user-feedback",
            value=tc["user_rating"],
            data_type="NUMERIC",
            comment="Simulated user thumbs up/down",
        )
        print(f"   📊 user-feedback = {tc['user_rating']}")

        # 2. Categorical score: quality label
        langfuse.api.score.create(
            trace_id=trace_id,
            name="quality-label",
            string_value=tc["quality"],
            data_type="CATEGORICAL",
            comment="Manual quality annotation",
        )
        print(f"   🏷️  quality-label = {tc['quality']}")

        # 3. Numeric score: response length heuristic
        length_score = min(len(answer) / 200, 1.0)
        langfuse.api.score.create(
            trace_id=trace_id,
            name="response-length",
            value=round(length_score, 2),
            data_type="NUMERIC",
            comment="Normalized response length (0-1)",
        )
        print(f"   📏 response-length = {length_score:.2f}")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  Demo 05: Scores & Feedback")
    print("=" * 60)

    score_traces()

    langfuse.flush()

    print("\n" + "=" * 60)
    print("  ✅ Done! Open http://localhost:3000 →")
    print("     • Traces: click any trace to see attached scores")
    print("     • Dashboard: see score distributions")
    print("     • Scores have 3 types: user-feedback, quality-label, response-length")
    print("=" * 60)
