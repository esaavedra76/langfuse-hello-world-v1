#!/usr/bin/env python3
"""
05_scores_and_feedback.py — Demonstrates scoring and feedback mechanisms.

Scores attach quality signals to traces. They come from three sources:
user feedback (thumbs up/down), programmatic checks (response length),
and human review (quality labels).

Shows:
  - Numeric scores (user-feedback: 0 or 1)
  - Categorical scores (quality-label: good/poor/excellent/fair)
  - Programmatic scores (response-length: 0-1 heuristic)
  - Using create_trace_id() to create deterministic IDs for scoring after flush

UI: After running, go to Scores (sidebar) to see all scores in a table.
    Or click any trace in Tracing → Scores tab to see per-trace scores.
    Note: Dashboards shows cost/latency, NOT score charts by default.

Note: SDK v3 uses langfuse.create_score() — NOT langfuse.api.score.create().
See docs/known-issues-and-fixes.md, issue #5e.
"""

import os, sys, random
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from ollama_client import OllamaClient
from prompt_loader import load_prompt, load_json

langfuse = get_client()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

openai_client = OllamaClient()


# ---------------------------------------------------------------------------
# Pipeline with scoring
# ---------------------------------------------------------------------------

@observe(as_type="generation", name="scored-generation")
def generate_with_scores(prompt: str, trace_id_holder: dict) -> str:
    """Generate an answer. Used by scored_pipeline below."""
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
    """Run the pipeline and return the answer."""
    langfuse.update_current_span(metadata={"tags": ["demo-scores"]})
    answer = generate_with_scores(prompt, {})
    langfuse.update_current_span(output=answer)
    return answer


# ---------------------------------------------------------------------------
# Score traces after generation
# ---------------------------------------------------------------------------

def score_traces():
    """Generate responses and attach multiple score types to each trace.

    We use create_trace_id(seed=...) to generate deterministic trace IDs,
    then start_as_current_observation() with that trace_id. After flushing,
    we attach scores to the trace using langfuse.create_score().

    Three score types demonstrated:
      1. NUMERIC   — user-feedback (0 or 1, simulating thumbs up/down)
      2. CATEGORICAL — quality-label (good/poor/excellent/fair)
      3. NUMERIC   — response-length (0-1, programmatic heuristic)
    """
    test_cases = load_json("05_test_cases.json")

    for i, tc in enumerate(test_cases):
        print(f"\n❓ {tc['prompt']}")

        # Create a deterministic trace ID so we can attach scores after flush
        trace_id = langfuse.create_trace_id(seed=f"score-demo-{i}")

        # start_as_current_observation creates a span with a known trace_id
        with langfuse.start_as_current_observation(name="scored-pipeline", trace_context={"trace_id": trace_id}) as span:
            langfuse.update_current_span(metadata={"tags": ["demo-scores", "hello-world"]})

            # Nested generation for the LLM call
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

        # Flush so the trace exists in Langfuse before attaching scores
        langfuse.flush()

        # --- Attach scores to the trace ---

        # 1. Numeric score: simulated user thumbs up/down (0 or 1)
        langfuse.create_score(
            trace_id=trace_id,
            name="user-feedback",
            value=float(tc["user_rating"]),
            data_type="NUMERIC",
            comment="Simulated user thumbs up/down",
        )
        print(f"   📊 user-feedback = {tc['user_rating']}")

        # 2. Categorical score: manual quality label
        #    Note: use value= (not string_value=) for categorical scores in SDK v3
        langfuse.create_score(
            trace_id=trace_id,
            name="quality-label",
            value=tc["quality"],
            data_type="CATEGORICAL",
            comment="Manual quality annotation",
        )
        print(f"   🏷️  quality-label = {tc['quality']}")

        # 3. Numeric score: programmatic response length heuristic (0-1)
        length_score = min(len(answer) / 200, 1.0)
        langfuse.create_score(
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
    print("     • Scores (sidebar): see all scores in a table")
    print("     • Tracing (sidebar): click any trace → Scores tab")
    print("     • 3 score types: user-feedback, quality-label, response-length")
    print("=" * 60)
