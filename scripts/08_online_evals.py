#!/usr/bin/env python3
"""
08_online_evals.py — Asynchronous LLM-as-a-Judge on production traces.

Fetches recent traces from Langfuse, samples a configurable percentage,
and runs the same 3-dimensional judge evaluation (relevance, conciseness,
factuality) used in demo 06. Scores are posted back to Langfuse.

This enables continuous quality monitoring of production LLM outputs
without blocking the request path.

Usage:
  python scripts/08_online_evals.py                  # default: 10% sample
  ONLINE_EVAL_SAMPLE_RATE=50 python scripts/08_online_evals.py  # 50% sample
  ONLINE_EVAL_HOURS=48 python scripts/08_online_evals.py        # last 48h

UI: After running, check Langfuse → Scores for online-eval-* entries.
"""

import os, sys, json, re, random
from datetime import datetime, timedelta, timezone

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from llm_client import get_llm_client, get_model, get_provider
from prompt_loader import load_prompt

langfuse = get_client()
MODEL = get_model()
openai_client = get_llm_client()

# ── Configuration ─────────────────────────────────────────────────────
SAMPLE_RATE = int(os.getenv("ONLINE_EVAL_SAMPLE_RATE", "10"))  # percent
LOOKBACK_HOURS = int(os.getenv("ONLINE_EVAL_HOURS", "24"))
MAX_TRACES = int(os.getenv("ONLINE_EVAL_MAX_TRACES", "50"))

# Judge prompt files (same as demo 06)
JUDGE_DIMENSIONS = {
    "relevance": "06_judge_relevance.txt",
    "conciseness": "06_judge_conciseness.txt",
    "factuality": "06_judge_factuality.txt",
}


# ── Parse judge response (reused from 06) ────────────────────────────

def parse_judge_response(text: str) -> dict:
    """Extract score and reasoning from judge LLM response."""
    try:
        match = re.search(r'\{[^}]+\}', text)
        if match:
            result = json.loads(match.group())
            return {
                "score": float(result.get("score", 5)),
                "reasoning": result.get("reasoning", "No reasoning provided"),
            }
    except (json.JSONDecodeError, ValueError):
        pass
    numbers = re.findall(r'\b(\d+(?:\.\d+)?)\b', text)
    if numbers:
        return {"score": min(float(numbers[0]), 10), "reasoning": text[:200]}
    return {"score": 5.0, "reasoning": "Could not parse judge response"}


# ── Evaluate a single trace ──────────────────────────────────────────

@observe(name="online-eval", as_type="chain")
def evaluate_trace(trace_id: str, question: str, answer: str) -> dict:
    """Run LLM-as-judge on a trace's input/output."""
    langfuse.update_current_span(
        input={"trace_id": trace_id, "question": question[:200]},
        metadata={"eval_type": "online", "model": MODEL, "provider": get_provider()},
    )

    results = {}
    for dim, prompt_file in JUDGE_DIMENSIONS.items():
        prompt_template = load_prompt(prompt_file)
        compiled = prompt_template.replace("{question}", question) \
                                  .replace("{answer}", answer) \
                                  .replace("{reference}", "Not provided")

        response = openai_client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": compiled}],
            max_tokens=200,
            temperature=0.1,
        )
        raw = response.choices[0].message.content
        parsed = parse_judge_response(raw)
        normalized = parsed["score"] / 10.0

        # Post score to the original trace
        langfuse.create_score(
            trace_id=trace_id,
            name=f"online-eval-{dim}",
            value=normalized,
            data_type="NUMERIC",
            comment=parsed["reasoning"][:200],
        )
        results[dim] = {"score": parsed["score"], "normalized": normalized}

    langfuse.update_current_span(output=results)
    return results


# ── Main ─────────────────────────────────────────────────────────────

def fetch_recent_traces():
    """Fetch root observations within the configured lookback window."""
    observations = langfuse.api.observations.get_many(
        fields="core,io",
        is_root_observation=True,
        parse_io_as_json=True,
        from_start_time=datetime.now(timezone.utc) - timedelta(hours=LOOKBACK_HOURS),
        limit=MAX_TRACES,
    )
    return observations.data


def main():
    print("=" * 60)
    print("  Demo 08: Online Evals (Async LLM-as-a-Judge)")
    print(f"  Sample rate: {SAMPLE_RATE}%  |  Lookback: {LOOKBACK_HOURS}h")
    print(f"  Model: {MODEL}  |  Provider: {get_provider()}")
    print("=" * 60)

    # Fetch recent traces
    print(f"\n  Fetching up to {MAX_TRACES} recent traces...")
    traces = fetch_recent_traces()
    print(f"  Found {len(traces)} traces")

    if not traces:
        print("  No traces found. Run some demo/lab scripts first!")
        langfuse.flush()
        return

    # Filter traces with both input and output
    evaluatable = []
    for t in traces:
        # Check if trace has input/output we can evaluate
        input_val = t.input if hasattr(t, "input") else None
        output_val = t.output if hasattr(t, "output") else None
        if input_val and output_val:
            # Extract text from various formats
            question = input_val if isinstance(input_val, str) else json.dumps(input_val)[:500]
            answer = output_val if isinstance(output_val, str) else json.dumps(output_val)[:500]
            if len(question) > 10 and len(answer) > 10:
                evaluatable.append({"trace_id": t.trace_id, "question": question, "answer": answer})

    print(f"  Evaluatable traces (with input+output): {len(evaluatable)}")

    # Sample
    sample_count = max(1, len(evaluatable) * SAMPLE_RATE // 100)
    sampled = random.sample(evaluatable, min(sample_count, len(evaluatable)))
    print(f"  Sampled {len(sampled)} traces for evaluation\n")

    # Evaluate
    all_results = []
    for i, trace in enumerate(sampled):
        print(f"  [{i+1}/{len(sampled)}] Evaluating trace {trace['trace_id']}...")
        try:
            results = evaluate_trace(trace["trace_id"], trace["question"], trace["answer"])
            all_results.append(results)
            for dim, scores in results.items():
                print(f"    {dim}: {scores['score']}/10")
        except Exception as e:
            print(f"    Error: {e}")

    langfuse.flush()

    # Summary
    if all_results:
        print("\n" + "=" * 60)
        print("  Online Eval Summary")
        print("=" * 60)
        for dim in JUDGE_DIMENSIONS:
            scores = [r[dim]["score"] for r in all_results if dim in r]
            if scores:
                avg = sum(scores) / len(scores)
                print(f"  {dim}: avg={avg:.1f}/10  (n={len(scores)})")
    else:
        print("\n  No traces were evaluated.")

    print("\n" + "=" * 60)
    print("  Done! Check Langfuse -> Scores for online-eval-* entries.")
    print("=" * 60)


if __name__ == "__main__":
    main()
