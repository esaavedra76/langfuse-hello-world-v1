#!/usr/bin/env python3
"""
06_llm_as_judge_evals.py — Demonstrates LLM-as-a-Judge evaluation.

Shows:
  - Using Ollama as both the "application LLM" and the "judge LLM"
  - Creating an evaluation pipeline that scores outputs
  - Multiple eval dimensions: relevance, conciseness, factuality
  - Attaching judge scores to the original trace
  - Comparing scores across traces in the UI

Note: In production Langfuse, you can configure LLM-as-a-Judge evaluators
directly in the UI (Settings → Evaluators). This demo shows the SDK approach
so you understand the mechanics, and because the UI evaluator requires an
external LLM API key configured in the Langfuse settings.
"""

import os, sys, json, re
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from ollama_client import OllamaClient

langfuse = get_client()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

openai_client = OllamaClient()


# ---------------------------------------------------------------------------
# Judge prompts for different evaluation dimensions
# ---------------------------------------------------------------------------
JUDGE_PROMPTS = {
    "relevance": """You are an evaluation judge. Score the following ANSWER for relevance to the QUESTION.

QUESTION: {question}
ANSWER: {answer}

Score from 0 to 10 where:
- 0 = completely irrelevant
- 5 = partially relevant
- 10 = perfectly relevant

Respond with ONLY a JSON object: {{"score": <number>, "reasoning": "<brief explanation>"}}""",

    "conciseness": """You are an evaluation judge. Score the following ANSWER for conciseness.

QUESTION: {question}
ANSWER: {answer}

Score from 0 to 10 where:
- 0 = extremely verbose and rambling
- 5 = acceptable length
- 10 = perfectly concise

Respond with ONLY a JSON object: {{"score": <number>, "reasoning": "<brief explanation>"}}""",

    "factuality": """You are an evaluation judge. Score the following ANSWER for factual accuracy.

QUESTION: {question}
ANSWER: {answer}
REFERENCE: {reference}

Score from 0 to 10 where:
- 0 = completely wrong
- 5 = partially correct
- 10 = fully accurate

Respond with ONLY a JSON object: {{"score": <number>, "reasoning": "<brief explanation>"}}""",
}


# ---------------------------------------------------------------------------
# The LLM-as-a-Judge evaluation function
# ---------------------------------------------------------------------------
def parse_judge_response(text: str) -> dict:
    """Extract score and reasoning from judge response."""
    # Try to parse JSON from the response
    try:
        # Find JSON in the response
        match = re.search(r'\{[^}]+\}', text)
        if match:
            result = json.loads(match.group())
            return {
                "score": float(result.get("score", 5)),
                "reasoning": result.get("reasoning", "No reasoning provided"),
            }
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: try to find a number
    numbers = re.findall(r'\b(\d+(?:\.\d+)?)\b', text)
    if numbers:
        return {"score": min(float(numbers[0]), 10), "reasoning": text[:200]}

    return {"score": 5.0, "reasoning": "Could not parse judge response"}


@observe(name="judge-evaluation")
def evaluate_with_judge(
    question: str,
    answer: str,
    dimension: str,
    reference: str = "",
) -> dict:
    """Use the LLM as a judge to evaluate an answer on a specific dimension."""
    prompt_template = JUDGE_PROMPTS[dimension]
    judge_prompt = prompt_template.format(
        question=question,
        answer=answer,
        reference=reference or "Not provided",
    )

    langfuse.update_current_span(
        metadata={"eval_dimension": dimension, "judge_model": MODEL},
    )

    response = openai_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": judge_prompt}],
        max_tokens=200,
        temperature=0.1,  # Low temp for consistent judging
    )

    raw_response = response.choices[0].message.content
    result = parse_judge_response(raw_response)

    langfuse.update_current_span(
        output={"raw_judge_response": raw_response, **result},
    )

    return result


# ---------------------------------------------------------------------------
# Full pipeline: generate → judge on multiple dimensions
# ---------------------------------------------------------------------------
@observe(name="generate-and-evaluate")
def generate_and_evaluate(question: str, reference: str = "") -> dict:
    """Generate an answer, then evaluate it across multiple dimensions."""
    trace_id = langfuse.create_trace_id(seed=f"eval-{question[:20]}")

    langfuse.update_current_span(
        metadata={"question": question, "tags": ["demo-llm-judge", "evaluation"]},
    )

    # Step 1: Generate the answer
    print(f"\n❓ Question: {question}")

    with langfuse.start_as_current_observation(name="answer-generation", as_type="generation", model=MODEL) as gen:
        messages = [
            {"role": "system", "content": "Answer the question accurately and concisely."},
            {"role": "user", "content": question},
        ]
        gen.update(input=messages)

        response = openai_client.chat.completions.create(
            model=MODEL, messages=messages, max_tokens=150, temperature=0.5,
        )
        answer = response.choices[0].message.content
        gen.update(output=answer)

    print(f"💬 Answer: {answer[:200]}")

    # Step 2: Evaluate on each dimension
    eval_results = {}
    dimensions = ["relevance", "conciseness"]
    if reference:
        dimensions.append("factuality")

    for dim in dimensions:
        result = evaluate_with_judge(question, answer, dim, reference)
        eval_results[dim] = result
        normalized_score = result["score"] / 10.0  # Normalize to 0-1

        print(f"   🏅 {dim}: {result['score']}/10 — {result['reasoning'][:80]}")

    langfuse.update_current_span(output={"answer": answer, "evaluations": eval_results})

    # Step 3: Flush and attach scores to the trace
    langfuse.flush()

    return {"answer": answer, "evaluations": eval_results}


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  Demo 06: LLM-as-a-Judge Evaluations")
    print("=" * 60)

    test_cases = [
        {
            "question": "What is the capital of Japan?",
            "reference": "The capital of Japan is Tokyo.",
        },
        {
            "question": "Explain photosynthesis in simple terms.",
            "reference": "Photosynthesis is the process by which plants use sunlight, water, and CO2 to produce glucose and oxygen.",
        },
        {
            "question": "What are the benefits of exercise?",
            "reference": "Exercise improves cardiovascular health, mental health, weight management, and overall longevity.",
        },
        {
            "question": "What color is the sky on a rainy Tuesday in Paris if you squint?",
            "reference": "",  # No reference — tests without factuality
        },
    ]

    all_results = []
    for tc in test_cases:
        result = generate_and_evaluate(tc["question"], tc.get("reference", ""))
        all_results.append(result)

    langfuse.flush()

    # Print summary
    print("\n" + "=" * 60)
    print("  📊 Evaluation Summary")
    print("=" * 60)
    for i, (tc, result) in enumerate(zip(test_cases, all_results)):
        print(f"\n  Q{i+1}: {tc['question'][:50]}...")
        for dim, eval_data in result["evaluations"].items():
            print(f"      {dim}: {eval_data['score']}/10")

    print("\n" + "=" * 60)
    print("  ✅ Done! Open http://localhost:3000 →")
    print("     • Traces: each trace shows generation + judge evaluations as nested spans")
    print("     • Scores: judge scores attached to traces")
    print("     • To set up UI-based evaluators:")
    print("       1. Go to Settings → LLM API Keys → Add Ollama")
    print("          (Base URL: http://ollama:11434/v1, any API key)")
    print("       2. Go to Evaluators → Create → LLM-as-a-Judge")
    print("=" * 60)
