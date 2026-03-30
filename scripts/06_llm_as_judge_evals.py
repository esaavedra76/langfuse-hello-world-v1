#!/usr/bin/env python3
"""
06_llm_as_judge_evals.py — Demonstrates LLM-as-a-Judge evaluation.

Human evaluation doesn't scale. LLM-as-a-Judge uses an LLM to evaluate other
LLM outputs across dimensions like relevance, conciseness, and factuality.

Shows:
  - Using Ollama as both the "application LLM" and the "judge LLM"
  - Evaluating outputs on multiple dimensions with rubric-based prompts
  - Parsing structured JSON scores from judge responses
  - Full pipeline: generate answer → evaluate on multiple dimensions

UI: After running, go to Tracing (sidebar) to see traces with nested spans
    (answer-generation + judge-evaluation spans). Go to Scores (sidebar) to
    see the judge scores.

IMPORTANT: The LLM-as-a-Judge sidebar page is for configuring Langfuse's
built-in server-side evaluators — it does NOT show SDK evaluation results.
SDK results appear in Tracing (as spans) and Scores (as entries).
See docs/known-issues-and-fixes.md, section 6 "Common UI confusion" table.
"""

import os, sys, json, re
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
# Judge prompts — loaded from external files in prompts/
# Each prompt is a rubric template with {question}, {answer}, {reference}
# placeholders. The judge is asked to respond with JSON: {"score": N, "reasoning": "..."}
# ---------------------------------------------------------------------------
JUDGE_PROMPTS = {
    "relevance": load_prompt("06_judge_relevance.txt"),     # 0-10 relevance to question
    "conciseness": load_prompt("06_judge_conciseness.txt"), # 0-10 conciseness
    "factuality": load_prompt("06_judge_factuality.txt"),   # 0-10 accuracy vs reference
}


# ---------------------------------------------------------------------------
# Parse judge responses
# ---------------------------------------------------------------------------

def parse_judge_response(text: str) -> dict:
    """Extract score and reasoning from the judge LLM response.

    The judge is instructed to respond with JSON like:
        {"score": 8, "reasoning": "The answer is relevant because..."}

    But LLMs don't always follow instructions perfectly, so we have fallbacks:
      1. Try to find and parse a JSON object in the response
      2. Fallback: extract the first number as the score
      3. Last resort: return a default score of 5
    """
    # Try to parse JSON from the response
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

    # Fallback: try to find any number in the response
    numbers = re.findall(r'\b(\d+(?:\.\d+)?)\b', text)
    if numbers:
        return {"score": min(float(numbers[0]), 10), "reasoning": text[:200]}

    return {"score": 5.0, "reasoning": "Could not parse judge response"}


# ---------------------------------------------------------------------------
# Judge evaluation function
# ---------------------------------------------------------------------------

@observe(name="judge-evaluation")
def evaluate_with_judge(
    question: str,
    answer: str,
    dimension: str,
    reference: str = "",
) -> dict:
    """Use the LLM as a judge to evaluate an answer on a specific dimension.

    This creates a child span named "judge-evaluation" under the current trace.
    The span output contains the raw judge response, parsed score, and reasoning.

    Low temperature (0.1) is used for consistent, reproducible judging.
    """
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

    # Record the parsed result as the span output
    langfuse.update_current_span(
        output={"raw_judge_response": raw_response, **result},
    )

    return result


# ---------------------------------------------------------------------------
# Full pipeline: generate → judge on multiple dimensions
# ---------------------------------------------------------------------------

@observe(name="generate-and-evaluate")
def generate_and_evaluate(question: str, reference: str = "") -> dict:
    """Generate an answer, then evaluate it across multiple dimensions.

    Creates a trace with:
      - An "answer-generation" generation span (the app's answer)
      - One "judge-evaluation" span per dimension (relevance, conciseness, factuality)

    If a reference answer is provided, factuality is also evaluated.
    """
    trace_id = langfuse.create_trace_id(seed=f"eval-{question[:20]}")

    langfuse.update_current_span(
        metadata={"question": question, "tags": ["demo-llm-judge", "evaluation"]},
    )

    # Step 1: Generate the answer
    print(f"\n❓ Question: {question}")

    with langfuse.start_as_current_observation(name="answer-generation", as_type="generation", model=MODEL) as gen:
        messages = [
            {"role": "system", "content": load_prompt("06_answer_generation_system.txt")},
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
        dimensions.append("factuality")  # Only evaluate factuality if we have a reference

    for dim in dimensions:
        result = evaluate_with_judge(question, answer, dim, reference)
        eval_results[dim] = result
        normalized_score = result["score"] / 10.0  # Normalize to 0-1

        print(f"   🏅 {dim}: {result['score']}/10 — {result['reasoning'][:80]}")

    langfuse.update_current_span(output={"answer": answer, "evaluations": eval_results})

    langfuse.flush()

    return {"answer": answer, "evaluations": eval_results}


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  Demo 06: LLM-as-a-Judge Evaluations")
    print("=" * 60)

    # Load test cases from external file
    test_cases = load_json("06_eval_test_cases.json")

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
    print("     • Tracing (sidebar): traces show generation + judge spans")
    print("     • Scores (sidebar): judge scores attached to traces")
    print("     • NOTE: LLM-as-a-Judge (sidebar) is for server-side evaluators,")
    print("       not SDK results. See README for setup instructions.")
    print("=" * 60)
