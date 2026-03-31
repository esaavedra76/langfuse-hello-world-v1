#!/usr/bin/env python3
"""
06_llm_as_judge_evals.py — Demonstrates LLM-as-a-Judge evaluation.

Human evaluation doesn't scale. LLM-as-a-Judge uses an LLM to evaluate other
LLM outputs across dimensions like relevance, conciseness, and factuality.

Shows:
  - Registering judge rubric prompts in Langfuse Prompt Management
  - Fetching and compiling judge prompts at runtime (same pattern as demo 02)
  - Linking judge prompts to generations so you can track which rubric version
    produced which scores (visible in Prompts → Linked Generations)
  - Evaluating outputs on multiple dimensions with structured JSON parsing
  - Attaching scores at both span and trace level

UI: After running:
  - Prompts (sidebar): see judge-relevance, judge-conciseness, judge-factuality
    rubric prompts. Click a version → Linked Generations to see evaluations.
  - Tracing (sidebar): traces show answer-generation + judge-evaluation spans.
  - Scores (sidebar): judge scores attached to traces and spans.

IMPORTANT: The LLM-as-a-Judge sidebar page is for configuring Langfuse's
built-in server-side evaluators — it does NOT show SDK evaluation results.
SDK results appear in Tracing (as spans) and Scores (as entries).
"""

import os, sys, json, re
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
# SDK v3 requires request wrapper objects for prompt creation (issue #5d).
from langfuse.api.resources.prompts.types import CreateTextPromptRequest
from ollama_client import OllamaClient
from prompt_loader import load_prompt, load_json

langfuse = get_client()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

openai_client = OllamaClient()

# Judge prompt names in Langfuse — one per evaluation dimension.
# These use {{variable}} syntax (Langfuse template variables), not {variable}
# (Python format strings). The prompts are compiled at runtime via prompt.compile().
JUDGE_PROMPT_NAMES = {
    "relevance": "judge-relevance",
    "conciseness": "judge-conciseness",
    "factuality": "judge-factuality",
}


# ---------------------------------------------------------------------------
# Step 1: Register judge rubric prompts in Langfuse
# ---------------------------------------------------------------------------

def create_judge_prompts():
    """Register the 3 judge rubric prompts in Langfuse Prompt Management.

    This is the production pattern for judge prompts:
      - Store rubrics in Langfuse so they're versioned and inspectable
      - Label them "production" so code fetches by label, not version number
      - When you improve a rubric, create a new version and move the label
      - Linked Generations shows which traces were evaluated with which rubric

    The prompt templates use {{question}}, {{answer}}, {{reference}} as
    Langfuse template variables (double braces). These are substituted at
    runtime via prompt.compile().
    """
    # Map: langfuse prompt name → local file with the rubric template
    prompts_to_create = {
        "judge-relevance": "06_judge_relevance.txt",
        "judge-conciseness": "06_judge_conciseness.txt",
        "judge-factuality": "06_judge_factuality.txt",
    }

    for name, filename in prompts_to_create.items():
        # Load the rubric from the local file.
        # The local files use {variable} (Python format), but Langfuse uses
        # {{variable}}. Convert before storing.
        raw = load_prompt(filename)
        langfuse_template = raw.replace("{question}", "{{question}}") \
                               .replace("{answer}", "{{answer}}") \
                               .replace("{reference}", "{{reference}}")

        # The {{}} in the JSON instruction need to remain literal double braces
        # in the Langfuse template. Langfuse only substitutes known variables,
        # so {{"score": ...}} passes through as-is — no special handling needed.

        print(f"   📝 Registering judge prompt '{name}' ...")
        langfuse.api.prompts.create(request=CreateTextPromptRequest(
            name=name,
            prompt=langfuse_template,
            labels=["production"],
            config={"model": MODEL, "temperature": 0.1, "max_tokens": 200},
        ))

    print("   ✅ Judge prompts registered!\n")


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


# ---------------------------------------------------------------------------
# Judge evaluation function
# ---------------------------------------------------------------------------

@observe(name="judge-evaluation", as_type="generation")
def evaluate_with_judge(
    question: str,
    answer: str,
    dimension: str,
    reference: str = "",
) -> dict:
    """Use the LLM as a judge to evaluate an answer on a specific dimension.

    This function follows the same pattern as demo 02 for prompt management:
      1. Fetch the judge rubric prompt from Langfuse by name + label
      2. Compile it with the actual question/answer/reference
      3. Pass prompt= to update_current_generation() to create the link
      4. Call the LLM and parse the structured JSON response
      5. Attach scores at both span and trace level

    as_type="generation" is required so that:
      - update_current_generation() works (would be silently ignored on a span)
      - The prompt link appears in Prompts → Linked Generations
    """
    # Fetch the rubric prompt from Langfuse (versioned, labeled "production")
    prompt_name = JUDGE_PROMPT_NAMES[dimension]
    prompt = langfuse.get_prompt(prompt_name, label="production")

    # Compile the template — substitutes {{question}}, {{answer}}, {{reference}}
    compiled = prompt.compile(
        question=question,
        answer=answer,
        reference=reference or "Not provided",
    )

    # Link this generation to the judge prompt version
    langfuse.update_current_generation(
        model=MODEL,
        input=compiled,
        prompt=prompt,  # Creates the link in Prompts → Linked Generations
        metadata={"eval_dimension": dimension, "judge_model": MODEL},
    )

    response = openai_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": compiled}],
        max_tokens=200,
        temperature=0.1,  # Low temp for consistent judging
    )

    raw_response = response.choices[0].message.content
    result = parse_judge_response(raw_response)

    # Record the parsed result as the generation output
    langfuse.update_current_generation(
        output={"raw_judge_response": raw_response, **result},
    )

    # Attach the score to THIS span so it appears in the span-level Scores tab
    normalized = result["score"] / 10.0
    langfuse.score_current_span(
        name=f"judge-{dimension}",
        value=normalized,
        data_type="NUMERIC",
        comment=result["reasoning"][:200],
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
      - One "judge-evaluation" generation per dimension, each linked to its
        rubric prompt in Langfuse Prompt Management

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
        dimensions.append("factuality")

    for dim in dimensions:
        result = evaluate_with_judge(question, answer, dim, reference)
        eval_results[dim] = result
        normalized_score = result["score"] / 10.0

        # Also attach the score at the trace level
        langfuse.score_current_trace(
            name=f"judge-{dim}",
            value=normalized_score,
            data_type="NUMERIC",
            comment=result["reasoning"][:200],
        )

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

    # Register judge rubric prompts in Langfuse Prompt Management
    print("\n📋 Registering judge prompts in Langfuse ...")
    create_judge_prompts()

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
    print("     • Prompts (sidebar): see judge-relevance, judge-conciseness,")
    print("       judge-factuality rubrics. Click → Linked Generations.")
    print("     • Tracing (sidebar): traces show generation + judge spans")
    print("     • Scores (sidebar): judge scores at trace and span level")
    print("=" * 60)
