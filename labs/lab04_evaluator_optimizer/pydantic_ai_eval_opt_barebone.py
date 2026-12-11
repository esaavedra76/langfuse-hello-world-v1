"""
Lab 04 - Evaluator-Optimizer Loop (Pydantic AI) [BAREBONE]

Technical Q&A refinement: generate an answer, evaluate its quality,
and iteratively refine until the quality threshold is met (max 3 iterations).
  1. Generator  - produces an answer to a technical question
  2. Evaluator  - scores accuracy, completeness, clarity (0-1 each)
  3. Optimizer  - rewrites the answer incorporating evaluator feedback

Self-contained script -- no imports from shared project modules.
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

# -- Test data -----------------------------------------------------------------

QUESTIONS = [
    "Explain the difference between REST and GraphQL APIs. When should you use each?",
    "What is a database index and how does it improve query performance?",
    "How does garbage collection work in Python?",
    # 8 explicit requirements -- hard to nail all of them in one pass
    "Compare event-driven architecture vs. request-response for a real-time analytics "
    "pipeline handling 50K events/sec. You MUST cover ALL of these: "
    "(1) throughput comparison with numbers, (2) p99 latency analysis, "
    "(3) failure recovery mechanisms for each, (4) back-pressure strategies for each, "
    "(5) operational complexity comparison, (6) a concrete Kafka vs REST example, "
    "(7) cost implications at scale, and (8) when to use a hybrid approach.",
    # 7 explicit requirements -- needs precise protocol-level detail
    "Explain how TLS 1.3 differs from TLS 1.2. You MUST cover ALL of these: "
    "(1) the exact number of round trips for each handshake, "
    "(2) how 0-RTT resumption works and its replay attack risk, "
    "(3) which specific cipher suites were removed and why each was dropped, "
    "(4) how forward secrecy is mandatory vs optional, "
    "(5) the role of HKDF in key derivation, "
    "(6) how server certificate encryption changed, and "
    "(7) performance benchmarks comparing the two versions.",
]
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.95

# -- Inline prompts ------------------------------------------------------------

GENERATOR_PROMPT = _load_prompt("lab04_generator", "You are a technical expert. Provide clear, accurate, comprehensive answers to technical questions. Include examples where helpful.")
EVALUATOR_PROMPT = _load_prompt("lab04_evaluator", (
    "You evaluate technical answers. Score each dimension 0.0-1.0.\n\n"
    "Accuracy: 1.0=all correct, 0.7=minor inaccuracies, 0.4=significant errors\n"
    "Completeness: 1.0=every asked aspect covered with concrete detail. "
    "Deduct 0.1 for each requirement that is missing or only vaguely mentioned. "
    "If the question lists N specific requirements, only give 1.0 if ALL N "
    "are covered in depth.\n"
    "Clarity: 1.0=well-structured and precise, 0.7=some vague sections\n\n"
    "Output EXACTLY this format:\n"
    "Accuracy: X.X\nCompleteness: X.X\nClarity: X.X\n"
    "Overall: X.X\nFeedback: one line of specific improvement suggestions"
))
OPTIMIZER_PROMPT = _load_prompt("lab04_optimizer", "You improve technical answers based on evaluator feedback. Rewrite the answer to address the specific feedback while keeping what was good.")

# -- Framework setup -----------------------------------------------------------

FRAMEWORK = "pydantic-ai"

model = OpenAIChatModel(MODEL, provider=OllamaProvider(base_url=f"{OLLAMA_BASE.rstrip('/')}/v1"))
settings = ModelSettings(max_tokens=2048, temperature=0.7)
eval_settings = ModelSettings(max_tokens=1024, temperature=0.0)

generator_agent = Agent(model, system_prompt=GENERATOR_PROMPT)
evaluator_agent = Agent(model, system_prompt=EVALUATOR_PROMPT)
optimizer_agent = Agent(model, system_prompt=OPTIMIZER_PROMPT)

# -- Helpers -------------------------------------------------------------------

import re as _re


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


def _parse_score(eval_text, dimension):
    """Extract a single numeric score for a dimension from evaluator output."""
    for line in eval_text.split("\n"):
        low = line.lower()
        if low.startswith(dimension) and "met" not in low and "missing" not in low:
            try: return float(line.split(":")[-1].strip())
            except ValueError: pass
    return None


def _parse_completeness_from_verdicts(eval_text):
    """Count FULLY MET / PARTIALLY MET / MISSING verdicts and compute completeness."""
    fully = len(_re.findall(r"FULLY MET", eval_text, _re.IGNORECASE))
    partial = len(_re.findall(r"PARTIALLY MET", eval_text, _re.IGNORECASE))
    missing = len(_re.findall(r"\bMISSING\b", eval_text, _re.IGNORECASE))
    total = fully + partial + missing
    if total == 0:
        return None
    return round((fully + 0.5 * partial) / total, 2)


def _parse_overall(eval_text):
    """Compute overall from sub-scores: Accuracy×0.4 + Completeness×0.4 + Clarity×0.2."""
    acc = _parse_score(eval_text, "accuracy")
    comp = _parse_completeness_from_verdicts(eval_text)
    if comp is None:
        comp = _parse_score(eval_text, "completeness")
    clar = _parse_score(eval_text, "clarity")
    if acc is not None and comp is not None and clar is not None:
        return round(acc * 0.4 + comp * 0.4 + clar * 0.2, 2)
    stated = _parse_score(eval_text, "overall")
    return stated if stated is not None else 0.5


# -- Evaluator-Optimizer Loop --------------------------------------------------


@observe(name="eval-opt-loop", as_type="chain")
def refine_answer(question: str) -> dict:
    langfuse.update_current_span(
        input=question,
        metadata={
            "pattern": "evaluator-optimizer",
            "framework": FRAMEWORK,
            "max_iterations": MAX_ITERATIONS,
        },
    )

    # Initial generation
    answer = generator_agent.run_sync(question, model_settings=settings).output
    overall = 0.0

    for i in range(MAX_ITERATIONS):
        # Evaluate
        eval_prompt = f"Question: {question}\n\nAnswer: {answer}"
        eval_result = evaluator_agent.run_sync(eval_prompt, model_settings=eval_settings).output
        overall = _parse_overall(eval_result)

        score_trace(
            f"iteration-{i}-quality", overall,
            comment=f"Iteration {i} evaluation",
        )
        print(f"    Iteration {i}: score={overall:.2f}")

        if overall >= QUALITY_THRESHOLD:
            langfuse.update_current_span(
                output=answer,
                metadata={"iterations": i + 1, "final_score": overall, "converged": True},
            )
            return {"answer": answer, "score": overall, "iterations": i + 1, "converged": True}

        # Optimize
        opt_prompt = (
            f"Question: {question}\n"
            f"Current answer: {answer}\n"
            f"Feedback: {eval_result}"
        )
        answer = optimizer_agent.run_sync(opt_prompt, model_settings=settings).output

    score_trace("final-quality", overall)
    langfuse.update_current_span(
        output=answer,
        metadata={"iterations": MAX_ITERATIONS, "final_score": overall, "converged": False},
    )
    return {"answer": answer, "score": overall, "iterations": MAX_ITERATIONS, "converged": False}


# -- Main ----------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print(f"  Lab 04: Evaluator-Optimizer Loop (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, question in enumerate(QUESTIONS, 1):
        print(f"\n{'---' * 20}")
        print(f"  Question {i}/{len(QUESTIONS)}")
        print(f"  Input: {question[:80]}...")

        with propagate_attributes(tags=["lab-04", "evaluator-optimizer", FRAMEWORK, "barebone"]):
            t0 = time.perf_counter()
            result = refine_answer(question)
            elapsed = time.perf_counter() - t0

        status = "CONVERGED" if result["converged"] else "MAX ITERATIONS"
        print(f"  Result: score={result['score']:.2f}, "
              f"iterations={result['iterations']}, [{status}] ({elapsed:.2f}s)")
        display = result["answer"][:300] + ("..." if len(result["answer"]) > 300 else "")
        print(f"\n  [Answer] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
