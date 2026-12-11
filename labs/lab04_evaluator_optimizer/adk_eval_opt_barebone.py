"""
Lab 04 - Evaluator-Optimizer Loop (Google ADK) [BAREBONE]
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

QUESTIONS = json.loads((Path(__file__).resolve().parents[2] / "synthetic_data" / "user_inputs" / "lab04_questions.json").read_text(encoding="utf-8"))

FRAMEWORK = "google-adk"
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.95

GEN_PROMPT = _load_prompt("lab04_generator", "Produce a clear technical answer to the question.")
EVAL_PROMPT = _load_prompt("lab04_evaluator", "Score the answer on accuracy, completeness, clarity (0-1 each). Output an 'Overall: <float>' line.")
OPT_PROMPT = _load_prompt("lab04_optimizer", "Rewrite the answer incorporating the feedback. Keep it concise.")

model = LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA_BASE)
generator = LlmAgent(name="generator", model=model, instruction=GEN_PROMPT)
evaluator = LlmAgent(name="evaluator", model=model, instruction=EVAL_PROMPT)
optimizer = LlmAgent(name="optimizer", model=model, instruction=OPT_PROMPT)


def run_agent(agent, text: str, *, app: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name=app)

    async def _run():
        session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
        content = types.Content(role="user", parts=[types.Part(text=text)])
        out = ""
        async for event in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
            if event.is_final_response() and event.content and event.content.parts:
                out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


def _parse_overall(text: str) -> float:
    for line in text.split("\n"):
        if "overall" in line.lower():
            try:
                return float(line.split(":")[-1].strip())
            except ValueError:
                pass
    return 0.5


@observe(name="eval-opt-loop", as_type="chain")
def refine_answer(question: str) -> dict:
    langfuse.update_current_span(
        input=question,
        metadata={"pattern": "evaluator-optimizer", "framework": FRAMEWORK, "max_iterations": MAX_ITERATIONS},
    )

    answer = run_agent(generator, question, app="lab04-generator")
    overall = 0.0

    for i in range(MAX_ITERATIONS):
        eval_result = run_agent(evaluator, f"Question: {question}\n\nAnswer: {answer}", app="lab04-evaluator")
        overall = _parse_overall(eval_result)
        score_trace(f"iteration-{i}-quality", overall, comment=f"Iteration {i} evaluation")
        print(f"    Iteration {i}: score={overall:.2f}")

        if overall >= QUALITY_THRESHOLD:
            langfuse.update_current_span(output=answer, metadata={"iterations": i + 1, "final_score": overall, "converged": True})
            return {"answer": answer, "score": overall, "iterations": i + 1, "converged": True}

        answer = run_agent(
            optimizer,
            f"Question: {question}\nCurrent answer: {answer}\nFeedback: {eval_result}",
            app="lab04-optimizer",
        )

    score_trace("final-quality", overall)
    langfuse.update_current_span(output=answer, metadata={"iterations": MAX_ITERATIONS, "final_score": overall, "converged": False})
    return {"answer": answer, "score": overall, "iterations": MAX_ITERATIONS, "converged": False}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 04: Evaluator-Optimizer (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, question in enumerate(QUESTIONS, 1):
        print(f"\n{'─' * 60}  Q{i}: {question[:70]}")
        with propagate_attributes(tags=["lab-04", "evaluator-optimizer", FRAMEWORK, "barebone"]):
            result = refine_answer(question)
        status = "CONVERGED" if result["converged"] else "MAX ITERATIONS"
        print(f"  Result: score={result['score']:.2f}, iters={result['iterations']} [{status}]")

    langfuse.flush()
    print("=" * 70)
