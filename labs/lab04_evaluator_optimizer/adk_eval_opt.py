"""
Lab 04 - Evaluator-Optimizer Loop (Google ADK)

Technical Q&A refinement using three Google ADK LlmAgents (generator,
evaluator, optimizer) driven by a manual iteration loop.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_adk_model, run_adk_agent_sync,
    score_trace, print_header, print_result, print_footer, Timer,
)
from google.adk.agents import LlmAgent
from prompt_loader import load_prompt, load_user_inputs

QUESTIONS = load_user_inputs("lab04_questions.json")

FRAMEWORK = "google-adk"
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.95

model = get_adk_model()

generator = LlmAgent(name="generator", model=model, instruction=load_prompt("lab04_generator.txt"))
evaluator = LlmAgent(name="evaluator", model=model, instruction=load_prompt("lab04_evaluator.txt"))
optimizer = LlmAgent(name="optimizer", model=model, instruction=load_prompt("lab04_optimizer.txt"))


def _parse_overall(eval_text: str) -> float:
    for line in eval_text.split("\n"):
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
        metadata={
            "pattern": "evaluator-optimizer",
            "framework": FRAMEWORK,
            "max_iterations": MAX_ITERATIONS,
        },
    )

    answer = run_adk_agent_sync(generator, question, app_name="lab04-generator")
    overall = 0.0

    for i in range(MAX_ITERATIONS):
        eval_prompt = f"Question: {question}\n\nAnswer: {answer}"
        eval_result = run_adk_agent_sync(evaluator, eval_prompt, app_name="lab04-evaluator")
        overall = _parse_overall(eval_result)
        score_trace(f"iteration-{i}-quality", overall, comment=f"Iteration {i} evaluation")
        print(f"    Iteration {i}: score={overall:.2f}")

        if overall >= QUALITY_THRESHOLD:
            langfuse.update_current_span(
                output=answer,
                metadata={"iterations": i + 1, "final_score": overall, "converged": True},
            )
            return {"answer": answer, "score": overall, "iterations": i + 1, "converged": True}

        opt_prompt = (
            f"Question: {question}\n"
            f"Current answer: {answer}\n"
            f"Feedback: {eval_result}"
        )
        answer = run_adk_agent_sync(optimizer, opt_prompt, app_name="lab04-optimizer")

    score_trace("final-quality", overall)
    langfuse.update_current_span(
        output=answer,
        metadata={"iterations": MAX_ITERATIONS, "final_score": overall, "converged": False},
    )
    return {"answer": answer, "score": overall, "iterations": MAX_ITERATIONS, "converged": False}


if __name__ == "__main__":
    print_header(4, "Evaluator-Optimizer Loop", FRAMEWORK)

    for i, question in enumerate(QUESTIONS, 1):
        print(f"\n{'─' * 60}")
        print(f"  Question {i}/{len(QUESTIONS)}")
        print(f"  Input: {question[:80]}...")

        with propagate_attributes(
            tags=["lab-04", "evaluator-optimizer", FRAMEWORK],
            metadata={"pattern": "evaluator-optimizer"},
        ):
            with Timer("eval-opt-loop"):
                result = refine_answer(question)

        status = "CONVERGED" if result["converged"] else "MAX ITERATIONS"
        print(f"  Result: score={result['score']:.2f}, "
              f"iterations={result['iterations']}, [{status}]")
        print_result("Answer", result["answer"])

    print_footer()
