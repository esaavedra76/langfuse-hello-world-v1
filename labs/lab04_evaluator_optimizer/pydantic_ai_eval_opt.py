"""
Lab 04 - Evaluator-Optimizer Loop (Pydantic AI)

Technical Q&A refinement: generate an answer, evaluate its quality,
and iteratively refine until the quality threshold is met (max 3 iterations).
  1. Generator  - produces an answer to a technical question
  2. Evaluator  - scores accuracy, completeness, clarity (0-1 each)
  3. Optimizer  - rewrites the answer incorporating evaluator feedback

Uses Pydantic AI agents with Langfuse tracing.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_pydantic_model, pydantic_model_settings,
    score_trace, print_header, print_result, print_footer, Timer,
)
from pydantic_ai import Agent

QUESTIONS = [
    "Explain the difference between REST and GraphQL APIs. When should you use each?",
    "What is a database index and how does it improve query performance?",
    "How does garbage collection work in Python?",
]

FRAMEWORK = "pydantic-ai"
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.7

model = get_pydantic_model()
settings = pydantic_model_settings()

generator_agent = Agent(
    model,
    system_prompt=(
        "You are a technical expert. Provide clear, accurate, comprehensive "
        "answers to technical questions. Include examples where helpful."
    ),
)

evaluator_agent = Agent(
    model,
    system_prompt=(
        "You evaluate technical answers. Score each dimension 0.0-1.0. "
        "Output EXACTLY this format:\n"
        "Accuracy: X.X\nCompleteness: X.X\nClarity: X.X\nOverall: X.X\n"
        "Feedback: one line of specific improvement suggestions"
    ),
)

optimizer_agent = Agent(
    model,
    system_prompt=(
        "You improve technical answers based on evaluator feedback. "
        "Rewrite the answer to address the specific feedback while "
        "keeping what was good."
    ),
)


def _parse_overall(eval_text: str) -> float:
    """Extract the Overall score from evaluator output."""
    for line in eval_text.split("\n"):
        if "overall" in line.lower():
            try:
                return float(line.split(":")[-1].strip())
            except ValueError:
                pass
    return 0.5


@observe(name="eval-opt-loop")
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
        eval_result = evaluator_agent.run_sync(eval_prompt, model_settings=settings).output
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
