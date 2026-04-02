"""Lab 04 - Evaluator-Optimizer Loop (smolagents)

ToolCallingAgent with generate/evaluate/optimize tools. Uses smolagents + Langfuse.
"""

import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_smolagents_model, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool

QUESTIONS = [
    "Explain the difference between REST and GraphQL APIs. When should you use each?",
    "What is a database index and how does it improve query performance?",
    "How does garbage collection work in Python?",
]

FRAMEWORK = "smolagents"
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.7

SYS_GEN = ("You are a technical expert. Provide clear, accurate, comprehensive "
            "answers to technical questions. Include examples where helpful.")
SYS_EVAL = ("You evaluate technical answers. Score each dimension 0.0-1.0. "
             "Output EXACTLY this format:\nAccuracy: X.X\nCompleteness: X.X\n"
             "Clarity: X.X\nOverall: X.X\n"
             "Feedback: one line of specific improvement suggestions")
SYS_OPT = ("You improve technical answers based on evaluator feedback. "
            "Rewrite the answer to address the specific feedback while keeping what was good.")


@tool
def generate_answer(question: str) -> str:
    """Generate a comprehensive technical answer to a question. Use this first.
    Args:
        question: The technical question to answer.
    Returns:
        A comprehensive technical answer.
    """
    return traced_llm_call([{"role": "system", "content": SYS_GEN},
                            {"role": "user", "content": question}])


@tool
def evaluate_answer(question: str, answer: str) -> str:
    """Score a technical answer on Accuracy, Completeness, Clarity, Overall (0-1). Use after generating or optimizing.
    Args:
        question: The original technical question.
        answer: The answer to evaluate.
    Returns:
        Scores and one line of feedback.
    """
    return traced_llm_call([{"role": "system", "content": SYS_EVAL},
                            {"role": "user", "content": f"Question: {question}\n\nAnswer: {answer}"}])


@tool
def optimize_answer(question: str, answer: str, feedback: str) -> str:
    """Improve a technical answer based on evaluator feedback. Use when Overall score < 0.7.
    Args:
        question: The original technical question.
        answer: The current answer to improve.
        feedback: The evaluator's feedback and scores.
    Returns:
        An improved version of the answer.
    """
    return traced_llm_call([{"role": "system", "content": SYS_OPT},
                            {"role": "user", "content": f"Question: {question}\nCurrent answer: {answer}\nFeedback: {feedback}"}])


smolagents_model = get_smolagents_model()
agent = ToolCallingAgent(
    tools=[generate_answer, evaluate_answer, optimize_answer],
    model=smolagents_model,
    max_steps=10,
)

AGENT_PROMPT = (
    "Answer this technical question using the evaluator-optimizer loop:\n\n"
    "{question}\n\nProcess:\n"
    "1. generate_answer to produce an initial answer\n"
    "2. evaluate_answer to score it\n"
    "3. If Overall < 0.7, optimize_answer with feedback, then evaluate again\n"
    "4. Max {max_iter} evaluation cycles. Return the FINAL answer text."
)


def _parse_overall(text: str) -> float:
    for line in text.split("\n"):
        if "overall" in line.lower():
            try:
                return float(line.split(":")[-1].strip())
            except ValueError:
                pass
    return 0.5


def _extract_eval_scores(agent_obj) -> list[float]:
    """Walk the agent step log to find evaluation scores from tool observations."""
    scores = []
    for step in agent_obj.step_log:
        if hasattr(step, "observations") and step.observations:
            obs = step.observations if isinstance(step.observations, str) else str(step.observations)
            if "overall" in obs.lower():
                scores.append(_parse_overall(obs))
    return scores


@observe(name="eval-opt-loop")
def refine_answer(question: str) -> dict:
    langfuse.update_current_span(input=question, metadata={
        "pattern": "evaluator-optimizer", "framework": FRAMEWORK,
        "max_iterations": MAX_ITERATIONS,
    })

    response = str(agent.run(AGENT_PROMPT.format(question=question, max_iter=MAX_ITERATIONS)))

    scores = _extract_eval_scores(agent)
    final_score = scores[-1] if scores else 0.5
    converged = final_score >= QUALITY_THRESHOLD

    for idx, s in enumerate(scores):
        score_trace(f"iteration-{idx}-quality", s, comment=f"Iteration {idx} evaluation")
        print(f"    Iteration {idx}: score={s:.2f}")
    score_trace("final-quality", final_score, comment=f"Final after {len(scores)} evaluation(s)")

    langfuse.update_current_span(output=response, metadata={
        "iterations": len(scores), "final_score": final_score, "converged": converged,
    })
    return {"answer": response, "score": final_score,
            "iterations": len(scores), "converged": converged}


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
