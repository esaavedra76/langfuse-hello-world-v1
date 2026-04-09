"""
Lab 04 - Evaluator-Optimizer Loop (LangGraph)

Cyclic state graph: generate -> evaluate -> [optimize -> evaluate ...] -> END.
Uses LangGraph with Langfuse tracing.
"""

import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from prompt_loader import load_prompt, load_user_inputs

QUESTIONS = load_user_inputs("lab04_questions.json")

FRAMEWORK = "langgraph"
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.95

SYS_GEN = load_prompt("lab04_generator.txt")
SYS_EVAL = load_prompt("lab04_evaluator.txt")
SYS_OPT = load_prompt("lab04_optimizer.txt")


class EvalOptState(TypedDict):
    question: str
    answer: str
    evaluation: str
    score: float
    iteration: int
    converged: bool


def _parse_overall(text: str) -> float:
    for line in text.split("\n"):
        if "overall" in line.lower():
            try:
                return float(line.split(":")[-1].strip())
            except ValueError:
                pass
    return 0.5


@observe(name="generate")
def generate_node(state: EvalOptState) -> dict:
    return {"answer": traced_llm_call([
        {"role": "system", "content": SYS_GEN},
        {"role": "user", "content": state["question"]},
    ])}


@observe(name="evaluate", as_type="evaluator")
def evaluate_node(state: EvalOptState) -> dict:
    eval_text = traced_llm_call([
        {"role": "system", "content": SYS_EVAL},
        {"role": "user", "content": f"Question: {state['question']}\n\nAnswer: {state['answer']}"},
    ])
    overall = _parse_overall(eval_text)
    it = state["iteration"]
    score_trace(f"iteration-{it}-quality", overall, comment=f"Iteration {it} evaluation")
    print(f"    Iteration {it}: score={overall:.2f}")
    return {"evaluation": eval_text, "score": overall,
            "iteration": it + 1, "converged": overall >= QUALITY_THRESHOLD}


@observe(name="optimize")
def optimize_node(state: EvalOptState) -> dict:
    return {"answer": traced_llm_call([
        {"role": "system", "content": SYS_OPT},
        {"role": "user", "content": (f"Question: {state['question']}\n"
                                     f"Current answer: {state['answer']}\n"
                                     f"Feedback: {state['evaluation']}")},
    ])}


@observe(name="should_continue")
def should_continue(state: EvalOptState) -> str:
    if state["converged"] or state["iteration"] >= MAX_ITERATIONS:
        result = "done"
    else:
        result = "optimize"
    langfuse.update_current_span(
        output=result,
        metadata={"score": state["score"], "iteration": state["iteration"], "converged": state["converged"]},
    )
    return result


# Build the cyclic graph
graph = StateGraph(EvalOptState)
graph.add_node("generate", generate_node)
graph.add_node("evaluate", evaluate_node)
graph.add_node("optimize", optimize_node)
graph.add_edge(START, "generate")
graph.add_edge("generate", "evaluate")
graph.add_conditional_edges("evaluate", should_continue, {"optimize": "optimize", "done": END})
graph.add_edge("optimize", "evaluate")  # Loop back!
loop = graph.compile()


@observe(name="eval-opt-loop", as_type="chain")
def refine_answer(question: str) -> dict:
    langfuse.update_current_span(input=question, metadata={
        "pattern": "evaluator-optimizer", "framework": FRAMEWORK,
        "max_iterations": MAX_ITERATIONS,
    })
    result = loop.invoke({"question": question, "answer": "", "evaluation": "",
                          "score": 0.0, "iteration": 0, "converged": False})
    score_trace("final-quality", result["score"])
    langfuse.update_current_span(output=result["answer"], metadata={
        "iterations": result["iteration"], "final_score": result["score"],
        "converged": result["converged"],
    })
    return {"answer": result["answer"], "score": result["score"],
            "iterations": result["iteration"], "converged": result["converged"]}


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
