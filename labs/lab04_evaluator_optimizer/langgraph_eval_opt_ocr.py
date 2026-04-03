"""
Lab 04 - Evaluator-Optimizer Loop — OCR Extraction Refinement (LangGraph)

Cyclic StateGraph: extract -> evaluate -> [optimize -> evaluate ...] -> END.
Extract structured data from OCR text, evaluate against expected fields,
and iteratively refine until the quality threshold is met (max 3 iterations).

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

OCR_DATA = load_user_inputs("lab04_ocr_eval_opt.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "langgraph"
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.7

SYS_EXTRACT = load_prompt("lab04_ocr_extractor.txt")
SYS_EVAL = load_prompt("lab04_ocr_evaluator.txt")
SYS_OPT = load_prompt("lab04_ocr_optimizer.txt")


class EvalOptState(TypedDict):
    ocr_text: str
    expected_fields: list[str]
    extraction: str
    evaluation: str
    score: float
    field_accuracy: float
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


@observe(name="extract")
def extract_node(state: EvalOptState) -> dict:
    return {"extraction": traced_llm_call([
        {"role": "system", "content": SYS_EXTRACT},
        {"role": "user", "content": state["ocr_text"]},
    ])}


@observe(name="evaluate")
def evaluate_node(state: EvalOptState) -> dict:
    eval_text = traced_llm_call([
        {"role": "system", "content": SYS_EVAL},
        {"role": "user", "content": (
            f"OCR text:\n{state['ocr_text']}\n\n"
            f"Extraction output:\n{state['extraction']}"
        )},
    ])
    overall = _parse_overall(eval_text)
    it = state["iteration"]

    score_trace(f"iteration-{it}-quality", overall, comment=f"Iteration {it} evaluation")

    # Field-level accuracy
    output_lower = state["extraction"].lower()
    expected = state["expected_fields"]
    found = sum(1 for f in expected if f.lower() in output_lower)
    field_accuracy = found / len(expected)
    score_trace(f"iteration-{it}-fields", field_accuracy,
                comment=f"{found}/{len(expected)} fields found")

    print(f"    Iteration {it}: score={overall:.2f}, fields={found}/{len(expected)}")

    return {"evaluation": eval_text, "score": overall,
            "field_accuracy": field_accuracy,
            "iteration": it + 1, "converged": overall >= QUALITY_THRESHOLD}


@observe(name="optimize")
def optimize_node(state: EvalOptState) -> dict:
    return {"extraction": traced_llm_call([
        {"role": "system", "content": SYS_OPT},
        {"role": "user", "content": (
            f"OCR text:\n{state['ocr_text']}\n"
            f"Current extraction:\n{state['extraction']}\n"
            f"Feedback:\n{state['evaluation']}"
        )},
    ])}


def should_continue(state: EvalOptState) -> str:
    if state["converged"] or state["iteration"] >= MAX_ITERATIONS:
        return "done"
    return "optimize"


# Build the cyclic graph
graph = StateGraph(EvalOptState)
graph.add_node("extract", extract_node)
graph.add_node("evaluate", evaluate_node)
graph.add_node("optimize", optimize_node)
graph.add_edge(START, "extract")
graph.add_edge("extract", "evaluate")
graph.add_conditional_edges("evaluate", should_continue, {"optimize": "optimize", "done": END})
graph.add_edge("optimize", "evaluate")  # Loop back!
loop = graph.compile()


@observe(name="eval-opt-loop")
def refine_extraction(sample: dict) -> dict:
    ocr_text = sample["ocr_text"]
    expected_fields = sample["expected_fields"]

    langfuse.update_current_span(input=ocr_text, metadata={
        "pattern": "evaluator-optimizer", "framework": FRAMEWORK,
        "use_case": "ocr", "source_type": sample["source_type"],
        "max_iterations": MAX_ITERATIONS,
    })

    result = loop.invoke({
        "ocr_text": ocr_text,
        "expected_fields": expected_fields,
        "extraction": "",
        "evaluation": "",
        "score": 0.0,
        "field_accuracy": 0.0,
        "iteration": 0,
        "converged": False,
    })

    score_trace("final-quality", result["score"])
    score_trace("final-fields", result["field_accuracy"],
                comment=f"Final field accuracy")

    langfuse.update_current_span(output=result["extraction"], metadata={
        "iterations": result["iteration"], "final_score": result["score"],
        "field_accuracy": result["field_accuracy"],
        "converged": result["converged"],
    })
    return {"extraction": result["extraction"], "score": result["score"],
            "field_accuracy": result["field_accuracy"],
            "iterations": result["iteration"], "converged": result["converged"]}


if __name__ == "__main__":
    print_header(4, "Evaluator-Optimizer Loop — OCR", FRAMEWORK)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample['source_type']})")
        print(f"  OCR text: {sample['ocr_text'][:80]}...")

        with propagate_attributes(
            tags=["lab-04", "evaluator-optimizer", FRAMEWORK, "ocr"],
            metadata={"pattern": "evaluator-optimizer", "use_case": "ocr"},
        ):
            with Timer("eval-opt-loop"):
                result = refine_extraction(sample)

        status = "CONVERGED" if result["converged"] else "MAX ITERATIONS"
        print(f"  Result: score={result['score']:.2f}, "
              f"fields={result['field_accuracy']:.0%}, "
              f"iterations={result['iterations']}, [{status}]")
        print_result("Extraction", result["extraction"])

    print_footer()
