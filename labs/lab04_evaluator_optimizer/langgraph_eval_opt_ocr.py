"""
Lab 04 - Evaluator-Optimizer Loop — OCR Extraction Refinement (LangGraph)

Multimodal cyclic StateGraph: extract -> evaluate -> [optimize -> evaluate ...] -> END.
Sends actual document IMAGES to the LLM for extraction and optimization:
  1. Extractor  - reads the document IMAGE via base64 `images` field
  2. Evaluator  - scores extraction quality (text-only comparison)
  3. Optimizer  - re-reads the IMAGE with feedback to improve extraction

Uses LangGraph StateGraph with Langfuse tracing.
Images are sent as base64 via the Ollama native API `images` field.
"""

import sys, os, base64

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from prompt_loader import load_prompt, load_user_inputs, get_synthetic_image_path

OCR_DATA = load_user_inputs("lab04_ocr_eval_opt.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "langgraph"
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.95

SYS_EXTRACT = load_prompt("lab04_ocr_extractor.txt")
SYS_EVAL = load_prompt("lab04_ocr_evaluator.txt")
SYS_OPT = load_prompt("lab04_ocr_optimizer.txt")


def _load_image_b64(image_name):
    """Load an image file and return its base64-encoded string."""
    return base64.b64encode(get_synthetic_image_path(image_name).read_bytes()).decode()


class EvalOptState(TypedDict):
    image: str              # image filename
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
    img_b64 = _load_image_b64(state["image"])
    return {"extraction": traced_llm_call([
        {"role": "system", "content": SYS_EXTRACT},
        {"role": "user", "content": "Extract ALL structured data from this document image.", "images": [img_b64]},
    ])}


@observe(name="evaluate", as_type="evaluator")
def evaluate_node(state: EvalOptState) -> dict:
    # Evaluator is text-only — compares extraction against expected content
    eval_text = traced_llm_call([
        {"role": "system", "content": SYS_EVAL},
        {"role": "user", "content": f"Extraction output:\n{state['extraction']}"},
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
    # Optimizer re-reads the image with feedback
    img_b64 = _load_image_b64(state["image"])
    return {"extraction": traced_llm_call([
        {"role": "system", "content": SYS_OPT},
        {"role": "user", "content": (
            f"Current extraction:\n{state['extraction']}\n"
            f"Feedback:\n{state['evaluation']}\n\n"
            f"Re-extract data from this document image, addressing the issues above."
        ), "images": [img_b64]},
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
graph.add_node("extract", extract_node)
graph.add_node("evaluate", evaluate_node)
graph.add_node("optimize", optimize_node)
graph.add_edge(START, "extract")
graph.add_edge("extract", "evaluate")
graph.add_conditional_edges("evaluate", should_continue, {"optimize": "optimize", "done": END})
graph.add_edge("optimize", "evaluate")  # Loop back!
loop = graph.compile()


@observe(name="eval-opt-loop", as_type="chain")
def refine_extraction(sample: dict) -> dict:
    image_name = sample["image"]
    expected_fields = sample["expected_fields"]

    langfuse.update_current_span(input={"image": image_name}, metadata={
        "pattern": "evaluator-optimizer", "framework": FRAMEWORK,
        "use_case": "ocr", "source_type": sample["source_type"],
        "max_iterations": MAX_ITERATIONS,
    })

    result = loop.invoke({
        "image": image_name,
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
    print_header(4, "Evaluator-Optimizer Loop — OCR (Multimodal)", FRAMEWORK)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample['source_type']})")
        print(f"  Image: {sample['image']}")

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
