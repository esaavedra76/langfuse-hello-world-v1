"""
Lab 04 - Evaluator-Optimizer Loop — OCR Extraction Refinement (smolagents)

ToolCallingAgent with extract/evaluate/optimize tools.
Extract structured data from OCR text, evaluate against expected fields,
and iteratively refine until the quality threshold is met (max 3 iterations).

Uses smolagents ToolCallingAgent with Langfuse tracing.
"""

import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_smolagents_model, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool
from prompt_loader import load_prompt, load_user_inputs

OCR_DATA = load_user_inputs("lab04_ocr_eval_opt.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "smolagents"
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.7

SYS_EXTRACT = load_prompt("lab04_ocr_extractor.txt")
SYS_EVAL = load_prompt("lab04_ocr_evaluator.txt")
SYS_OPT = load_prompt("lab04_ocr_optimizer.txt")


@tool
def extract_data(ocr_text: str) -> str:
    """Extract ALL structured data from OCR document text. Use this first.
    Args:
        ocr_text: The raw OCR text to extract data from.
    Returns:
        Structured extraction of all fields, values, items, and amounts.
    """
    return traced_llm_call([{"role": "system", "content": SYS_EXTRACT},
                            {"role": "user", "content": ocr_text}])


@tool
def evaluate_extraction(ocr_text: str, extraction: str) -> str:
    """Score an OCR extraction on Completeness, Accuracy, Structure, Overall (0-1). Use after extracting or optimizing.
    Args:
        ocr_text: The original OCR text.
        extraction: The extraction output to evaluate.
    Returns:
        Scores and list of missing fields.
    """
    return traced_llm_call([{"role": "system", "content": SYS_EVAL},
                            {"role": "user", "content": (
                                f"OCR text:\n{ocr_text}\n\n"
                                f"Extraction output:\n{extraction}"
                            )}])


@tool
def optimize_extraction(ocr_text: str, extraction: str, feedback: str) -> str:
    """Improve OCR data extraction based on evaluator feedback. Use when Overall score < 0.7.
    Args:
        ocr_text: The original OCR text.
        extraction: The current extraction to improve.
        feedback: The evaluator's feedback and scores.
    Returns:
        An improved extraction addressing missing fields and accuracy issues.
    """
    return traced_llm_call([{"role": "system", "content": SYS_OPT},
                            {"role": "user", "content": (
                                f"OCR text:\n{ocr_text}\n"
                                f"Current extraction:\n{extraction}\n"
                                f"Feedback:\n{feedback}"
                            )}])


smolagents_model = get_smolagents_model()
agent = ToolCallingAgent(
    tools=[extract_data, evaluate_extraction, optimize_extraction],
    model=smolagents_model,
    max_steps=10,
)

AGENT_PROMPT = (
    "Extract all structured data from this OCR text using the evaluator-optimizer loop:\n\n"
    "{ocr_text}\n\nProcess:\n"
    "1. extract_data to produce an initial extraction\n"
    "2. evaluate_extraction to score it\n"
    "3. If Overall < 0.7, optimize_extraction with feedback, then evaluate again\n"
    "4. Max {max_iter} evaluation cycles. Return the FINAL extraction text."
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


def _extract_last_extraction(agent_obj) -> str:
    """Walk the agent step log to find the last extraction output."""
    last = ""
    for step in agent_obj.step_log:
        if hasattr(step, "observations") and step.observations:
            obs = step.observations if isinstance(step.observations, str) else str(step.observations)
            # Extraction outputs are long and don't contain "overall" scoring lines
            if "overall" not in obs.lower() and len(obs) > 50:
                last = obs
    return last


@observe(name="eval-opt-loop")
def refine_extraction(sample: dict) -> dict:
    ocr_text = sample["ocr_text"]
    expected_fields = sample["expected_fields"]

    langfuse.update_current_span(input=ocr_text, metadata={
        "pattern": "evaluator-optimizer", "framework": FRAMEWORK,
        "use_case": "ocr", "source_type": sample["source_type"],
        "max_iterations": MAX_ITERATIONS,
    })

    response = str(agent.run(
        AGENT_PROMPT.format(ocr_text=ocr_text, max_iter=MAX_ITERATIONS)
    ))

    scores = _extract_eval_scores(agent)
    final_score = scores[-1] if scores else 0.5
    converged = final_score >= QUALITY_THRESHOLD

    # Field-level accuracy on the final response
    output_lower = response.lower()
    found = sum(1 for f in expected_fields if f.lower() in output_lower)
    field_accuracy = found / len(expected_fields)

    for idx, s in enumerate(scores):
        score_trace(f"iteration-{idx}-quality", s, comment=f"Iteration {idx} evaluation")
        print(f"    Iteration {idx}: score={s:.2f}")

    score_trace("final-quality", final_score, comment=f"Final after {len(scores)} evaluation(s)")
    score_trace("final-fields", field_accuracy,
                comment=f"{found}/{len(expected_fields)} fields found")

    langfuse.update_current_span(output=response, metadata={
        "iterations": len(scores), "final_score": final_score,
        "field_accuracy": field_accuracy, "converged": converged,
    })
    return {"extraction": response, "score": final_score,
            "field_accuracy": field_accuracy,
            "iterations": len(scores), "converged": converged}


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
