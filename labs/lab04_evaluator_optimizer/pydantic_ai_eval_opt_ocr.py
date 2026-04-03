"""
Lab 04 - Evaluator-Optimizer Loop — OCR Extraction Refinement (Pydantic AI)

Extract structured data from OCR text, evaluate against expected fields,
and iteratively refine until the quality threshold is met (max 3 iterations).
  1. Extractor  - pulls all structured data from OCR text
  2. Evaluator  - scores completeness, accuracy, structure (0-1 each)
  3. Optimizer  - re-extracts addressing missing fields / accuracy issues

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
from prompt_loader import load_prompt, load_user_inputs

OCR_DATA = load_user_inputs("lab04_ocr_eval_opt.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "pydantic-ai"
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.7

model = get_pydantic_model()
settings = pydantic_model_settings()

extractor_agent = Agent(
    model,
    system_prompt=load_prompt("lab04_ocr_extractor.txt"),
)

evaluator_agent = Agent(
    model,
    system_prompt=load_prompt("lab04_ocr_evaluator.txt"),
)

optimizer_agent = Agent(
    model,
    system_prompt=load_prompt("lab04_ocr_optimizer.txt"),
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
def refine_extraction(sample: dict) -> dict:
    ocr_text = sample["ocr_text"]
    expected_fields = sample["expected_fields"]

    langfuse.update_current_span(
        input=ocr_text,
        metadata={
            "pattern": "evaluator-optimizer",
            "framework": FRAMEWORK,
            "use_case": "ocr",
            "source_type": sample["source_type"],
            "max_iterations": MAX_ITERATIONS,
        },
    )

    # Initial extraction
    extraction = extractor_agent.run_sync(ocr_text, model_settings=settings).output
    overall = 0.0

    for i in range(MAX_ITERATIONS):
        # Evaluate
        eval_prompt = f"OCR text:\n{ocr_text}\n\nExtraction output:\n{extraction}"
        eval_result = evaluator_agent.run_sync(eval_prompt, model_settings=settings).output
        overall = _parse_overall(eval_result)

        score_trace(
            f"iteration-{i}-quality", overall,
            comment=f"Iteration {i} evaluation",
        )

        # Field-level accuracy
        output_lower = extraction.lower()
        found = sum(1 for f in expected_fields if f.lower() in output_lower)
        field_accuracy = found / len(expected_fields)
        score_trace(
            f"iteration-{i}-fields", field_accuracy,
            comment=f"{found}/{len(expected_fields)} fields found",
        )

        print(f"    Iteration {i}: score={overall:.2f}, fields={found}/{len(expected_fields)}")

        if overall >= QUALITY_THRESHOLD:
            langfuse.update_current_span(
                output=extraction,
                metadata={"iterations": i + 1, "final_score": overall,
                          "field_accuracy": field_accuracy, "converged": True},
            )
            return {"extraction": extraction, "score": overall,
                    "field_accuracy": field_accuracy,
                    "iterations": i + 1, "converged": True}

        # Optimize
        opt_prompt = (
            f"OCR text:\n{ocr_text}\n"
            f"Current extraction:\n{extraction}\n"
            f"Feedback:\n{eval_result}"
        )
        extraction = optimizer_agent.run_sync(opt_prompt, model_settings=settings).output

    # Final field-level accuracy
    output_lower = extraction.lower()
    found = sum(1 for f in expected_fields if f.lower() in output_lower)
    field_accuracy = found / len(expected_fields)

    score_trace("final-quality", overall)
    score_trace("final-fields", field_accuracy,
                comment=f"{found}/{len(expected_fields)} fields found")
    langfuse.update_current_span(
        output=extraction,
        metadata={"iterations": MAX_ITERATIONS, "final_score": overall,
                  "field_accuracy": field_accuracy, "converged": False},
    )
    return {"extraction": extraction, "score": overall,
            "field_accuracy": field_accuracy,
            "iterations": MAX_ITERATIONS, "converged": False}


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
