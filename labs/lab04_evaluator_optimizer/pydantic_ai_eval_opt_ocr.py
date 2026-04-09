"""
Lab 04 - Evaluator-Optimizer Loop — OCR Extraction Refinement (Pydantic AI)

Multimodal evaluator-optimizer loop — sends actual document IMAGES to the LLM:
  1. Extractor  - reads the document IMAGE and extracts all structured data
  2. Evaluator  - scores extraction quality (text-only comparison)
  3. Optimizer  - re-reads the IMAGE with feedback to improve extraction

Uses Pydantic AI agents with BinaryContent for multimodal image input
and Langfuse tracing.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_pydantic_model_multimodal, pydantic_model_settings,
    score_trace, print_header, print_result, print_footer, Timer,
)
from pydantic_ai import Agent, BinaryContent
from prompt_loader import load_prompt, load_user_inputs, get_synthetic_image_path

OCR_DATA = load_user_inputs("lab04_ocr_eval_opt.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "pydantic-ai"
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.95

model = get_pydantic_model_multimodal()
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


@observe(name="eval-opt-loop", as_type="chain")
def refine_extraction(sample: dict) -> dict:
    image_name = sample["image"]
    expected_fields = sample["expected_fields"]
    img_bytes = get_synthetic_image_path(image_name).read_bytes()

    langfuse.update_current_span(
        input={"image": image_name},
        metadata={
            "pattern": "evaluator-optimizer",
            "framework": FRAMEWORK,
            "use_case": "ocr",
            "source_type": sample["source_type"],
            "max_iterations": MAX_ITERATIONS,
        },
    )

    # Initial extraction from document image
    extraction = extractor_agent.run_sync(
        [
            "Extract ALL structured data from this document image.",
            BinaryContent(data=img_bytes, media_type="image/jpeg"),
        ],
        model_settings=settings,
    ).output
    overall = 0.0

    for i in range(MAX_ITERATIONS):
        # Evaluate (text-only — compares extraction against expected fields)
        eval_prompt = f"Extraction output:\n{extraction}"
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

        # Optimize — re-read the image with feedback
        extraction = optimizer_agent.run_sync(
            [
                f"Current extraction:\n{extraction}\nFeedback:\n{eval_result}\n\n"
                f"Re-extract data from this document image, addressing the issues above.",
                BinaryContent(data=img_bytes, media_type="image/jpeg"),
            ],
            model_settings=settings,
        ).output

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
