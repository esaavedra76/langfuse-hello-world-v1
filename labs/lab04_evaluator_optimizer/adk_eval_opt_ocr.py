"""
Lab 04 - Evaluator-Optimizer Loop — OCR Extraction Refinement (Google ADK)

Multimodal evaluator-optimizer loop — sends actual document IMAGES to the LLM
using Google ADK LlmAgent and inline image parts.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_adk_model, run_adk_agent_sync, adk_image_content,
    score_trace, print_header, print_result, print_footer, Timer,
)
from google.adk.agents import LlmAgent
from prompt_loader import load_prompt, load_user_inputs, get_synthetic_image_path

OCR_DATA = load_user_inputs("lab04_ocr_eval_opt.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "google-adk"
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.95

model = get_adk_model()

extractor_agent = LlmAgent(name="extractor", model=model, instruction=load_prompt("lab04_ocr_extractor.txt"))
evaluator_agent = LlmAgent(name="evaluator", model=model, instruction=load_prompt("lab04_ocr_evaluator.txt"))
optimizer_agent = LlmAgent(name="optimizer", model=model, instruction=load_prompt("lab04_ocr_optimizer.txt"))


def _parse_overall(text: str) -> float:
    for line in text.split("\n"):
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
            "pattern": "evaluator-optimizer", "framework": FRAMEWORK, "use_case": "ocr",
            "source_type": sample["source_type"], "max_iterations": MAX_ITERATIONS,
        },
    )

    extraction = run_adk_agent_sync(
        extractor_agent,
        adk_image_content("Extract ALL structured data from this document image.", img_bytes),
        app_name="lab04-ocr-extractor",
    )
    overall = 0.0

    for i in range(MAX_ITERATIONS):
        eval_result = run_adk_agent_sync(
            evaluator_agent,
            f"Extraction output:\n{extraction}",
            app_name="lab04-ocr-evaluator",
        )
        overall = _parse_overall(eval_result)
        score_trace(f"iteration-{i}-quality", overall, comment=f"Iteration {i} evaluation")

        output_lower = extraction.lower()
        found = sum(1 for f in expected_fields if f.lower() in output_lower)
        field_accuracy = found / len(expected_fields)
        score_trace(f"iteration-{i}-fields", field_accuracy, comment=f"{found}/{len(expected_fields)} fields found")

        print(f"    Iteration {i}: score={overall:.2f}, fields={found}/{len(expected_fields)}")

        if overall >= QUALITY_THRESHOLD:
            langfuse.update_current_span(
                output=extraction,
                metadata={"iterations": i + 1, "final_score": overall,
                          "field_accuracy": field_accuracy, "converged": True},
            )
            return {"extraction": extraction, "score": overall,
                    "field_accuracy": field_accuracy, "iterations": i + 1, "converged": True}

        extraction = run_adk_agent_sync(
            optimizer_agent,
            adk_image_content(
                f"Current extraction:\n{extraction}\nFeedback:\n{eval_result}\n\n"
                f"Re-extract data from this document image, addressing the issues above.",
                img_bytes,
            ),
            app_name="lab04-ocr-optimizer",
        )

    output_lower = extraction.lower()
    found = sum(1 for f in expected_fields if f.lower() in output_lower)
    field_accuracy = found / len(expected_fields)

    score_trace("final-quality", overall)
    score_trace("final-fields", field_accuracy, comment=f"{found}/{len(expected_fields)} fields found")
    langfuse.update_current_span(
        output=extraction,
        metadata={"iterations": MAX_ITERATIONS, "final_score": overall,
                  "field_accuracy": field_accuracy, "converged": False},
    )
    return {"extraction": extraction, "score": overall, "field_accuracy": field_accuracy,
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
