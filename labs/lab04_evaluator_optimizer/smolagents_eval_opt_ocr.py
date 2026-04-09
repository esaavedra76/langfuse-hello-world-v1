"""
Lab 04 - Evaluator-Optimizer Loop — OCR Extraction Refinement (smolagents)

Multimodal ToolCallingAgent with extract/evaluate/optimize tools.
Sends actual document IMAGES to the LLM for extraction and optimization:
  1. extract_data     - reads the document IMAGE and extracts all structured data
  2. evaluate_extraction - scores extraction quality (text-only comparison)
  3. optimize_extraction - re-reads the IMAGE with feedback to improve extraction

Uses smolagents ToolCallingAgent with Langfuse tracing.
Image loading happens inside the tools via traced_llm_call with `images` field.
"""

import sys, os, base64

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_smolagents_model, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool
from prompt_loader import load_prompt, load_user_inputs, get_synthetic_image_path

OCR_DATA = load_user_inputs("lab04_ocr_eval_opt.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "smolagents"
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.95

SYS_EXTRACT = load_prompt("lab04_ocr_extractor.txt")
SYS_EVAL = load_prompt("lab04_ocr_evaluator.txt")
SYS_OPT = load_prompt("lab04_ocr_optimizer.txt")


def _load_image_b64(image_name):
    """Load an image file and return its base64-encoded string."""
    return base64.b64encode(get_synthetic_image_path(image_name).read_bytes()).decode()


@tool
def extract_data(image_filename: str) -> str:
    """Extract ALL structured data from a document image. Use this first.
    Args:
        image_filename: The filename of the image to process (e.g. invoice_00_clean.jpg).
    Returns:
        Structured extraction of all fields, values, items, and amounts.
    """
    img_b64 = _load_image_b64(image_filename)
    return traced_llm_call([
        {"role": "system", "content": SYS_EXTRACT},
        {"role": "user", "content": "Extract ALL structured data from this document image.", "images": [img_b64]},
    ])


@tool
def evaluate_extraction(extraction: str) -> str:
    """Score an extraction on Completeness, Accuracy, Structure, Overall (0-1). Use after extracting or optimizing.
    Args:
        extraction: The extraction output to evaluate.
    Returns:
        Scores and list of missing fields.
    """
    return traced_llm_call([
        {"role": "system", "content": SYS_EVAL},
        {"role": "user", "content": f"Extraction output:\n{extraction}"},
    ])


@tool
def optimize_extraction(image_filename: str, extraction: str, feedback: str) -> str:
    """Improve data extraction by re-reading the document image with evaluator feedback. Use when Overall score < 0.7.
    Args:
        image_filename: The filename of the image to re-process.
        extraction: The current extraction to improve.
        feedback: The evaluator's feedback and scores.
    Returns:
        An improved extraction addressing missing fields and accuracy issues.
    """
    img_b64 = _load_image_b64(image_filename)
    return traced_llm_call([
        {"role": "system", "content": SYS_OPT},
        {"role": "user", "content": (
            f"Current extraction:\n{extraction}\n"
            f"Feedback:\n{feedback}\n\n"
            f"Re-extract data from this document image, addressing the issues above."
        ), "images": [img_b64]},
    ])


smolagents_model = get_smolagents_model()
agent = ToolCallingAgent(
    tools=[extract_data, evaluate_extraction, optimize_extraction],
    model=smolagents_model,
    max_steps=10,
)

AGENT_PROMPT = (
    "Extract all structured data from this document image using the evaluator-optimizer loop.\n"
    "Image filename: {image}\n\nProcess:\n"
    "1. extract_data with the image filename to produce an initial extraction\n"
    "2. evaluate_extraction to score it\n"
    "3. If Overall < 0.7, optimize_extraction with image filename, extraction, and feedback, then evaluate again\n"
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
    for step in agent_obj.memory.steps:
        if hasattr(step, "observations") and step.observations:
            obs = step.observations if isinstance(step.observations, str) else str(step.observations)
            if "overall" in obs.lower():
                scores.append(_parse_overall(obs))
    return scores


@observe(name="eval-opt-loop", as_type="chain")
def refine_extraction(sample: dict) -> dict:
    image_name = sample["image"]
    expected_fields = sample["expected_fields"]

    langfuse.update_current_span(input={"image": image_name}, metadata={
        "pattern": "evaluator-optimizer", "framework": FRAMEWORK,
        "use_case": "ocr", "source_type": sample["source_type"],
        "max_iterations": MAX_ITERATIONS,
    })

    response = str(agent.run(
        AGENT_PROMPT.format(image=image_name, max_iter=MAX_ITERATIONS)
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
