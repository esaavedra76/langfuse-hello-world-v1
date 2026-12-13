"""
Lab 01 - Pipeline / Prompt Chain — OCR Document Processing (smolagents)

Three-stage multimodal OCR pipeline — sends actual document IMAGES to the LLM:
  1. Extract key fields (dates, names, amounts, IDs) from document image
  2. Classify document type (invoice/receipt/letter/form/report) from image
  3. Generate a structured data record from extracted text

Uses smolagents ToolCallingAgent with Langfuse tracing.
Pipeline stages are implemented as tools; image processing uses traced_llm_call
with base64-encoded images via the configured vision adapter.
"""

import sys
import os
import base64

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_smolagents_model, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool
from prompt_loader import load_prompt, load_user_inputs, get_synthetic_image_path

OCR_DATA = load_user_inputs("lab01_ocr_pipeline.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "smolagents"

model = get_smolagents_model()

EXTRACT_PROMPT = load_prompt("lab01_ocr_extract_fields.txt")
CLASSIFY_PROMPT = load_prompt("lab01_ocr_classify_doctype.txt")
GENERATE_PROMPT = load_prompt("lab01_ocr_generate_record.txt")


def _load_image_b64(image_name):
    """Load an image file and return its base64-encoded string."""
    return base64.b64encode(get_synthetic_image_path(image_name).read_bytes()).decode()


@tool
def extract_fields(image_name: str) -> str:
    """Extract key fields from a document image.

    Args:
        image_name: The filename of the document image in synthetic_data/images/.
    """
    img_b64 = _load_image_b64(image_name)
    return traced_llm_call([
        {"role": "system", "content": EXTRACT_PROMPT},
        {"role": "user", "content": "Extract key fields from this document.", "images": [img_b64]},
    ])


@tool
def classify_doctype(image_name: str) -> str:
    """Classify a document image into one type: invoice, receipt, letter, form, or report.

    Args:
        image_name: The filename of the document image in synthetic_data/images/.
    """
    img_b64 = _load_image_b64(image_name)
    return traced_llm_call([
        {"role": "system", "content": CLASSIFY_PROMPT},
        {"role": "user", "content": "Classify this document image.", "images": [img_b64]},
    ])


@tool
def generate_record(fields: str, doc_type: str) -> str:
    """Generate a structured data record from extracted fields and document type.

    Args:
        fields: The extracted fields text from extract_fields.
        doc_type: The document type from classify_doctype.
    """
    return traced_llm_call([
        {"role": "system", "content": GENERATE_PROMPT},
        {"role": "user", "content": f"Document type: {doc_type}\nExtracted fields:\n{fields}"},
    ])


agent = ToolCallingAgent(
    tools=[extract_fields, classify_doctype, generate_record],
    model=model,
    max_steps=6,
)


@observe(name="pipeline-chain", as_type="chain")
def run_pipeline(sample: dict) -> str:
    image_name = sample["image"]
    langfuse.update_current_span(
        input={"image": image_name},
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK, "use_case": "ocr"},
    )

    with Timer("pipeline"):
        result = agent.run(
            f"Process this document image through the pipeline: "
            f"first call extract_fields with image_name='{image_name}', "
            f"then classify_doctype with image_name='{image_name}', "
            f"then generate_record with the extracted fields and classification. "
            f"Return the final structured record."
        )

    result_str = str(result)

    # Score: field-extraction-accuracy
    expected = sample["expected_fields"]
    output_lower = result_str.lower()
    found = sum(1 for v in expected.values() if v.lower() in output_lower)
    accuracy = found / len(expected)
    score_trace(
        "field-extraction-accuracy",
        accuracy,
        comment=f"{found}/{len(expected)} fields found",
    )

    # Score: doc-type-correct (BOOLEAN)
    result_lower_stripped = result_str.strip().lower()
    doc_type = sample["source_type"]
    type_found = doc_type in result_lower_stripped
    score_trace(
        "doc-type-correct",
        type_found,
        data_type="BOOLEAN",
        comment=f"Expected '{doc_type}', present in output: {type_found}",
    )

    langfuse.update_current_span(output=result_str)
    return result_str


if __name__ == "__main__":
    print_header(1, "Pipeline / Prompt Chain — OCR (Multimodal)", FRAMEWORK)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample['source_type']})")
        print(f"  Image: {sample['image']}")

        with propagate_attributes(
            tags=["lab-01", "pipeline", FRAMEWORK, "ocr"],
            metadata={"pattern": "pipeline-chain", "use_case": "ocr"},
        ):
            result = run_pipeline(sample)

        print_result("Result", result)

    print_footer()
