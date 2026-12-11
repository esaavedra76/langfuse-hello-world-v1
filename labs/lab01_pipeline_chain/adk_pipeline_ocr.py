"""
Lab 01 - Pipeline / Prompt Chain — OCR Document Processing (Google ADK)

Three-stage multimodal OCR pipeline — sends actual document IMAGES to the LLM:
  1. Extract key fields (dates, names, amounts, IDs) from document image
  2. Classify document type (invoice/receipt/letter/form/report) from image
  3. Generate a structured data record from extracted text

Uses Google ADK ``LlmAgent`` with inline image parts via the
``adk_image_content`` helper, and Langfuse tracing.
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

OCR_DATA = load_user_inputs("lab01_ocr_pipeline.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "google-adk"

model = get_adk_model()

EXTRACT_PROMPT = load_prompt("lab01_ocr_extract_fields.txt")
CLASSIFY_PROMPT = load_prompt("lab01_ocr_classify_doctype.txt")
GENERATE_PROMPT = load_prompt("lab01_ocr_generate_record.txt")

extract_agent = LlmAgent(name="extract_fields", model=model, instruction=EXTRACT_PROMPT)
classify_agent = LlmAgent(name="classify_doctype", model=model, instruction=CLASSIFY_PROMPT)
generate_agent = LlmAgent(name="generate_record", model=model, instruction=GENERATE_PROMPT)


@observe(name="pipeline-chain", as_type="chain")
def run_pipeline(sample: dict) -> dict:
    image_name = sample["image"]
    img_path = get_synthetic_image_path(image_name)
    img_bytes = img_path.read_bytes()

    langfuse.update_current_span(
        input={"image": image_name},
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK, "use_case": "ocr"},
    )

    # Stage 1 - Extract key fields from document image
    with Timer("extract"):
        fields = run_adk_agent_sync(
            extract_agent,
            adk_image_content("Extract key fields from this document image.", img_bytes),
            app_name="lab01-ocr-extract",
        )
    langfuse.update_current_span(metadata={"stage_1_done": True})

    # Stage 2 - Classify document type from image
    with Timer("classify"):
        classification = run_adk_agent_sync(
            classify_agent,
            adk_image_content("Classify this document image.", img_bytes),
            app_name="lab01-ocr-classify",
        )

    doc_type = classification.strip().lower()

    # Stage 3 - Generate structured record (text-only)
    with Timer("generate"):
        record = run_adk_agent_sync(
            generate_agent,
            f"Document type: {doc_type}\nExtracted fields:\n{fields}",
            app_name="lab01-ocr-generate",
        )

    # Score: field-extraction-accuracy
    expected = sample["expected_fields"]
    output_lower = record.lower()
    found = sum(1 for v in expected.values() if v.lower() in output_lower)
    accuracy = found / len(expected)
    score_trace(
        "field-extraction-accuracy",
        accuracy,
        comment=f"{found}/{len(expected)} fields found",
    )

    # Score: doc-type-correct (BOOLEAN)
    score_trace(
        "doc-type-correct",
        doc_type == sample["source_type"],
        data_type="BOOLEAN",
        comment=f"Classified as '{doc_type}', expected '{sample['source_type']}'",
    )

    langfuse.update_current_span(output=record)
    return {"fields": fields, "doc_type": doc_type, "record": record}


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

        print_result("Fields", result["fields"])
        print_result("Doc Type", result["doc_type"])
        print_result("Record", result["record"])

    print_footer()
