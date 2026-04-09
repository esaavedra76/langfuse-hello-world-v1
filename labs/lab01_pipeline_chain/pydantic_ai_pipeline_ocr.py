"""
Lab 01 - Pipeline / Prompt Chain — OCR Document Processing (Pydantic AI)

Three-stage multimodal OCR pipeline — sends actual document IMAGES to the LLM:
  1. Extract key fields (dates, names, amounts, IDs) from document image
  2. Classify document type (invoice/receipt/letter/form/report) from image
  3. Generate a structured data record from extracted text

Uses Pydantic AI Agents with BinaryContent for multimodal image input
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

OCR_DATA = load_user_inputs("lab01_ocr_pipeline.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "pydantic-ai"

model = get_pydantic_model_multimodal()

EXTRACT_PROMPT = load_prompt("lab01_ocr_extract_fields.txt")
CLASSIFY_PROMPT = load_prompt("lab01_ocr_classify_doctype.txt")
GENERATE_PROMPT = load_prompt("lab01_ocr_generate_record.txt")

extract_agent = Agent(model, system_prompt=EXTRACT_PROMPT)
classify_agent = Agent(model, system_prompt=CLASSIFY_PROMPT)
generate_agent = Agent(model, system_prompt=GENERATE_PROMPT)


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
        fields = extract_agent.run_sync(
            [
                "Extract key fields from this document image.",
                BinaryContent(data=img_bytes, media_type="image/jpeg"),
            ],
            model_settings=pydantic_model_settings(),
        )
    langfuse.update_current_span(metadata={"stage_1_done": True})

    # Stage 2 - Classify document type from image
    with Timer("classify"):
        classification = classify_agent.run_sync(
            [
                "Classify this document image.",
                BinaryContent(data=img_bytes, media_type="image/jpeg"),
            ],
            model_settings=pydantic_model_settings(),
        )

    doc_type = classification.output.strip().lower()

    # Stage 3 - Generate structured record (text-only, uses previous outputs)
    with Timer("generate"):
        record = generate_agent.run_sync(
            f"Document type: {doc_type}\nExtracted fields:\n{fields.output}",
            model_settings=pydantic_model_settings(),
        )

    # Score: field-extraction-accuracy
    expected = sample["expected_fields"]
    output_lower = record.output.lower()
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

    langfuse.update_current_span(output=record.output)
    return {
        "fields": fields.output,
        "doc_type": doc_type,
        "record": record.output,
    }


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
