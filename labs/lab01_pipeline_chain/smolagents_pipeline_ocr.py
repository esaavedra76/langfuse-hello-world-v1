"""
Lab 01 - Pipeline / Prompt Chain — OCR Document Processing (smolagents)

Three-stage OCR document processing pipeline:
  1. Extract key fields (dates, names, amounts, IDs) from OCR text
  2. Classify document type (invoice/receipt/letter/form/report)
  3. Generate a structured data record

Uses smolagents ToolCallingAgent with Langfuse tracing.
Pipeline stages are implemented as tools called in sequence by the agent.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_smolagents_model, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool
from prompt_loader import load_prompt, load_user_inputs

OCR_DATA = load_user_inputs("lab01_ocr_pipeline.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "smolagents"

model = get_smolagents_model()


@tool
def extract_fields(ocr_text: str) -> str:
    """Extract key fields (dates, names, amounts, IDs) from OCR document text. Call this tool first with the raw OCR text."""
    content = traced_llm_call([
        {"role": "system", "content": load_prompt("lab01_ocr_extract_fields.txt")},
        {"role": "user", "content": ocr_text},
    ])
    return content


@tool
def classify_doctype(ocr_text: str) -> str:
    """Classify the OCR document into one type: invoice, receipt, letter, form, or report. Call this after extract_fields."""
    content = traced_llm_call([
        {"role": "system", "content": load_prompt("lab01_ocr_classify_doctype.txt")},
        {"role": "user", "content": ocr_text},
    ])
    return content


@tool
def generate_record(ocr_text: str, fields: str, doc_type: str) -> str:
    """Generate a structured data record from OCR text. Call this last after extract_fields and classify_doctype with all previous outputs."""
    content = traced_llm_call([
        {"role": "system", "content": load_prompt("lab01_ocr_generate_record.txt")},
        {"role": "user", "content": f"Document type: {doc_type}\nExtracted fields:\n{fields}\n\nOriginal OCR text:\n{ocr_text}"},
    ])
    return content


agent = ToolCallingAgent(
    tools=[extract_fields, classify_doctype, generate_record],
    model=model,
    max_steps=6,
)


@observe(name="pipeline-chain")
def run_pipeline(sample: dict) -> str:
    ocr_text = sample["ocr_text"]
    langfuse.update_current_span(
        input=ocr_text,
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK, "use_case": "ocr"},
    )

    with Timer("pipeline"):
        result = agent.run(
            f"Process this OCR document through the pipeline: "
            f"first call extract_fields, then classify_doctype, then generate_record. "
            f"Pass the original OCR text and each previous output to the next tool. "
            f"OCR text: {ocr_text}"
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
    print_header(1, "Pipeline / Prompt Chain — OCR", FRAMEWORK)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample['source_type']})")
        print(f"  OCR text: {sample['ocr_text'][:80]}...")

        with propagate_attributes(
            tags=["lab-01", "pipeline", FRAMEWORK, "ocr"],
            metadata={"pattern": "pipeline-chain", "use_case": "ocr"},
        ):
            result = run_pipeline(sample)

        print_result("Result", result)

    print_footer()
