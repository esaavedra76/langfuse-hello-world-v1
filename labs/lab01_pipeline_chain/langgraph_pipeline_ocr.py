"""
Lab 01 - Pipeline / Prompt Chain — OCR Document Processing (LangGraph)

Three-stage OCR document processing pipeline using LangGraph StateGraph:
  1. Extract key fields (dates, names, amounts, IDs) from OCR text
  2. Classify document type (invoice/receipt/letter/form/report)
  3. Generate a structured data record

Uses LangGraph StateGraph with Langfuse tracing.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from prompt_loader import load_prompt, load_user_inputs

OCR_DATA = load_user_inputs("lab01_ocr_pipeline.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "langgraph"


class PipelineState(TypedDict):
    ocr_text: str
    fields: str
    doc_type: str
    record: str


EXTRACT_SYS = load_prompt("lab01_ocr_extract_fields.txt")
CLASSIFY_SYS = load_prompt("lab01_ocr_classify_doctype.txt")
GENERATE_SYS = load_prompt("lab01_ocr_generate_record.txt")


@observe(name="extract-fields")
def extract_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": EXTRACT_SYS},
        {"role": "user", "content": state["ocr_text"]},
    ])
    langfuse.update_current_span(output=content)
    return {"fields": content}


@observe(name="classify-doctype")
def classify_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": CLASSIFY_SYS},
        {"role": "user", "content": state["ocr_text"]},
    ])
    langfuse.update_current_span(output=content)
    return {"doc_type": content.strip().lower()}


@observe(name="generate-record")
def generate_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": GENERATE_SYS},
        {"role": "user", "content": f"Document type: {state['doc_type']}\nExtracted fields:\n{state['fields']}\n\nOriginal OCR text:\n{state['ocr_text']}"},
    ])
    langfuse.update_current_span(output=content)
    return {"record": content}


# Build the graph: extract -> classify -> generate
graph = StateGraph(PipelineState)
graph.add_node("extract", extract_node)
graph.add_node("classify", classify_node)
graph.add_node("generate", generate_node)
graph.add_edge(START, "extract")
graph.add_edge("extract", "classify")
graph.add_edge("classify", "generate")
graph.add_edge("generate", END)
pipeline = graph.compile()


@observe(name="pipeline-chain")
def run_pipeline(sample: dict) -> dict:
    ocr_text = sample["ocr_text"]
    langfuse.update_current_span(
        input=ocr_text,
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK, "use_case": "ocr"},
    )

    with Timer("pipeline"):
        result = pipeline.invoke(
            {"ocr_text": ocr_text, "fields": "", "doc_type": "", "record": ""}
        )

    doc_type = result["doc_type"]

    # Score: field-extraction-accuracy
    expected = sample["expected_fields"]
    output_lower = result["record"].lower()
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

    langfuse.update_current_span(output=result["record"])
    return {
        "fields": result["fields"],
        "doc_type": doc_type,
        "record": result["record"],
    }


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

        print_result("Fields", result["fields"])
        print_result("Doc Type", result["doc_type"])
        print_result("Record", result["record"])

    print_footer()
