"""
Lab 03 - Parallelization — OCR Document Multi-Analysis (LangGraph)

Three parallel multimodal analyses on document IMAGES + aggregation
using fan-out / fan-in:
  1. Entity Extraction     (PERSON, ORG, DATE, MONEY, ID)
  2. Key-Value Extraction  (labelled fields as Key: Value pairs)
  3. Anomaly Detection     (math errors, missing fields, inconsistencies)
  4. Aggregator            (unified document profile from text results)

Fan-out from START to 3 parallel nodes that each send the document image
via base64 in OpenAI vision format. Aggregate node receives text only.
Uses LangGraph StateGraph with Langfuse tracing.
"""

import sys
import os
import base64

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from prompt_loader import load_prompt, load_user_inputs, get_synthetic_image_path

OCR_DATA = load_user_inputs("lab03_ocr_parallel.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "langgraph"

ENTITIES_PROMPT = load_prompt("lab03_ocr_extract_entities.txt")
KVPAIRS_PROMPT = load_prompt("lab03_ocr_extract_kvpairs.txt")
ANOMALIES_PROMPT = load_prompt("lab03_ocr_detect_anomalies.txt")
AGGREGATE_PROMPT = load_prompt("lab03_ocr_aggregate.txt")


class AnalysisState(TypedDict):
    image_b64: str
    entities: str
    fields: str
    anomalies: str
    summary: str


def _llm_node_with_image(system_prompt: str, user_text: str, image_b64: str) -> str:
    """Call traced_llm_call with an image via configured vision adapter."""
    return traced_llm_call([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text, "images": [image_b64]},
    ])


def _llm_node_text(system_prompt: str, user_content: str) -> str:
    """Call traced_llm_call with text only."""
    return traced_llm_call([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ])


@observe(name="extract-entities")
def entities_node(state: AnalysisState) -> dict:
    content = _llm_node_with_image(
        ENTITIES_PROMPT,
        "Extract all named entities from this document image.",
        state["image_b64"],
    )
    langfuse.update_current_span(output=content)
    return {"entities": content}


@observe(name="extract-kvpairs")
def fields_node(state: AnalysisState) -> dict:
    content = _llm_node_with_image(
        KVPAIRS_PROMPT,
        "Extract all key-value pairs from this document image.",
        state["image_b64"],
    )
    langfuse.update_current_span(output=content)
    return {"fields": content}


@observe(name="detect-anomalies")
def anomalies_node(state: AnalysisState) -> dict:
    content = _llm_node_with_image(
        ANOMALIES_PROMPT,
        "Analyze this document image for anomalies.",
        state["image_b64"],
    )
    langfuse.update_current_span(output=content)
    return {"anomalies": content}


@observe(name="aggregate-results")
def aggregate_node(state: AnalysisState) -> dict:
    combined = (
        f"Entity Extraction:\n{state['entities']}\n\n"
        f"Key-Value Extraction:\n{state['fields']}\n\n"
        f"Anomaly Detection:\n{state['anomalies']}"
    )
    content = _llm_node_text(
        AGGREGATE_PROMPT,
        f"Analysis results:\n{combined}",
    )
    langfuse.update_current_span(output=content)
    return {"summary": content}


# Build graph: fan-out from START -> 3 parallel nodes -> fan-in to aggregate -> END
graph = StateGraph(AnalysisState)
graph.add_node("entities", entities_node)
graph.add_node("fields", fields_node)
graph.add_node("anomalies", anomalies_node)
graph.add_node("aggregate", aggregate_node)
# Fan-out from START
graph.add_edge(START, "entities")
graph.add_edge(START, "fields")
graph.add_edge(START, "anomalies")
# Fan-in to aggregate
graph.add_edge("entities", "aggregate")
graph.add_edge("fields", "aggregate")
graph.add_edge("anomalies", "aggregate")
graph.add_edge("aggregate", END)
analyzer = graph.compile()


@observe(name="parallel-analysis", as_type="chain")
def analyze_document(sample: dict) -> dict:
    image_name = sample["image"]
    img_path = get_synthetic_image_path(image_name)
    img_b64 = base64.b64encode(img_path.read_bytes()).decode("utf-8")

    langfuse.update_current_span(
        input={"image": image_name},
        metadata={
            "pattern": "parallelization",
            "framework": FRAMEWORK,
            "use_case": "ocr",
            "source_type": sample.get("source_type", "unknown"),
        },
    )
    with Timer("graph-execution") as t:
        result = analyzer.invoke({
            "image_b64": img_b64,
            "entities": "",
            "fields": "",
            "anomalies": "",
            "summary": "",
        })

    all_present = all([result["entities"], result["fields"], result["anomalies"]])
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses produced output" if all_present else "Some analyses empty",
    )
    langfuse.update_current_span(
        output=result["summary"],
        metadata={"total_time_s": round(t.elapsed, 2)},
    )
    return {k: result[k] for k in ("entities", "fields", "anomalies", "summary")}


if __name__ == "__main__":
    print_header(3, "Parallelization — OCR Multi-Analysis (Multimodal)", FRAMEWORK)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample.get('source_type', 'unknown')})")
        print(f"  Image: {sample['image']}")

        with propagate_attributes(
            tags=["lab-03", "parallelization", FRAMEWORK, "ocr"],
            metadata={"pattern": "parallelization", "use_case": "ocr"},
        ):
            result = analyze_document(sample)

        print_result("Entities", result["entities"])
        print_result("Fields", result["fields"])
        print_result("Anomalies", result["anomalies"])
        print_result("Summary", result["summary"])

    print_footer()
