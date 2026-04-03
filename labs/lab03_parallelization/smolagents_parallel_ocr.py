"""
Lab 03 - Parallelization — OCR Document Multi-Analysis (smolagents)

Three parallel analyses on OCR text + aggregation:
  1. Entity Extraction     (PERSON, ORG, DATE, MONEY, ID)
  2. Key-Value Extraction  (labelled fields as Key: Value pairs)
  3. Anomaly Detection     (math errors, missing fields, inconsistencies)
  4. Agent aggregates      (unified document profile)

smolagents does not natively support parallel tool execution, so the agent
orchestrates the 3 tool calls sequentially and then synthesises a summary.
Uses Langfuse tracing throughout.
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

OCR_DATA = load_user_inputs("lab03_ocr_parallel.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "smolagents"

model = get_smolagents_model()


@tool
def extract_entities(ocr_text: str) -> str:
    """Extract all named entities (PERSON, ORG, DATE, MONEY, ID) from OCR document text."""
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab03_ocr_extract_entities.txt")},
        {"role": "user", "content": ocr_text},
    ])


@tool
def extract_key_value_pairs(ocr_text: str) -> str:
    """Extract all key-value pairs (dates, amounts, names, IDs, labelled fields) from OCR document text."""
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab03_ocr_extract_kvpairs.txt")},
        {"role": "user", "content": ocr_text},
    ])


@tool
def detect_anomalies(ocr_text: str) -> str:
    """Analyze OCR document text for anomalies: math errors, missing fields, formatting issues, suspicious values."""
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab03_ocr_detect_anomalies.txt")},
        {"role": "user", "content": ocr_text},
    ])


agent = ToolCallingAgent(
    tools=[extract_entities, extract_key_value_pairs, detect_anomalies],
    model=model,
    max_steps=6,
)


@observe(name="parallel-analysis")
def analyze_document(sample: dict) -> str:
    ocr_text = sample["ocr_text"]
    langfuse.update_current_span(
        input=ocr_text,
        metadata={
            "pattern": "parallelization",
            "framework": FRAMEWORK,
            "use_case": "ocr",
            "source_type": sample.get("source_type", "unknown"),
        },
    )

    with Timer("agent-execution") as t:
        result = agent.run(
            f"Analyze this OCR document from three perspectives, then combine "
            f"the results into a unified document profile.\n"
            f"1. Call extract_entities with the OCR text\n"
            f"2. Call extract_key_value_pairs with the OCR text\n"
            f"3. Call detect_anomalies with the OCR text\n"
            f"After getting all three results, produce a final profile with sections: "
            f"## Entities, ## Extracted Fields, ## Anomalies, ## Summary.\n\n"
            f"OCR text: {ocr_text}"
        )

    result_str = str(result)

    # Score: analysis-completeness
    result_lower = result_str.lower()
    has_entities = any(w in result_lower for w in ["person", "org", "date", "money", "id:"])
    has_fields = "key" in result_lower or "value" in result_lower or ":" in result_str
    has_anomalies = "anomal" in result_lower or "error" in result_lower or "no anomalies" in result_lower or "clean" in result_lower
    all_present = has_entities and has_fields and has_anomalies
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses reflected in output" if all_present else "Some analyses missing",
    )

    langfuse.update_current_span(
        output=result_str,
        metadata={"total_time_s": round(t.elapsed, 2)},
    )
    return result_str


if __name__ == "__main__":
    print_header(3, "Parallelization — OCR Multi-Analysis", FRAMEWORK)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample.get('source_type', 'unknown')})")
        print(f"  OCR text: {sample['ocr_text'][:80]}...")

        with propagate_attributes(
            tags=["lab-03", "parallelization", FRAMEWORK, "ocr"],
            metadata={"pattern": "parallelization", "use_case": "ocr"},
        ):
            result = analyze_document(sample)

        print_result("Result", result)

    print_footer()
