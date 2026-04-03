"""
Lab 03 - Parallelization — OCR Document Multi-Analysis (Pydantic AI)

Three parallel analyses on OCR text + aggregation:
  1. Entity Extraction     (PERSON, ORG, DATE, MONEY, ID)
  2. Key-Value Extraction  (labelled fields as Key: Value pairs)
  3. Anomaly Detection     (math errors, missing fields, inconsistencies)
  4. Aggregator            (unified document profile)

Uses Pydantic AI async agents with asyncio.gather for true parallelism
and Langfuse tracing.
"""

import sys
import os
import asyncio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_pydantic_model, pydantic_model_settings,
    score_trace, print_header, print_result, print_footer, Timer,
)
from pydantic_ai import Agent
from prompt_loader import load_prompt, load_user_inputs

OCR_DATA = load_user_inputs("lab03_ocr_parallel.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "pydantic-ai"

model = get_pydantic_model()
settings = pydantic_model_settings()

entities_agent = Agent(
    model,
    system_prompt=load_prompt("lab03_ocr_extract_entities.txt"),
)

fields_agent = Agent(
    model,
    system_prompt=load_prompt("lab03_ocr_extract_kvpairs.txt"),
)

anomalies_agent = Agent(
    model,
    system_prompt=load_prompt("lab03_ocr_detect_anomalies.txt"),
)

aggregator_agent = Agent(
    model,
    system_prompt=load_prompt("lab03_ocr_aggregate.txt"),
)


@observe(name="parallel-analysis")
async def analyze_document(sample: dict) -> dict:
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

    # Run 3 analyses in parallel
    with Timer("parallel-phase") as t_parallel:
        entities_task = entities_agent.run(ocr_text, model_settings=settings)
        fields_task = fields_agent.run(ocr_text, model_settings=settings)
        anomalies_task = anomalies_agent.run(ocr_text, model_settings=settings)
        entities_r, fields_r, anomalies_r = await asyncio.gather(
            entities_task, fields_task, anomalies_task,
        )

    entities_output = entities_r.output
    fields_output = fields_r.output
    anomalies_output = anomalies_r.output

    # Sequential aggregation
    combined_input = (
        f"Entity Extraction:\n{entities_output}\n\n"
        f"Key-Value Extraction:\n{fields_output}\n\n"
        f"Anomaly Detection:\n{anomalies_output}"
    )
    with Timer("aggregate") as t_agg:
        summary = await aggregator_agent.run(
            f"OCR Text:\n{ocr_text}\n\nAnalysis results:\n{combined_input}",
            model_settings=settings,
        )

    # Score: analysis-completeness
    all_present = all([entities_output, fields_output, anomalies_output])
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses produced output" if all_present else "Some analyses empty",
    )

    langfuse.update_current_span(
        output=summary.output,
        metadata={
            "parallel_time_s": round(t_parallel.elapsed, 2),
            "aggregate_time_s": round(t_agg.elapsed, 2),
        },
    )
    return {
        "entities": entities_output,
        "fields": fields_output,
        "anomalies": anomalies_output,
        "summary": summary.output,
    }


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
            result = asyncio.run(analyze_document(sample))

        print_result("Entities", result["entities"])
        print_result("Fields", result["fields"])
        print_result("Anomalies", result["anomalies"])
        print_result("Summary", result["summary"])

    print_footer()
