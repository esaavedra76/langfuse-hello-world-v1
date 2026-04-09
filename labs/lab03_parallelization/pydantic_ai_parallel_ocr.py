"""
Lab 03 - Parallelization — OCR Document Multi-Analysis (Pydantic AI)

Three parallel multimodal analyses on document IMAGES + aggregation:
  1. Entity Extraction     (PERSON, ORG, DATE, MONEY, ID)
  2. Key-Value Extraction  (labelled fields as Key: Value pairs)
  3. Anomaly Detection     (math errors, missing fields, inconsistencies)
  4. Aggregator            (unified document profile from text results)

Uses Pydantic AI async agents with BinaryContent for multimodal image input,
asyncio.gather for true parallelism, and Langfuse tracing.
"""

import sys
import os
import asyncio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_pydantic_model_multimodal, pydantic_model_settings,
    score_trace, print_header, print_result, print_footer, Timer,
)
from pydantic_ai import Agent, BinaryContent
from prompt_loader import load_prompt, load_user_inputs, get_synthetic_image_path

OCR_DATA = load_user_inputs("lab03_ocr_parallel.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "pydantic-ai"

model = get_pydantic_model_multimodal()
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


@observe(name="parallel-analysis", as_type="chain")
async def analyze_document(sample: dict) -> dict:
    image_name = sample["image"]
    img_path = get_synthetic_image_path(image_name)
    img_bytes = img_path.read_bytes()

    langfuse.update_current_span(
        input={"image": image_name},
        metadata={
            "pattern": "parallelization",
            "framework": FRAMEWORK,
            "use_case": "ocr",
            "source_type": sample.get("source_type", "unknown"),
        },
    )

    # Build multimodal user message: text prompt + image
    img_content = BinaryContent(data=img_bytes, media_type="image/jpeg")

    # Run 3 analyses in parallel — each receives the document image
    with Timer("parallel-phase") as t_parallel:
        entities_task = entities_agent.run(
            ["Extract all named entities from this document image.", img_content],
            model_settings=settings,
        )
        fields_task = fields_agent.run(
            ["Extract all key-value pairs from this document image.", img_content],
            model_settings=settings,
        )
        anomalies_task = anomalies_agent.run(
            ["Analyze this document image for anomalies.", img_content],
            model_settings=settings,
        )
        entities_r, fields_r, anomalies_r = await asyncio.gather(
            entities_task, fields_task, anomalies_task,
        )

    entities_output = entities_r.output
    fields_output = fields_r.output
    anomalies_output = anomalies_r.output

    # Sequential aggregation — text only (no image needed)
    combined_input = (
        f"Entity Extraction:\n{entities_output}\n\n"
        f"Key-Value Extraction:\n{fields_output}\n\n"
        f"Anomaly Detection:\n{anomalies_output}"
    )
    with Timer("aggregate") as t_agg:
        summary = await aggregator_agent.run(
            f"Analysis results:\n{combined_input}",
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
    print_header(3, "Parallelization — OCR Multi-Analysis (Multimodal)", FRAMEWORK)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample.get('source_type', 'unknown')})")
        print(f"  Image: {sample['image']}")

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
