"""
Lab 03 - Parallelization — OCR Document Multi-Analysis (Google ADK)

Three parallel multimodal analyses on document IMAGES + aggregation,
using ``asyncio.gather`` over Google ADK ``runner.run_async`` calls.
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_adk_model,
    score_trace, print_header, print_result, print_footer, Timer,
)
from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.genai import types
from prompt_loader import load_prompt, load_user_inputs, get_synthetic_image_path

OCR_DATA = load_user_inputs("lab03_ocr_parallel.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "google-adk"

model = get_adk_model()

entities_agent = LlmAgent(name="extract_entities", model=model, instruction=load_prompt("lab03_ocr_extract_entities.txt"))
fields_agent = LlmAgent(name="extract_kvpairs", model=model, instruction=load_prompt("lab03_ocr_extract_kvpairs.txt"))
anomalies_agent = LlmAgent(name="detect_anomalies", model=model, instruction=load_prompt("lab03_ocr_detect_anomalies.txt"))
aggregator_agent = LlmAgent(name="aggregate", model=model, instruction=load_prompt("lab03_ocr_aggregate.txt"))


def _image_content(text: str, img_bytes: bytes):
    return types.Content(
        role="user",
        parts=[
            types.Part(text=text),
            types.Part(inline_data=types.Blob(data=img_bytes, mime_type="image/jpeg")),
        ],
    )


async def _run_agent(agent, content, *, app: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name=app)
    session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
    if isinstance(content, str):
        content = types.Content(role="user", parts=[types.Part(text=content)])
    out = ""
    async for event in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
        if event.is_final_response() and event.content and event.content.parts:
            out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
    return out


@observe(name="parallel-analysis", as_type="chain")
async def analyze_document(sample: dict) -> dict:
    image_name = sample["image"]
    img_bytes = get_synthetic_image_path(image_name).read_bytes()

    langfuse.update_current_span(
        input={"image": image_name},
        metadata={
            "pattern": "parallelization", "framework": FRAMEWORK,
            "use_case": "ocr", "source_type": sample.get("source_type", "unknown"),
        },
    )

    with Timer("parallel-phase") as t_parallel:
        entities_r, fields_r, anomalies_r = await asyncio.gather(
            _run_agent(entities_agent, _image_content("Extract all named entities from this document image.", img_bytes), app="lab03-ocr-entities"),
            _run_agent(fields_agent, _image_content("Extract all key-value pairs from this document image.", img_bytes), app="lab03-ocr-fields"),
            _run_agent(anomalies_agent, _image_content("Analyze this document image for anomalies.", img_bytes), app="lab03-ocr-anomalies"),
        )

    combined = (
        f"Entity Extraction:\n{entities_r}\n\n"
        f"Key-Value Extraction:\n{fields_r}\n\n"
        f"Anomaly Detection:\n{anomalies_r}"
    )
    with Timer("aggregate") as t_agg:
        summary = await _run_agent(aggregator_agent, f"Analysis results:\n{combined}", app="lab03-ocr-aggregate")

    all_present = all([entities_r, fields_r, anomalies_r])
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses produced output" if all_present else "Some analyses empty",
    )

    langfuse.update_current_span(
        output=summary,
        metadata={
            "parallel_time_s": round(t_parallel.elapsed, 2),
            "aggregate_time_s": round(t_agg.elapsed, 2),
        },
    )
    return {"entities": entities_r, "fields": fields_r, "anomalies": anomalies_r, "summary": summary}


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
