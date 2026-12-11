"""
Lab 03 - Parallelization — OCR (Google ADK) [BAREBONE]

Self-contained parallel multimodal analysis using Google ADK + asyncio.gather.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()


def _load_prompt(name: str, default: str) -> str:
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            return langfuse.get_prompt(name).prompt
        except Exception:
            pass
    return default


_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC_DIR = PROJECT_ROOT / "synthetic_data" / "ocr_documents"
OCR_SAMPLES = json.loads((PROJECT_ROOT / "synthetic_data" / "user_inputs" / "lab03_ocr_parallel.json").read_text(encoding="utf-8"))["samples"]

FRAMEWORK = "google-adk"
model = LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA_BASE)

ENT_PROMPT = _load_prompt("lab03_ocr_extract_entities", "List named entities (PERSON, ORG, DATE, MONEY, ID) from the document image.")
KV_PROMPT = _load_prompt("lab03_ocr_extract_kvpairs", "Extract all key-value pairs from the document as Key: Value lines.")
ANOM_PROMPT = _load_prompt("lab03_ocr_detect_anomalies", "Inspect the document for anomalies (math errors, missing fields, inconsistencies).")
AGG_PROMPT = _load_prompt("lab03_ocr_aggregate", "Combine analyses into a 3-sentence unified document profile.")

entities_agent = LlmAgent(name="extract_entities", model=model, instruction=ENT_PROMPT)
fields_agent = LlmAgent(name="extract_kvpairs", model=model, instruction=KV_PROMPT)
anomalies_agent = LlmAgent(name="detect_anomalies", model=model, instruction=ANOM_PROMPT)
aggregator_agent = LlmAgent(name="aggregate", model=model, instruction=AGG_PROMPT)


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


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


@observe(name="parallel-analysis", as_type="chain")
async def analyze_document(sample: dict) -> dict:
    img_bytes = (SYNTHETIC_DIR / sample["image"]).read_bytes()
    langfuse.update_current_span(
        input={"image": sample["image"]},
        metadata={"pattern": "parallelization", "framework": FRAMEWORK, "use_case": "ocr"},
    )

    entities_r, fields_r, anomalies_r = await asyncio.gather(
        _run_agent(entities_agent, _image_content("Extract all named entities.", img_bytes), app="lab03-ocr-entities"),
        _run_agent(fields_agent, _image_content("Extract all key-value pairs.", img_bytes), app="lab03-ocr-fields"),
        _run_agent(anomalies_agent, _image_content("Detect anomalies.", img_bytes), app="lab03-ocr-anomalies"),
    )
    combined = f"Entities:\n{entities_r}\n\nFields:\n{fields_r}\n\nAnomalies:\n{anomalies_r}"
    summary = await _run_agent(aggregator_agent, f"Analysis results:\n{combined}", app="lab03-ocr-aggregate")

    all_present = all([entities_r, fields_r, anomalies_r])
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses produced output" if all_present else "Some analyses empty",
    )
    langfuse.update_current_span(output=summary)
    return {"entities": entities_r, "fields": fields_r, "anomalies": anomalies_r, "summary": summary}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 03: Parallelization — OCR (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}  Sample {i}/{len(OCR_SAMPLES)}")
        with propagate_attributes(tags=["lab-03", "parallelization", FRAMEWORK, "ocr", "barebone"]):
            result = asyncio.run(analyze_document(sample))
        for k, v in result.items():
            print(f"  [{k}] {v[:250]}")

    langfuse.flush()
    print("=" * 70)
