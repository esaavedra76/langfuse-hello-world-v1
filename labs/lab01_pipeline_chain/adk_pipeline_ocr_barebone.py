"""
Lab 01 - Pipeline / Prompt Chain — OCR (Google ADK) [BAREBONE]

Three-stage multimodal OCR pipeline (self-contained).
Uses Google ADK LlmAgent with inline image parts and Langfuse tracing.
"""

import asyncio
import base64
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
DATA_FILE = PROJECT_ROOT / "synthetic_data" / "user_inputs" / "lab01_ocr_pipeline.json"
OCR_SAMPLES = json.loads(DATA_FILE.read_text(encoding="utf-8"))["samples"]

FRAMEWORK = "google-adk"

model = LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA_BASE)

EXTRACT_PROMPT = _load_prompt("lab01_ocr_extract_fields", "Extract key fields (dates, names, amounts, IDs) from the document image. Use key: value lines.")
CLASSIFY_PROMPT = _load_prompt("lab01_ocr_classify_doctype", "Classify the document. Respond with exactly one word: invoice, receipt, letter, form, or report.")
GENERATE_PROMPT = _load_prompt("lab01_ocr_generate_record", "Generate a concise structured data record (JSON-like) from the provided doc_type and extracted fields.")

extract_agent = LlmAgent(name="extract_fields", model=model, instruction=EXTRACT_PROMPT)
classify_agent = LlmAgent(name="classify_doctype", model=model, instruction=CLASSIFY_PROMPT)
generate_agent = LlmAgent(name="generate_record", model=model, instruction=GENERATE_PROMPT)


def _image_content(prompt: str, img_bytes: bytes):
    return types.Content(
        role="user",
        parts=[
            types.Part(text=prompt),
            types.Part(inline_data=types.Blob(data=img_bytes, mime_type="image/jpeg")),
        ],
    )


def run_agent(agent, content, *, app: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name=app)
    if isinstance(content, str):
        content = types.Content(role="user", parts=[types.Part(text=content)])

    async def _run():
        session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
        out = ""
        async for event in runner.run_async(
            user_id="lab-user", session_id=session.id, new_message=content,
        ):
            if event.is_final_response() and event.content and event.content.parts:
                out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


@observe(name="pipeline-chain", as_type="chain")
def run_pipeline(sample: dict) -> dict:
    image_name = sample["image"]
    img_path = SYNTHETIC_DIR / image_name
    img_bytes = img_path.read_bytes()

    langfuse.update_current_span(
        input={"image": image_name},
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK, "use_case": "ocr"},
    )

    fields = run_agent(extract_agent, _image_content("Extract key fields from this document image.", img_bytes), app="lab01-ocr-extract")
    classification = run_agent(classify_agent, _image_content("Classify this document image.", img_bytes), app="lab01-ocr-classify")
    doc_type = classification.strip().lower()
    record = run_agent(generate_agent, f"Document type: {doc_type}\nExtracted fields:\n{fields}", app="lab01-ocr-generate")

    expected = sample["expected_fields"]
    output_lower = record.lower()
    found = sum(1 for v in expected.values() if v.lower() in output_lower)
    accuracy = found / len(expected)
    score_trace("field-extraction-accuracy", accuracy, comment=f"{found}/{len(expected)} fields found")
    score_trace(
        "doc-type-correct",
        doc_type == sample["source_type"],
        data_type="BOOLEAN",
        comment=f"Classified as '{doc_type}', expected '{sample['source_type']}'",
    )

    langfuse.update_current_span(output=record)
    return {"fields": fields, "doc_type": doc_type, "record": record}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 01: Pipeline / Prompt Chain — OCR (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample['source_type']})")
        with propagate_attributes(tags=["lab-01", "pipeline", FRAMEWORK, "ocr", "barebone"]):
            result = run_pipeline(sample)
        for key, val in result.items():
            display = val[:300] + ("..." if len(val) > 300 else "")
            print(f"  [{key}] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
