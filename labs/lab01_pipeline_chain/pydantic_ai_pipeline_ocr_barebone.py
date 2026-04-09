"""
Lab 01 - Pipeline / Prompt Chain — OCR Document Processing (Pydantic AI) [BAREBONE]

Three-stage multimodal OCR pipeline — sends actual document IMAGES to the LLM:
  1. Extract key fields (dates, names, amounts, IDs) from document image
  2. Classify document type (invoice/receipt/letter/form/report) from image
  3. Generate a structured data record from extracted text

Self-contained script — no imports from shared project modules.
Uses Pydantic AI Agents with BinaryContent for multimodal image input
and Langfuse tracing.
"""

import os, sys, time, base64
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()
# ── Prompt loading (supports PROMPT_SOURCE=langfuse) ─────────────────────

def _load_prompt(name: str, default: str) -> str:
    """Load prompt from Langfuse if PROMPT_SOURCE=langfuse, else use default."""
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            prompt = langfuse.get_prompt(name)
            return prompt.prompt
        except Exception:
            pass
    return default


_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

from pydantic_ai import Agent, ModelSettings, BinaryContent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

# ── Image data ────────────────────────────────────────────────────────────

IMAGES_DIR = Path(__file__).resolve().parent.parent.parent / "synthetic_data" / "images"

OCR_SAMPLES = [
    {"image": "invoice_00_clean.jpg", "source_type": "invoice",
     "expected_fields": {"document_number": "INV-2026-0042", "date": "April 1, 2026", "customer": "Acme Corp.", "total": "$104.72"}},
    {"image": "receipt_00_scanned.jpg", "source_type": "receipt",
     "expected_fields": {"store": "CORNER MARKET", "date": "04/01/2026", "total": "$23.25", "payment": "VISA **** 4821"}},
    {"image": "form_00_clean.jpg", "source_type": "form",
     "expected_fields": {"name": "Alexandra M. Rivera", "employee_id": "EMP-2026-0384", "department": "Engineering - Backend Team", "start_date": "April 15, 2026"}},
]


def load_image_b64(filename):
    return base64.b64encode((IMAGES_DIR / filename).read_bytes()).decode()


# ── Inline prompts ─────────────────────────────────────────────────────────

EXTRACT_PROMPT = _load_prompt("lab01_ocr_extract_fields", "You extract structured fields from document images. Output each field as:\nField: value\nBe precise — extract exactly what appears in the document. Include: dates, names, IDs, amounts, totals.")
CLASSIFY_PROMPT = _load_prompt("lab01_ocr_classify_doctype", "You classify document images into exactly one type: invoice, receipt, letter, form, or report. Reply with ONLY the document type, nothing else.")
GENERATE_PROMPT = _load_prompt("lab01_ocr_generate_record", "You generate a structured data record from document information. Given the extracted fields and document type, output a clean JSON-like record with labeled fields. Be concise.")

# ── Framework setup ────────────────────────────────────────────────────────

FRAMEWORK = "pydantic-ai"

model = OpenAIChatModel(MODEL, provider=OpenAIProvider(base_url=f"{OLLAMA_BASE}/v1", api_key="ollama"))
settings = ModelSettings(max_tokens=2048, temperature=0.7)

extract_agent = Agent(model, system_prompt=EXTRACT_PROMPT)
classify_agent = Agent(model, system_prompt=CLASSIFY_PROMPT)
generate_agent = Agent(model, system_prompt=GENERATE_PROMPT)


# ── Scoring ────────────────────────────────────────────────────────────────

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# ── Pipeline ───────────────────────────────────────────────────────────────

@observe(name="pipeline-chain", as_type="chain")
def run_pipeline(sample: dict) -> dict:
    image_name = sample["image"]
    img_bytes = (IMAGES_DIR / image_name).read_bytes()

    langfuse.update_current_span(
        input={"image": image_name},
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK, "use_case": "ocr"},
    )

    # Stage 1 - Extract key fields from document image
    fields = extract_agent.run_sync(
        [
            "Extract key fields from this document image.",
            BinaryContent(data=img_bytes, media_type="image/jpeg"),
        ],
        model_settings=settings,
    )

    # Stage 2 - Classify document type from image
    classification = classify_agent.run_sync(
        [
            "Classify this document image.",
            BinaryContent(data=img_bytes, media_type="image/jpeg"),
        ],
        model_settings=settings,
    )
    doc_type = classification.output.strip().lower()

    # Stage 3 - Generate structured record (text-only, uses previous outputs)
    record = generate_agent.run_sync(
        f"Document type: {doc_type}\nExtracted fields:\n{fields.output}",
        model_settings=settings,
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


# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print(f"  Lab 01: Pipeline / Prompt Chain — OCR Multimodal (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample['source_type']})")
        print(f"  Image: {sample['image']}")

        with propagate_attributes(tags=["lab-01", "pipeline", FRAMEWORK, "ocr", "barebone"]):
            result = run_pipeline(sample)

        for key, val in result.items():
            display = val[:300] + ("..." if len(val) > 300 else "")
            print(f"  [{key}] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
