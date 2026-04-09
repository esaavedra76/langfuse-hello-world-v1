"""
Lab 01 - Pipeline / Prompt Chain — OCR Document Processing (smolagents) [BAREBONE]

Three-stage multimodal OCR pipeline — sends actual document IMAGES to the LLM:
  1. Extract key fields (dates, names, amounts, IDs) from document image
  2. Classify document type (invoice/receipt/letter/form/report) from image
  3. Generate a structured data record from extracted text

Self-contained script — no imports from shared project modules.
Uses smolagents ToolCallingAgent with Langfuse tracing.
Pipeline stages are implemented as tools; image processing uses raw Ollama HTTP
calls with base64-encoded images.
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

import requests
from smolagents import ToolCallingAgent, OpenAIServerModel, tool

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

FRAMEWORK = "smolagents"

sm_model = OpenAIServerModel(model_id=MODEL, api_base=f"{OLLAMA_BASE}/v1", api_key="ollama")


def call_llm(messages, max_tokens=2048, temperature=0.7):
    """Call the LLM — auto-detects provider from LLM_PROVIDER."""
    if _PROVIDER == "gcp":
        api_key = os.environ["GEMINI_API_KEY"]
        contents, sys_parts = [], []
        for msg in messages:
            if msg["role"] == "system":
                sys_parts.append({"text": msg["content"] if isinstance(msg["content"], str) else str(msg["content"])})
                continue
            parts = []
            c = msg.get("content", "")
            if isinstance(c, str):
                parts.append({"text": c})
            for img in msg.get("images", []):
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": img}})
            if parts:
                contents.append({"role": "model" if msg["role"] == "assistant" else "user", "parts": parts})
        body = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}}
        if sys_parts:
            body["systemInstruction"] = {"parts": sys_parts}
        resp = requests.post(
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/{MODEL}:generateContent?key={api_key}",
            json=body, headers={"Content-Type": "application/json"}, timeout=300,
        )
        resp.raise_for_status()
        return "".join(p.get("text", "") for p in resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", []))
    # Default: Ollama native API
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": messages, "think": False, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }, timeout=300)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    """Langfuse-traced LLM call — logs input, output, model, and token usage."""
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
        metadata={"provider": "ollama"},
    )
    content = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content)
    return content


# ── Scoring ────────────────────────────────────────────────────────────────

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# ── Tools ──────────────────────────────────────────────────────────────────

@tool
def extract_fields(image_name: str) -> str:
    """Extract key fields from a document image. Pass the image filename.

    Args:
        image_name: The filename of the document image.
    """
    img_b64 = load_image_b64(image_name)
    return traced_llm_call([
        {"role": "system", "content": EXTRACT_PROMPT},
        {"role": "user", "content": "Extract key fields from this document.", "images": [img_b64]},
    ])


@tool
def classify_doctype(image_name: str) -> str:
    """Classify a document image into one type: invoice, receipt, letter, form, or report. Pass the image filename.

    Args:
        image_name: The filename of the document image.
    """
    img_b64 = load_image_b64(image_name)
    return traced_llm_call([
        {"role": "system", "content": CLASSIFY_PROMPT},
        {"role": "user", "content": "Classify this document image.", "images": [img_b64]},
    ])


@tool
def generate_record(fields: str, doc_type: str) -> str:
    """Generate a structured data record. Call this last after extract_fields and classify_doctype with their outputs.

    Args:
        fields: The extracted fields text from extract_fields.
        doc_type: The document type from classify_doctype.
    """
    return traced_llm_call([
        {"role": "system", "content": GENERATE_PROMPT},
        {"role": "user", "content": f"Document type: {doc_type}\nExtracted fields:\n{fields}"},
    ])


agent = ToolCallingAgent(
    tools=[extract_fields, classify_doctype, generate_record],
    model=sm_model,
    max_steps=6,
)


# ── Pipeline ───────────────────────────────────────────────────────────────

@observe(name="pipeline-chain", as_type="chain")
def run_pipeline(sample: dict) -> str:
    image_name = sample["image"]
    langfuse.update_current_span(
        input={"image": image_name},
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK, "use_case": "ocr"},
    )

    result = agent.run(
        f"Process this document image through the pipeline: "
        f"first call extract_fields with image_name='{image_name}', "
        f"then classify_doctype with image_name='{image_name}', "
        f"then generate_record with the extracted fields and classification. "
        f"Return the final structured record."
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

        # smolagents returns a single string result from the agent
        display = result[:300] + ("..." if len(result) > 300 else "")
        print(f"  [result] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
