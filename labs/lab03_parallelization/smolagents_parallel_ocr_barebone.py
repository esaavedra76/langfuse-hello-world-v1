"""
Lab 03 - Parallelization — OCR Document Multi-Analysis - Barebone (smolagents)

SELF-CONTAINED script -- no shared-module imports.
3 @tool functions each load the document IMAGE and send it to the LLM via the
Ollama native /api/chat endpoint with base64 images. A ToolCallingAgent calls
them sequentially and then aggregates. smolagents does not natively support
parallel tool execution.

Uses raw HTTP requests to Ollama inside each tool.
"""

import os, sys, time, base64, requests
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

FRAMEWORK = "smolagents"

# ---------------------------------------------------------------------------
# Image path helper
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
IMAGES_DIR = _PROJECT_ROOT / "synthetic_data" / "images"

# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------
OCR_SAMPLES = [
    {"image": "invoice_00_clean.jpg", "source_type": "invoice"},
    {"image": "report_00_scanned.jpg", "source_type": "report"},
]

# ---------------------------------------------------------------------------
# Inline prompts
# ---------------------------------------------------------------------------
ENTITIES_PROMPT = _load_prompt("lab03_ocr_extract_entities", (
    "Extract all named entities from this document image. List each as:\n"
    "- PERSON: name\n"
    "- ORG: organization\n"
    "- DATE: date\n"
    "- MONEY: amount\n"
    "- ID: identifier"
))

KVPAIRS_PROMPT = _load_prompt("lab03_ocr_extract_kvpairs", (
    "Extract all key-value pairs from this document image. Output each as:\n"
    "Key: Value\n"
    "Include dates, amounts, names, IDs, and any labeled fields."
))

ANOMALIES_PROMPT = _load_prompt("lab03_ocr_detect_anomalies", (
    "Analyze this document image for anomalies, errors, or missing information. Check for:\n"
    "- Math errors (do line items add up to the total?)\n"
    "- Missing required fields\n"
    "- Formatting inconsistencies\n"
    "- Suspicious or unusual values\n"
    'Output: list of findings, or "No anomalies detected" if clean.'
))

# ---------------------------------------------------------------------------
# Inline helpers
# ---------------------------------------------------------------------------

def call_llm(messages: list[dict], *, images: list[str] | None = None,
             model: str = MODEL) -> str:
    """Raw Ollama /api/chat call with optional base64 images."""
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
            elif isinstance(c, list):
                for part in c:
                    if part.get("type") == "text":
                        parts.append({"text": part["text"]})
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
    payload = {
        "model": model,
        "messages": messages,
        "think": False,
        "stream": False,
        "options": {"num_predict": 2048, "temperature": 0.7},
    }
    if images:
        for msg in payload["messages"]:
            if msg["role"] == "user":
                msg["images"] = images
    resp = requests.post(
        f"{OLLAMA_BASE}/api/chat",
        json=payload,
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, images=None, max_tokens=2048, temperature=0.7):
    """Langfuse-traced LLM call -- logs input, output, model, and token usage."""
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
        metadata={"provider": _PROVIDER},
    )
    content = call_llm(messages, images=images)
    langfuse.update_current_generation(output=content)
    return content


def score_trace(name: str, value: float, comment: str = "") -> None:
    """Score the current trace."""
    trace_id = langfuse.get_current_trace_id()
    if trace_id:
        langfuse.create_score(trace_id=trace_id, name=name, value=value, comment=comment)


def _load_image_b64(image_name: str) -> str:
    """Load an image from synthetic_data/images and return base64 string."""
    img_path = IMAGES_DIR / image_name
    return base64.b64encode(img_path.read_bytes()).decode("utf-8")


# ---------------------------------------------------------------------------
# smolagents setup
# ---------------------------------------------------------------------------
from smolagents import ToolCallingAgent, OpenAIServerModel, tool


@tool
def extract_entities(image_name: str) -> str:
    """Extract all named entities (PERSON, ORG, DATE, MONEY, ID) from a document image. Pass the image filename.

    Args:
        image_name: The filename of the document image.
    """
    image_b64 = _load_image_b64(image_name)
    return traced_llm_call(
        [
            {"role": "system", "content": ENTITIES_PROMPT},
            {"role": "user", "content": "Extract all named entities from this document image."},
        ],
        images=[image_b64],
    )


@tool
def extract_key_value_pairs(image_name: str) -> str:
    """Extract all key-value pairs (dates, amounts, names, IDs, labelled fields) from a document image. Pass the image filename.

    Args:
        image_name: The filename of the document image.
    """
    image_b64 = _load_image_b64(image_name)
    return traced_llm_call(
        [
            {"role": "system", "content": KVPAIRS_PROMPT},
            {"role": "user", "content": "Extract all key-value pairs from this document image."},
        ],
        images=[image_b64],
    )


@tool
def detect_anomalies(image_name: str) -> str:
    """Analyze a document image for anomalies: math errors, missing fields, formatting issues, suspicious values. Pass the image filename.

    Args:
        image_name: The filename of the document image.
    """
    image_b64 = _load_image_b64(image_name)
    return traced_llm_call(
        [
            {"role": "system", "content": ANOMALIES_PROMPT},
            {"role": "user", "content": "Analyze this document image for anomalies."},
        ],
        images=[image_b64],
    )


smol_model = OpenAIServerModel(
    model_id=MODEL,
    api_base=f"{OLLAMA_BASE}/v1",
    api_key="ollama",
)

agent = ToolCallingAgent(
    tools=[extract_entities, extract_key_value_pairs, detect_anomalies],
    model=smol_model,
    max_steps=6,
)

# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

@observe(name="parallel-analysis", as_type="chain")
def analyze_document(sample: dict) -> str:
    image_name = sample["image"]
    langfuse.update_current_span(
        input={"image": image_name},
        metadata={
            "pattern": "parallelization",
            "framework": FRAMEWORK,
            "use_case": "ocr",
            "source_type": sample.get("source_type", "unknown"),
        },
    )

    t0 = time.perf_counter()
    result = agent.run(
        f"Analyze this document image from three perspectives, then combine "
        f"the results into a unified document profile.\n"
        f"1. Call extract_entities with the image filename\n"
        f"2. Call extract_key_value_pairs with the image filename\n"
        f"3. Call detect_anomalies with the image filename\n"
        f"After getting all three results, produce a final profile with sections: "
        f"## Entities, ## Extracted Fields, ## Anomalies, ## Summary.\n\n"
        f"Image filename: {image_name}"
    )
    elapsed = time.perf_counter() - t0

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
        metadata={"total_time_s": round(elapsed, 2)},
    )
    return result_str


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"\n{'=' * 60}")
    print(f"  Lab 03 - Parallelization — OCR Multimodal (barebone) [{FRAMEWORK}]")
    print(f"{'=' * 60}")

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample['source_type']})")
        print(f"  Image: {sample['image']}")

        with propagate_attributes(
            tags=["lab-03", "parallelization", FRAMEWORK, "ocr", "barebone"],
            metadata={"pattern": "parallelization", "use_case": "ocr"},
        ):
            result = analyze_document(sample)

        print(f"\n  [RESULT]\n  {result}")

    langfuse.flush()
    print(f"\n{'=' * 60}")
    print("  Done.")
    print(f"{'=' * 60}\n")
