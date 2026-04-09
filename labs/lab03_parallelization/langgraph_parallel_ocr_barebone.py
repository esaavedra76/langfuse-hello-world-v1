"""
Lab 03 - Parallelization — OCR Document Multi-Analysis - Barebone (LangGraph)

SELF-CONTAINED script -- no shared-module imports.
Fan-out from START to 3 parallel analysis nodes that each send the document
IMAGE to the LLM via the Ollama native /api/chat endpoint with base64 images.
Fan-in to an aggregator node (text only), then END.

Uses raw HTTP requests to Ollama for LLM calls.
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

FRAMEWORK = "langgraph"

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

AGGREGATE_PROMPT = _load_prompt("lab03_ocr_aggregate", (
    "Combine these analysis results into a unified document profile. Format:\n"
    "## Entities\n...\n## Extracted Fields\n...\n## Anomalies\n...\n"
    "## Summary\nOne-paragraph document summary."
))

# ---------------------------------------------------------------------------
# Inline helpers
# ---------------------------------------------------------------------------

def call_llm_with_image(messages: list[dict], *, images: list[str] | None = None,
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
    # Ollama native API accepts images on each message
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
def traced_llm_call_with_image(messages, *, images=None, max_tokens=2048, temperature=0.7):
    """Langfuse-traced LLM call (with image) -- logs input, output, model."""
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
        metadata={"provider": _PROVIDER},
    )
    content = call_llm_with_image(messages, images=images)
    langfuse.update_current_generation(output=content)
    return content


def call_llm_text(messages: list[dict], *, model: str = MODEL) -> str:
    """Raw Ollama /api/chat call — text only."""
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
    resp = requests.post(
        f"{OLLAMA_BASE}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "think": False,
            "stream": False,
            "options": {"num_predict": 2048, "temperature": 0.7},
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call_text(messages, *, max_tokens=2048, temperature=0.7):
    """Langfuse-traced LLM call (text only) -- logs input, output, model."""
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
        metadata={"provider": _PROVIDER},
    )
    content = call_llm_text(messages)
    langfuse.update_current_generation(output=content)
    return content


def score_trace(name: str, value: float, comment: str = "") -> None:
    """Score the current trace."""
    trace_id = langfuse.get_current_trace_id()
    if trace_id:
        langfuse.create_score(trace_id=trace_id, name=name, value=value, comment=comment)


# ---------------------------------------------------------------------------
# LangGraph setup
# ---------------------------------------------------------------------------
from langgraph.graph import StateGraph, START, END
from typing import TypedDict


class AnalysisState(TypedDict):
    image_b64: str
    entities: str
    fields: str
    anomalies: str
    summary: str


@observe(name="extract-entities")
def entities_node(state: AnalysisState) -> dict:
    content = traced_llm_call_with_image(
        [
            {"role": "system", "content": ENTITIES_PROMPT},
            {"role": "user", "content": "Extract all named entities from this document image."},
        ],
        images=[state["image_b64"]],
    )
    langfuse.update_current_span(output=content)
    return {"entities": content}


@observe(name="extract-kvpairs")
def fields_node(state: AnalysisState) -> dict:
    content = traced_llm_call_with_image(
        [
            {"role": "system", "content": KVPAIRS_PROMPT},
            {"role": "user", "content": "Extract all key-value pairs from this document image."},
        ],
        images=[state["image_b64"]],
    )
    langfuse.update_current_span(output=content)
    return {"fields": content}


@observe(name="detect-anomalies")
def anomalies_node(state: AnalysisState) -> dict:
    content = traced_llm_call_with_image(
        [
            {"role": "system", "content": ANOMALIES_PROMPT},
            {"role": "user", "content": "Analyze this document image for anomalies."},
        ],
        images=[state["image_b64"]],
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
    content = traced_llm_call_text([
        {"role": "system", "content": AGGREGATE_PROMPT},
        {"role": "user", "content": f"Analysis results:\n{combined}"},
    ])
    langfuse.update_current_span(output=content)
    return {"summary": content}


# Build graph: fan-out START -> 3 nodes, fan-in -> aggregate -> END
graph = StateGraph(AnalysisState)
graph.add_node("entities", entities_node)
graph.add_node("fields", fields_node)
graph.add_node("anomalies", anomalies_node)
graph.add_node("aggregate", aggregate_node)

graph.add_edge(START, "entities")
graph.add_edge(START, "fields")
graph.add_edge(START, "anomalies")

graph.add_edge("entities", "aggregate")
graph.add_edge("fields", "aggregate")
graph.add_edge("anomalies", "aggregate")
graph.add_edge("aggregate", END)

analyzer = graph.compile()

# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

@observe(name="parallel-analysis", as_type="chain")
def analyze_document(sample: dict) -> dict:
    image_name = sample["image"]
    img_path = IMAGES_DIR / image_name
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

    t0 = time.perf_counter()
    result = analyzer.invoke({
        "image_b64": img_b64,
        "entities": "",
        "fields": "",
        "anomalies": "",
        "summary": "",
    })
    elapsed = time.perf_counter() - t0

    # Score
    all_present = all([result["entities"], result["fields"], result["anomalies"]])
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses produced output" if all_present else "Some analyses empty",
    )

    langfuse.update_current_span(
        output=result["summary"],
        metadata={"total_time_s": round(elapsed, 2)},
    )
    return {k: result[k] for k in ("entities", "fields", "anomalies", "summary")}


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

        for key in ("entities", "fields", "anomalies", "summary"):
            print(f"\n  [{key.upper()}]\n  {result[key]}")

    langfuse.flush()
    print(f"\n{'=' * 60}")
    print("  Done.")
    print(f"{'=' * 60}\n")
