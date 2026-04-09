"""
Lab 02 - Router Pattern (LangGraph) [BAREBONE] -- OCR Document Router (Multimodal)

Classify document images by type using a StateGraph with conditional
edges, then route to specialised extraction handler nodes
(invoice, receipt, letter, form, report).

Sends actual images to the multimodal LLM instead of pre-extracted OCR text.
Self-contained script -- no imports from project shared modules.
"""

import os, sys, time, base64
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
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
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------
IMAGES_DIR = Path(__file__).resolve().parent.parent.parent / "synthetic_data" / "images"


def load_image_b64(name: str) -> str:
    return base64.b64encode((IMAGES_DIR / name).read_bytes()).decode()


# ---------------------------------------------------------------------------
# Inline prompts
# ---------------------------------------------------------------------------
ROUTER_PROMPT = _load_prompt("lab02_ocr_router_classify", "You classify document images into exactly one type: invoice, receipt, letter, form, or report. Look at the document image provided and determine its type. Reply with ONLY the document type, nothing else.")
INVOICE_PROMPT = _load_prompt("lab02_ocr_handle_invoice", "You are an invoice processor. Extract from this document image: invoice number, date, customer name, line items (name, quantity, unit price, line total), and grand total. Output as structured text.")
RECEIPT_PROMPT = _load_prompt("lab02_ocr_handle_receipt", "You are a receipt processor. Extract from this document image: store name, date, items with prices, total amount, and payment method. Output as structured text.")
LETTER_PROMPT = _load_prompt("lab02_ocr_handle_letter", "You are a letter analyzer. Extract from this document image: sender, recipient, date, subject/reference, key points or requests, and closing. Output as structured text.")
FORM_PROMPT = _load_prompt("lab02_ocr_handle_form", "You are a form processor. Extract all field-value pairs from this document image. Output each as: Field: Value. One per line.")
REPORT_PROMPT = _load_prompt("lab02_ocr_handle_report", "You are a report analyzer. Extract from this document image: title, date, key metrics with values, highlights, and action items. Output as structured text.")

# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------
OCR_SAMPLES = [
    {"image": "invoice_00_clean.jpg", "expected_route": "invoice"},
    {"image": "receipt_00_scanned.jpg", "expected_route": "receipt"},
    {"image": "letter_00_dirty.jpg", "expected_route": "letter"},
    {"image": "form_00_clean.jpg", "expected_route": "form"},
    {"image": "report_00_scanned.jpg", "expected_route": "report"},
]

FRAMEWORK = "langgraph"
CATEGORIES = ["invoice", "receipt", "letter", "form", "report"]


# ---------------------------------------------------------------------------
# Raw LLM call via Ollama REST API (with image support)
# ---------------------------------------------------------------------------
def call_llm(messages, max_tokens=2048, temperature=0.7):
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
            "model": MODEL,
            "messages": messages,
            "think": False,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": temperature},
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    """Langfuse-traced LLM call -- logs input, output, model, and token usage."""
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
        metadata={"provider": _PROVIDER},
    )
    content = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content)
    return content


# ---------------------------------------------------------------------------
# Scoring helper
# ---------------------------------------------------------------------------
def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(
        trace_id=langfuse.get_current_trace_id(),
        name=name,
        value=value,
        data_type=data_type,
    )
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class RouterState(TypedDict):
    image_name: str
    image_b64: str
    route: str
    response: str


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------
@observe(name="classify-route")
def classify_node(state: RouterState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": ROUTER_PROMPT},
        {"role": "user", "content": "Classify this document image.",
         "images": [state["image_b64"]]},
    ])
    route = content.strip().lower()
    for cat in CATEGORIES:
        if cat in route:
            return {"route": cat}
    return {"route": "invoice"}  # fallback


@observe(name="route_decision")
def route_decision(state: RouterState) -> str:
    result = state["route"]
    langfuse.update_current_span(output=result, metadata={"route": result})
    return result


HANDLER_PROMPTS = {
    "invoice": INVOICE_PROMPT,
    "receipt": RECEIPT_PROMPT,
    "letter": LETTER_PROMPT,
    "form": FORM_PROMPT,
    "report": REPORT_PROMPT,
}


def _make_handler(category: str):
    @observe(name=f"handle-{category}")
    def _node(state: RouterState) -> dict:
        content = traced_llm_call([
            {"role": "system", "content": HANDLER_PROMPTS[category]},
            {"role": "user", "content": "Extract structured data from this document image.",
             "images": [state["image_b64"]]},
        ])
        return {"response": content}
    _node.__name__ = f"{category}_node"
    return _node


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------
graph = StateGraph(RouterState)
graph.add_node("classify", classify_node)
for cat in CATEGORIES:
    graph.add_node(cat, _make_handler(cat))

graph.add_edge(START, "classify")
graph.add_conditional_edges(
    "classify",
    route_decision,
    {cat: cat for cat in CATEGORIES},
)
for cat in CATEGORIES:
    graph.add_edge(cat, END)

router = graph.compile()


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------
@observe(name="router", as_type="chain")
def route_and_handle(image_name: str, expected: str) -> dict:
    langfuse.update_current_span(
        input={"image": image_name},
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    image_b64 = load_image_b64(image_name)

    t0 = time.perf_counter()
    result = router.invoke({
        "image_name": image_name,
        "image_b64": image_b64,
        "route": "",
        "response": "",
    })
    elapsed = time.perf_counter() - t0

    route = result["route"]
    response = result["response"]

    is_correct = route == expected
    score_trace(
        "routing-accuracy",
        is_correct,
        data_type="BOOLEAN",
        comment=f"Routed to '{route}', expected '{expected}'",
    )

    langfuse.update_current_span(
        output=response,
        metadata={"route": route, "correct": is_correct, "elapsed_seconds": round(elapsed, 2)},
    )
    return {"route": route, "response": response, "correct": is_correct}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"\n{'=' * 60}")
    print(f"  Lab 02 - Router Pattern / OCR ({FRAMEWORK}) [BAREBONE]")
    print(f"{'=' * 60}")

    correct = 0
    for i, sample in enumerate(OCR_SAMPLES, 1):
        image_name = sample["image"]
        expected = sample["expected_route"]

        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)}")
        print(f"  Image: {image_name}  (expected: {expected})")

        with propagate_attributes(
            tags=["lab-02", "router", FRAMEWORK, "ocr", "barebone"],
            metadata={"pattern": "router"},
        ):
            result = route_and_handle(image_name, expected)

        correct += int(result["correct"])
        label = "CORRECT" if result["correct"] else "WRONG"
        print(f"  Route: {result['route']} (expected {expected}) [{label}]")
        print(f"  Response: {result['response'][:120]}...")

    accuracy = correct / len(OCR_SAMPLES) * 100
    print(f"\n{'─' * 60}")
    print(f"  Routing accuracy: {correct}/{len(OCR_SAMPLES)} ({accuracy:.0f}%)")

    langfuse.flush()
    print(f"\n{'=' * 60}")
    print("  Done -- traces flushed to Langfuse")
    print(f"{'=' * 60}\n")
