"""
Lab 02 - Router Pattern (Pydantic AI) [BAREBONE] -- OCR Document Router (Multimodal)

Classify document images by type and route to specialised
extraction handlers (invoice, receipt, letter, form, report).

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

from pydantic_ai import Agent, BinaryContent, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------
IMAGES_DIR = Path(__file__).resolve().parent.parent.parent / "synthetic_data" / "images"


def load_image_b64(name: str) -> str:
    return base64.b64encode((IMAGES_DIR / name).read_bytes()).decode()


def _load_image_bytes(name: str) -> bytes:
    return (IMAGES_DIR / name).read_bytes()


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

FRAMEWORK = "pydantic-ai"
CATEGORIES = ["invoice", "receipt", "letter", "form", "report"]

# ---------------------------------------------------------------------------
# Model & Agents
# ---------------------------------------------------------------------------
model = OpenAIChatModel(
    MODEL,
    provider=OpenAIProvider(base_url=f"{OLLAMA_BASE}/v1", api_key="ollama"),
)
settings = ModelSettings(max_tokens=2048, temperature=0.7)

router_agent = Agent(model, system_prompt=ROUTER_PROMPT)
invoice_agent = Agent(model, system_prompt=INVOICE_PROMPT)
receipt_agent = Agent(model, system_prompt=RECEIPT_PROMPT)
letter_agent = Agent(model, system_prompt=LETTER_PROMPT)
form_agent = Agent(model, system_prompt=FORM_PROMPT)
report_agent = Agent(model, system_prompt=REPORT_PROMPT)

handlers = {
    "invoice": invoice_agent,
    "receipt": receipt_agent,
    "letter": letter_agent,
    "form": form_agent,
    "report": report_agent,
}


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
# Core logic
# ---------------------------------------------------------------------------
@observe(name="router", as_type="chain")
def route_and_handle(image_name: str, expected: str) -> dict:
    langfuse.update_current_span(
        input={"image": image_name},
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    img_bytes = _load_image_bytes(image_name)

    # Classify
    classify_content = [
        "Classify this document image.",
        BinaryContent(data=img_bytes, media_type="image/jpeg"),
    ]
    t0 = time.perf_counter()
    route_result = router_agent.run_sync(classify_content, model_settings=settings)
    classify_time = time.perf_counter() - t0
    route = route_result.output.strip().lower()

    # Normalise to a known category
    for cat in CATEGORIES:
        if cat in route:
            route = cat
            break
    else:
        route = "invoice"  # fallback

    # Handle
    handler = handlers.get(route, invoice_agent)
    handler_content = [
        "Extract structured data from this document image.",
        BinaryContent(data=img_bytes, media_type="image/jpeg"),
    ]
    t0 = time.perf_counter()
    response = handler.run_sync(handler_content, model_settings=settings)
    handle_time = time.perf_counter() - t0

    # Score routing accuracy
    is_correct = route == expected
    score_trace(
        "routing-accuracy",
        is_correct,
        data_type="BOOLEAN",
        comment=f"Routed to '{route}', expected '{expected}'",
    )

    langfuse.update_current_span(
        output=response.output,
        metadata={
            "route": route,
            "correct": is_correct,
            "classify_seconds": round(classify_time, 2),
            "handle_seconds": round(handle_time, 2),
        },
    )
    return {"route": route, "response": response.output, "correct": is_correct}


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
