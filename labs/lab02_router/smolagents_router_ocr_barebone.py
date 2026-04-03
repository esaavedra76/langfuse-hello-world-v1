"""
Lab 02 - Router Pattern (smolagents) [BAREBONE] -- OCR Document Router

Classify OCR text by document type using a ToolCallingAgent that picks
the correct handler tool (invoice, receipt, letter, form, report).

Self-contained script -- no imports from project shared modules.
"""

import os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()
MODEL = os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

import requests
from smolagents import ToolCallingAgent, OpenAIServerModel, tool

# ---------------------------------------------------------------------------
# Inline prompts
# ---------------------------------------------------------------------------
ROUTER_PROMPT = "You classify OCR document text into exactly one type: invoice, receipt, letter, form, or report. Reply with ONLY the document type, nothing else."
INVOICE_PROMPT = "You are an invoice processor. Extract: invoice number, date, customer name, line items (name, quantity, unit price, line total), and grand total. Output as structured text."
RECEIPT_PROMPT = "You are a receipt processor. Extract: store name, date, items with prices, total amount, and payment method. Output as structured text."
LETTER_PROMPT = "You are a letter analyzer. Extract: sender, recipient, date, subject/reference, key points or requests, and closing. Output as structured text."
FORM_PROMPT = "You are a form processor. Extract all field-value pairs from the form. Output each as: Field: Value. One per line."
REPORT_PROMPT = "You are a report analyzer. Extract: title, date, key metrics with values, highlights, and action items. Output as structured text."

# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------
SAMPLES = [
    {
        "expected_route": "invoice",
        "ocr_text": "INVOICE INV-2026-0042\nDate: April 1, 2026\nCustomer: Acme Corp.\n\nItem              Qty    Unit Price    Total\nWidget A           3      $12.99       $38.97\nGadget B           1      $49.50       $49.50\nConnector C        5      $3.25        $16.25\n\nTOTAL: $104.72",
    },
    {
        "expected_route": "receipt",
        "ocr_text": "CORNER MARKET\n123 Main St, Springfield\nDate: 04/01/2026 14:32\n\nOrganic Milk 1L         $4.99\nWhole Wheat Bread       $3.49\nFree Range Eggs (12)    $6.99\nBananas (bunch)         $2.29\nCheddar Cheese 200g     $5.49\n\nTOTAL  $23.25\nPaid: VISA **** 4821\nThank you for your purchase!",
    },
    {
        "expected_route": "letter",
        "ocr_text": "DataFlow Analytics Ltd.\n789 Innovation Drive, San Jose, CA 95112\nApril 1, 2026\n\nMs. Sarah Chen, CTO\nTechForward Inc., 321 Enterprise Ave, Austin, TX 78701\n\nRe: Partnership Proposal - Data Integration Platform\n\nDear Ms. Chen,\n\nWe are writing to propose a strategic partnership between DataFlow Analytics and TechForward Inc. Our data integration platform would complement your existing analytics suite, enabling your clients to consolidate data sources seamlessly.\n\nWe believe this collaboration could increase processing efficiency by 40% while reducing integration costs.\n\nWe would welcome the opportunity to discuss this further.\n\nSincerely,\nJames Morrison, VP Business Development",
    },
    {
        "expected_route": "form",
        "ocr_text": "EMPLOYEE ONBOARDING FORM\n\nFull Name: Alexandra M. Rivera\nEmployee ID: EMP-2026-0384\nDepartment: Engineering - Backend Team\nStart Date: April 15, 2026\nManager: Kevin O'Brien\nOffice Location: Building C, Floor 3, Desk 42\nEmail: a.rivera@company.com\nEmergency Contact: Miguel Rivera - (555) 012-3456",
    },
    {
        "expected_route": "report",
        "ocr_text": "Q1 2026 - PERFORMANCE SUMMARY REPORT\nDataFlow Analytics - Internal\nApril 1, 2026\n\nKey Metrics\nRevenue: $1.24M (+12% QoQ)\nActive Users: 8,420 (+18% QoQ)\nUptime: 99.97%\nAvg Response Time: 142ms (-8% QoQ)\n\nHighlights\n- Launched v3.2 with real-time dashboards\n- Onboarded 3 enterprise clients\n- Reduced infrastructure costs by 15%\n\nAction Items\n1. Scale ingestion pipeline to 50K events/sec\n2. Complete SOC 2 Type II audit by June\n3. Hire 2 senior backend engineers",
    },
]

FRAMEWORK = "smolagents"
ROUTE_MAP = {
    "handle_invoice": "invoice",
    "handle_receipt": "receipt",
    "handle_letter": "letter",
    "handle_form": "form",
    "handle_report": "report",
}


# ---------------------------------------------------------------------------
# Raw LLM call via Ollama REST API (used inside tools)
# ---------------------------------------------------------------------------
def call_llm(messages, max_tokens=2048, temperature=0.7):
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
# Handler tools (agent picks the right one = routing)
# ---------------------------------------------------------------------------
@tool
def handle_invoice(ocr_text: str) -> str:
    """Extract structured data from an invoice document: invoice numbers, dates, line items, totals.

    Args:
        ocr_text: The OCR text from an invoice document.
    """
    return call_llm([
        {"role": "system", "content": INVOICE_PROMPT},
        {"role": "user", "content": ocr_text},
    ])


@tool
def handle_receipt(ocr_text: str) -> str:
    """Extract structured data from a receipt: store name, items, prices, total, payment method.

    Args:
        ocr_text: The OCR text from a receipt document.
    """
    return call_llm([
        {"role": "system", "content": RECEIPT_PROMPT},
        {"role": "user", "content": ocr_text},
    ])


@tool
def handle_letter(ocr_text: str) -> str:
    """Extract structured data from a letter: sender, recipient, date, subject, key points.

    Args:
        ocr_text: The OCR text from a letter document.
    """
    return call_llm([
        {"role": "system", "content": LETTER_PROMPT},
        {"role": "user", "content": ocr_text},
    ])


@tool
def handle_form(ocr_text: str) -> str:
    """Extract all field-value pairs from a form document.

    Args:
        ocr_text: The OCR text from a form document.
    """
    return call_llm([
        {"role": "system", "content": FORM_PROMPT},
        {"role": "user", "content": ocr_text},
    ])


@tool
def handle_report(ocr_text: str) -> str:
    """Extract structured data from a report: title, metrics, highlights, action items.

    Args:
        ocr_text: The OCR text from a report document.
    """
    return call_llm([
        {"role": "system", "content": REPORT_PROMPT},
        {"role": "user", "content": ocr_text},
    ])


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
sm_model = OpenAIServerModel(
    model_id=MODEL,
    api_base=f"{OLLAMA_BASE}/v1",
    api_key="ollama",
)

agent = ToolCallingAgent(
    tools=[handle_invoice, handle_receipt, handle_letter, handle_form, handle_report],
    model=sm_model,
    max_steps=3,
)


# ---------------------------------------------------------------------------
# Route detection from step log
# ---------------------------------------------------------------------------
def _detect_route(agent_obj) -> str:
    """Inspect the agent's step log to find which tool was called."""
    for step in reversed(agent_obj.step_log):
        if hasattr(step, "tool_calls") and step.tool_calls:
            tool_name = step.tool_calls[0].name
            if tool_name in ROUTE_MAP:
                return ROUTE_MAP[tool_name]
    return "invoice"


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------
@observe(name="router")
def route_and_handle(ocr_text: str, expected: str) -> dict:
    langfuse.update_current_span(
        input=ocr_text,
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    t0 = time.perf_counter()
    response = agent.run(ocr_text)
    elapsed = time.perf_counter() - t0

    route = _detect_route(agent)

    is_correct = route == expected
    score_trace(
        "routing-accuracy",
        is_correct,
        data_type="BOOLEAN",
        comment=f"Routed to '{route}', expected '{expected}'",
    )

    langfuse.update_current_span(
        output=str(response),
        metadata={"route": route, "correct": is_correct, "elapsed_seconds": round(elapsed, 2)},
    )
    return {"route": route, "response": str(response), "correct": is_correct}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"\n{'=' * 60}")
    print(f"  Lab 02 - Router Pattern / OCR ({FRAMEWORK}) [BAREBONE]")
    print(f"{'=' * 60}")

    correct = 0
    for i, sample in enumerate(SAMPLES, 1):
        ocr_text = sample["ocr_text"]
        expected = sample["expected_route"]

        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(SAMPLES)}")
        print(f"  Input: {ocr_text[:80]}...")

        with propagate_attributes(
            tags=["lab-02", "router", FRAMEWORK, "ocr", "barebone"],
            metadata={"pattern": "router"},
        ):
            result = route_and_handle(ocr_text, expected)

        correct += int(result["correct"])
        label = "CORRECT" if result["correct"] else "WRONG"
        print(f"  Route: {result['route']} (expected {expected}) [{label}]")
        print(f"  Response: {result['response'][:120]}...")

    accuracy = correct / len(SAMPLES) * 100
    print(f"\n{'─' * 60}")
    print(f"  Routing accuracy: {correct}/{len(SAMPLES)} ({accuracy:.0f}%)")

    langfuse.flush()
    print(f"\n{'=' * 60}")
    print("  Done -- traces flushed to Langfuse")
    print(f"{'=' * 60}\n")
