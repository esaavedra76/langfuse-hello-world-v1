"""
Lab 02 - Router Pattern (LangGraph) [BAREBONE] -- OCR Document Router

Classify OCR text by document type using a StateGraph with conditional
edges, then route to specialised extraction handler nodes
(invoice, receipt, letter, form, report).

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
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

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

FRAMEWORK = "langgraph"
CATEGORIES = ["invoice", "receipt", "letter", "form", "report"]


# ---------------------------------------------------------------------------
# Raw LLM call via Ollama REST API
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
# State
# ---------------------------------------------------------------------------
class RouterState(TypedDict):
    ocr_text: str
    route: str
    response: str


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------
@observe(name="classify-route")
def classify_node(state: RouterState) -> dict:
    content = call_llm([
        {"role": "system", "content": ROUTER_PROMPT},
        {"role": "user", "content": state["ocr_text"]},
    ])
    route = content.strip().lower()
    for cat in CATEGORIES:
        if cat in route:
            return {"route": cat}
    return {"route": "invoice"}  # fallback


def route_decision(state: RouterState) -> str:
    return state["route"]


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
        content = call_llm([
            {"role": "system", "content": HANDLER_PROMPTS[category]},
            {"role": "user", "content": state["ocr_text"]},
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
@observe(name="router")
def route_and_handle(ocr_text: str, expected: str) -> dict:
    langfuse.update_current_span(
        input=ocr_text,
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    t0 = time.perf_counter()
    result = router.invoke({"ocr_text": ocr_text, "route": "", "response": ""})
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
