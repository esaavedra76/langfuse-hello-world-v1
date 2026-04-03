"""Lab 02 - Router Pattern (smolagents) -- OCR Document Router

Classify OCR text by document type using a ToolCallingAgent that picks
the correct handler tool (invoice, receipt, letter, form, report).
"""

import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, get_smolagents_model,
    traced_llm_call, score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool
from prompt_loader import load_prompt, load_user_inputs

_lab02_data = load_user_inputs("lab02_ocr_router.json")
SAMPLES = _lab02_data["samples"]

FRAMEWORK = "smolagents"
ROUTE_MAP = {
    "handle_invoice": "invoice",
    "handle_receipt": "receipt",
    "handle_letter": "letter",
    "handle_form": "form",
    "handle_report": "report",
}


@tool
def handle_invoice(ocr_text: str) -> str:
    """Extract structured data from an invoice document: invoice numbers, dates, line items, totals.

    Args:
        ocr_text: The OCR text from an invoice document.
    """
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab02_ocr_handle_invoice.txt")},
        {"role": "user", "content": ocr_text},
    ])


@tool
def handle_receipt(ocr_text: str) -> str:
    """Extract structured data from a receipt: store name, items, prices, total, payment method.

    Args:
        ocr_text: The OCR text from a receipt document.
    """
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab02_ocr_handle_receipt.txt")},
        {"role": "user", "content": ocr_text},
    ])


@tool
def handle_letter(ocr_text: str) -> str:
    """Extract structured data from a letter: sender, recipient, date, subject, key points.

    Args:
        ocr_text: The OCR text from a letter document.
    """
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab02_ocr_handle_letter.txt")},
        {"role": "user", "content": ocr_text},
    ])


@tool
def handle_form(ocr_text: str) -> str:
    """Extract all field-value pairs from a form document.

    Args:
        ocr_text: The OCR text from a form document.
    """
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab02_ocr_handle_form.txt")},
        {"role": "user", "content": ocr_text},
    ])


@tool
def handle_report(ocr_text: str) -> str:
    """Extract structured data from a report: title, metrics, highlights, action items.

    Args:
        ocr_text: The OCR text from a report document.
    """
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab02_ocr_handle_report.txt")},
        {"role": "user", "content": ocr_text},
    ])


smolagents_model = get_smolagents_model()
agent = ToolCallingAgent(
    tools=[handle_invoice, handle_receipt, handle_letter, handle_form, handle_report],
    model=smolagents_model,
    max_steps=3,
)


def _detect_route(agent_obj) -> str:
    """Inspect the agent's step log to find which tool was called."""
    for step in reversed(agent_obj.step_log):
        if hasattr(step, "tool_calls") and step.tool_calls:
            tool_name = step.tool_calls[0].name
            if tool_name in ROUTE_MAP:
                return ROUTE_MAP[tool_name]
    return "invoice"


@observe(name="router")
def route_and_handle(ocr_text: str, expected: str) -> dict:
    langfuse.update_current_span(
        input=ocr_text,
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    response = agent.run(ocr_text)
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
        metadata={"route": route, "correct": is_correct},
    )
    return {"route": route, "response": str(response), "correct": is_correct}


if __name__ == "__main__":
    print_header(2, "Router Pattern (OCR)", FRAMEWORK)

    correct = 0
    for i, sample in enumerate(SAMPLES, 1):
        ocr_text = sample["ocr_text"]
        expected = sample["expected_route"]

        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(SAMPLES)}")
        print(f"  Input: {ocr_text[:80]}...")

        with propagate_attributes(
            tags=["lab-02", "router", FRAMEWORK, "ocr"],
            metadata={"pattern": "router"},
        ):
            with Timer("route+handle"):
                result = route_and_handle(ocr_text, expected)

        correct += int(result["correct"])
        label = "CORRECT" if result["correct"] else "WRONG"
        print(f"  Route: {result['route']} (expected {expected}) [{label}]")
        print_result("Response", result["response"])

    accuracy = correct / len(SAMPLES) * 100
    print(f"\n{'─' * 60}")
    print(f"  Routing accuracy: {correct}/{len(SAMPLES)} ({accuracy:.0f}%)")

    print_footer()
