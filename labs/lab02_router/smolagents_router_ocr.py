"""Lab 02 - Router Pattern (smolagents) -- OCR Document Router (Multimodal)

Classify document images by type using a ToolCallingAgent that picks
the correct handler tool (invoice, receipt, letter, form, report).

Sends actual images to the multimodal LLM instead of pre-extracted OCR text.
Each handler tool loads the image and sends it to the LLM for extraction.
"""

import sys, os, base64

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, get_smolagents_model,
    traced_llm_call, score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool
from prompt_loader import load_prompt, load_user_inputs, get_synthetic_image_path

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


def _load_image_b64(name: str) -> str:
    return base64.b64encode(get_synthetic_image_path(name).read_bytes()).decode()


@tool
def handle_invoice(image_name: str) -> str:
    """Extract structured data from an invoice document image: invoice numbers, dates, line items, totals.

    Args:
        image_name: The filename of the invoice document image.
    """
    b64 = _load_image_b64(image_name)
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab02_ocr_handle_invoice.txt")},
        {"role": "user", "content": "Extract structured data from this document image.",
         "images": [b64]},
    ])


@tool
def handle_receipt(image_name: str) -> str:
    """Extract structured data from a receipt document image: store name, items, prices, total, payment method.

    Args:
        image_name: The filename of the receipt document image.
    """
    b64 = _load_image_b64(image_name)
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab02_ocr_handle_receipt.txt")},
        {"role": "user", "content": "Extract structured data from this document image.",
         "images": [b64]},
    ])


@tool
def handle_letter(image_name: str) -> str:
    """Extract structured data from a letter document image: sender, recipient, date, subject, key points.

    Args:
        image_name: The filename of the letter document image.
    """
    b64 = _load_image_b64(image_name)
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab02_ocr_handle_letter.txt")},
        {"role": "user", "content": "Extract structured data from this document image.",
         "images": [b64]},
    ])


@tool
def handle_form(image_name: str) -> str:
    """Extract all field-value pairs from a form document image.

    Args:
        image_name: The filename of the form document image.
    """
    b64 = _load_image_b64(image_name)
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab02_ocr_handle_form.txt")},
        {"role": "user", "content": "Extract structured data from this document image.",
         "images": [b64]},
    ])


@tool
def handle_report(image_name: str) -> str:
    """Extract structured data from a report document image: title, metrics, highlights, action items.

    Args:
        image_name: The filename of the report document image.
    """
    b64 = _load_image_b64(image_name)
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab02_ocr_handle_report.txt")},
        {"role": "user", "content": "Extract structured data from this document image.",
         "images": [b64]},
    ])


smolagents_model = get_smolagents_model()
agent = ToolCallingAgent(
    tools=[handle_invoice, handle_receipt, handle_letter, handle_form, handle_report],
    model=smolagents_model,
    max_steps=3,
)


def _detect_route(agent_obj) -> str:
    """Inspect the agent's step log to find which tool was called."""
    for step in reversed(agent_obj.memory.steps):
        if hasattr(step, "tool_calls") and step.tool_calls:
            tool_name = step.tool_calls[0].name
            if tool_name in ROUTE_MAP:
                return ROUTE_MAP[tool_name]
    return "invoice"


@observe(name="router", as_type="chain")
def route_and_handle(image_name: str, expected: str) -> dict:
    langfuse.update_current_span(
        input={"image": image_name},
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    prompt = f"Classify and process this document: {image_name}"
    response = agent.run(prompt)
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
        image_name = sample["image"]
        expected = sample["expected_route"]

        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(SAMPLES)}")
        print(f"  Image: {image_name}  (expected: {expected})")

        with propagate_attributes(
            tags=["lab-02", "router", FRAMEWORK, "ocr"],
            metadata={"pattern": "router"},
        ):
            with Timer("route+handle"):
                result = route_and_handle(image_name, expected)

        correct += int(result["correct"])
        label = "CORRECT" if result["correct"] else "WRONG"
        print(f"  Route: {result['route']} (expected {expected}) [{label}]")
        print_result("Response", result["response"])

    accuracy = correct / len(SAMPLES) * 100
    print(f"\n{'─' * 60}")
    print(f"  Routing accuracy: {correct}/{len(SAMPLES)} ({accuracy:.0f}%)")

    print_footer()
