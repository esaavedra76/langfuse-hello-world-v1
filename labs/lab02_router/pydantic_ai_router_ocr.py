"""
Lab 02 - Router Pattern (Pydantic AI) -- OCR Document Router (Multimodal)

Classify document images by type and route to specialised
extraction handlers (invoice, receipt, letter, form, report).

Sends actual images to the multimodal LLM instead of pre-extracted OCR text.
Uses Pydantic AI Agents with Langfuse tracing.
"""

import sys
import os
import base64

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_pydantic_model_multimodal, pydantic_model_settings,
    score_trace, print_header, print_result, print_footer, Timer,
)
from pydantic_ai import Agent, BinaryContent
from prompt_loader import load_prompt, load_user_inputs, get_synthetic_image_path

_lab02_data = load_user_inputs("lab02_ocr_router.json")
SAMPLES = _lab02_data["samples"]

FRAMEWORK = "pydantic-ai"
CATEGORIES = ["invoice", "receipt", "letter", "form", "report"]

model = get_pydantic_model_multimodal()

router_agent = Agent(
    model,
    system_prompt=load_prompt("lab02_ocr_router_classify.txt"),
)

invoice_agent = Agent(model, system_prompt=load_prompt("lab02_ocr_handle_invoice.txt"))
receipt_agent = Agent(model, system_prompt=load_prompt("lab02_ocr_handle_receipt.txt"))
letter_agent = Agent(model, system_prompt=load_prompt("lab02_ocr_handle_letter.txt"))
form_agent = Agent(model, system_prompt=load_prompt("lab02_ocr_handle_form.txt"))
report_agent = Agent(model, system_prompt=load_prompt("lab02_ocr_handle_report.txt"))

handlers = {
    "invoice": invoice_agent,
    "receipt": receipt_agent,
    "letter": letter_agent,
    "form": form_agent,
    "report": report_agent,
}


def _load_image_b64(name: str) -> str:
    return base64.b64encode(get_synthetic_image_path(name).read_bytes()).decode()


def _make_image_content(image_name: str) -> list:
    """Build a multimodal user message: text prompt + image."""
    img_bytes = get_synthetic_image_path(image_name).read_bytes()
    return [
        "Classify this document image.",
        BinaryContent(data=img_bytes, media_type="image/jpeg"),
    ]


def _make_handler_content(image_name: str) -> list:
    """Build a multimodal user message for the handler agent."""
    img_bytes = get_synthetic_image_path(image_name).read_bytes()
    return [
        "Extract structured data from this document image.",
        BinaryContent(data=img_bytes, media_type="image/jpeg"),
    ]


@observe(name="router", as_type="chain")
def route_and_handle(image_name: str, expected: str) -> dict:
    langfuse.update_current_span(
        input={"image": image_name},
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    # Classify
    user_content = _make_image_content(image_name)
    with Timer("classify"):
        route_result = router_agent.run_sync(
            user_content, model_settings=pydantic_model_settings(),
        )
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
    handler_content = _make_handler_content(image_name)
    with Timer("handle"):
        response = handler.run_sync(
            handler_content, model_settings=pydantic_model_settings(),
        )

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
        metadata={"route": route, "correct": is_correct},
    )
    return {"route": route, "response": response.output, "correct": is_correct}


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
            result = route_and_handle(image_name, expected)

        correct += int(result["correct"])
        label = "CORRECT" if result["correct"] else "WRONG"
        print(f"  Route: {result['route']} (expected {expected}) [{label}]")
        print_result("Response", result["response"])

    accuracy = correct / len(SAMPLES) * 100
    print(f"\n{'─' * 60}")
    print(f"  Routing accuracy: {correct}/{len(SAMPLES)} ({accuracy:.0f}%)")

    print_footer()
