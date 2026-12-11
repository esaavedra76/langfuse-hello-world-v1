"""
Lab 02 - Router Pattern (Google ADK) -- OCR Document Router (Multimodal)

Classify document images and route to specialised extraction handlers
(invoice, receipt, letter, form, report). Sends actual images to the
multimodal LLM via Google ADK inline image parts.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_adk_model, run_adk_agent_sync, adk_image_content,
    score_trace, print_header, print_result, print_footer, Timer,
)
from google.adk.agents import LlmAgent
from prompt_loader import load_prompt, load_user_inputs, get_synthetic_image_path

_lab02_data = load_user_inputs("lab02_ocr_router.json")
SAMPLES = _lab02_data["samples"]

FRAMEWORK = "google-adk"
CATEGORIES = ["invoice", "receipt", "letter", "form", "report"]

model = get_adk_model()

router_agent = LlmAgent(
    name="router", model=model,
    instruction=load_prompt("lab02_ocr_router_classify.txt"),
)

handlers = {
    cat: LlmAgent(
        name=f"handle_{cat}", model=model,
        instruction=load_prompt(f"lab02_ocr_handle_{cat}.txt"),
    )
    for cat in CATEGORIES
}


@observe(name="router", as_type="chain")
def route_and_handle(image_name: str, expected: str) -> dict:
    langfuse.update_current_span(
        input={"image": image_name},
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )
    img_bytes = get_synthetic_image_path(image_name).read_bytes()

    # Classify
    with Timer("classify"):
        route_raw = run_adk_agent_sync(
            router_agent,
            adk_image_content("Classify this document image.", img_bytes),
            app_name="lab02-ocr-router",
        )
    route = route_raw.strip().lower()
    for cat in CATEGORIES:
        if cat in route:
            route = cat
            break
    else:
        route = "invoice"

    # Handle
    handler = handlers.get(route, handlers["invoice"])
    with Timer("handle"):
        response = run_adk_agent_sync(
            handler,
            adk_image_content("Extract structured data from this document image.", img_bytes),
            app_name=f"lab02-ocr-handle-{route}",
        )

    is_correct = route == expected
    score_trace(
        "routing-accuracy", is_correct,
        data_type="BOOLEAN",
        comment=f"Routed to '{route}', expected '{expected}'",
    )

    langfuse.update_current_span(output=response, metadata={"route": route, "correct": is_correct})
    return {"route": route, "response": response, "correct": is_correct}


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
