"""Lab 02 - Router Pattern (LangGraph) -- OCR Document Router (Multimodal)

Classify document images by type using a StateGraph with conditional
edges, then route to specialised extraction handler nodes
(invoice, receipt, letter, form, report).

Sends actual images to the multimodal LLM instead of pre-extracted OCR text.
"""

import sys, os, base64

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from prompt_loader import load_prompt, load_user_inputs, get_synthetic_image_path

_lab02_data = load_user_inputs("lab02_ocr_router.json")
SAMPLES = _lab02_data["samples"]

FRAMEWORK = "langgraph"
CATEGORIES = ["invoice", "receipt", "letter", "form", "report"]


def _load_image_b64(name: str) -> str:
    return base64.b64encode(get_synthetic_image_path(name).read_bytes()).decode()


class RouterState(TypedDict):
    image_name: str
    image_b64: str
    route: str
    response: str


@observe(name="classify-route")
def classify_node(state: RouterState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": load_prompt("lab02_ocr_router_classify.txt")},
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
    "invoice": load_prompt("lab02_ocr_handle_invoice.txt"),
    "receipt": load_prompt("lab02_ocr_handle_receipt.txt"),
    "letter": load_prompt("lab02_ocr_handle_letter.txt"),
    "form": load_prompt("lab02_ocr_handle_form.txt"),
    "report": load_prompt("lab02_ocr_handle_report.txt"),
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


# Build the graph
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


@observe(name="router", as_type="chain")
def route_and_handle(image_name: str, expected: str) -> dict:
    langfuse.update_current_span(
        input={"image": image_name},
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    image_b64 = _load_image_b64(image_name)
    result = router.invoke({
        "image_name": image_name,
        "image_b64": image_b64,
        "route": "",
        "response": "",
    })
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
        metadata={"route": route, "correct": is_correct},
    )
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
