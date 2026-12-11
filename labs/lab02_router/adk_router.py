"""
Lab 02 - Router Pattern (Google ADK)

Customer support ticket routing: classify incoming queries and route
to specialised handlers (technical, billing, general).

Uses Google ADK ``LlmAgent`` instances with Langfuse tracing.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_adk_model, run_adk_agent_sync,
    score_trace, print_header, print_result, print_footer, Timer,
)
from google.adk.agents import LlmAgent
from prompt_loader import load_prompt, load_user_inputs

_lab02_data = load_user_inputs("lab02_support_queries.json")
SUPPORT_QUERIES = _lab02_data["queries"]
EXPECTED_ROUTES = _lab02_data["expected_routes"]

FRAMEWORK = "google-adk"
CATEGORIES = ["technical", "billing", "general"]

model = get_adk_model()

router_agent = LlmAgent(
    name="router",
    model=model,
    instruction=load_prompt("lab02_router_classify.txt"),
)

handlers = {
    "technical": LlmAgent(
        name="handle_technical", model=model,
        instruction=load_prompt("lab02_handle_technical.txt"),
    ),
    "billing": LlmAgent(
        name="handle_billing", model=model,
        instruction=load_prompt("lab02_handle_billing.txt"),
    ),
    "general": LlmAgent(
        name="handle_general", model=model,
        instruction=load_prompt("lab02_handle_general.txt"),
    ),
}


@observe(name="router", as_type="chain")
def route_and_handle(query: str, expected: str) -> dict:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    # Route
    with Timer("classify"):
        route_raw = run_adk_agent_sync(router_agent, query, app_name="lab02-router")
    route = route_raw.strip().lower()
    for cat in CATEGORIES:
        if cat in route:
            route = cat
            break
    else:
        route = "general"

    # Handle
    handler = handlers.get(route, handlers["general"])
    with Timer("handle"):
        response = run_adk_agent_sync(handler, query, app_name=f"lab02-handle-{route}")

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
    print_header(2, "Router Pattern", FRAMEWORK)

    correct = 0
    for i, (query, expected) in enumerate(zip(SUPPORT_QUERIES, EXPECTED_ROUTES), 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(SUPPORT_QUERIES)}")
        print(f"  Input: {query[:80]}...")

        with propagate_attributes(
            tags=["lab-02", "router", FRAMEWORK],
            metadata={"pattern": "router"},
        ):
            result = route_and_handle(query, expected)

        correct += int(result["correct"])
        label = "CORRECT" if result["correct"] else "WRONG"
        print(f"  Route: {result['route']} (expected {expected}) [{label}]")
        print_result("Response", result["response"])

    accuracy = correct / len(SUPPORT_QUERIES) * 100
    print(f"\n{'─' * 60}")
    print(f"  Routing accuracy: {correct}/{len(SUPPORT_QUERIES)} ({accuracy:.0f}%)")

    print_footer()
