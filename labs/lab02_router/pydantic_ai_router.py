"""
Lab 02 - Router Pattern (Pydantic AI)

Customer support ticket routing: classify incoming queries and route
to specialised handlers (technical, billing, general).

Uses Pydantic AI Agents with Langfuse tracing.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_pydantic_model, pydantic_model_settings,
    score_trace, print_header, print_result, print_footer, Timer,
)
from pydantic_ai import Agent

SUPPORT_QUERIES = [
    "I keep getting a 500 error when calling the /api/users endpoint. Started happening after your last update.",
    "Can I get a refund for the double charge on my last invoice? Order #12345.",
    "What new features are planned for Q3? I'd love to see better reporting tools.",
    "The webhook integration with Slack stopped working. No events are being delivered.",
    "How do I update my billing address? I recently moved offices.",
]
EXPECTED_ROUTES = ["technical", "billing", "general", "technical", "billing"]

FRAMEWORK = "pydantic-ai"
CATEGORIES = ["technical", "billing", "general"]

model = get_pydantic_model()

router_agent = Agent(
    model,
    system_prompt=(
        "You are a support ticket router. Classify the query into exactly one "
        "category: technical, billing, or general. Reply with ONLY the category "
        "name, nothing else."
    ),
)

technical_agent = Agent(
    model,
    system_prompt=(
        "You are a technical support specialist. Diagnose the issue and "
        "suggest specific troubleshooting steps."
    ),
)
billing_agent = Agent(
    model,
    system_prompt=(
        "You are a billing support specialist. Help with invoices, payments, "
        "refunds, and pricing questions."
    ),
)
general_agent = Agent(
    model,
    system_prompt=(
        "You are a general support agent. Help with account info, feature "
        "requests, and general inquiries."
    ),
)

handlers = {
    "technical": technical_agent,
    "billing": billing_agent,
    "general": general_agent,
}


@observe(name="router")
def route_and_handle(query: str, expected: str) -> dict:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    # Route
    with Timer("classify"):
        route_result = router_agent.run_sync(query, model_settings=pydantic_model_settings())
    route = route_result.output.strip().lower()

    # Normalise to a known category
    for cat in CATEGORIES:
        if cat in route:
            route = cat
            break
    else:
        route = "general"

    # Handle
    handler = handlers.get(route, general_agent)
    with Timer("handle"):
        response = handler.run_sync(query, model_settings=pydantic_model_settings())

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
