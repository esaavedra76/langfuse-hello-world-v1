"""Lab 02 - Router Pattern (smolagents) — ToolCallingAgent routing."""

import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, get_smolagents_model,
    traced_llm_call, score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool

SUPPORT_QUERIES = [
    "I keep getting a 500 error when calling the /api/users endpoint. Started happening after your last update.",
    "Can I get a refund for the double charge on my last invoice? Order #12345.",
    "What new features are planned for Q3? I'd love to see better reporting tools.",
    "The webhook integration with Slack stopped working. No events are being delivered.",
    "How do I update my billing address? I recently moved offices.",
]
EXPECTED_ROUTES = ["technical", "billing", "general", "technical", "billing"]

FRAMEWORK = "smolagents"
ROUTE_MAP = {
    "handle_technical_issue": "technical",
    "handle_billing_issue": "billing",
    "handle_general_inquiry": "general",
}


@tool
def handle_technical_issue(query: str) -> str:
    """Handle technical support queries: software bugs, API errors, integration issues.

    Args:
        query: The customer's technical support query.
    """
    return traced_llm_call([
        {"role": "system", "content": "You are a technical support specialist. Diagnose the issue and suggest specific troubleshooting steps."},
        {"role": "user", "content": query},
    ])


@tool
def handle_billing_issue(query: str) -> str:
    """Handle billing queries: invoices, payments, refunds, pricing, billing address.

    Args:
        query: The customer's billing support query.
    """
    return traced_llm_call([
        {"role": "system", "content": "You are a billing support specialist. Help with invoices, payments, refunds, and pricing questions."},
        {"role": "user", "content": query},
    ])


@tool
def handle_general_inquiry(query: str) -> str:
    """Handle general inquiries: account info, feature requests, other questions.

    Args:
        query: The customer's general inquiry.
    """
    return traced_llm_call([
        {"role": "system", "content": "You are a general support agent. Help with account info, feature requests, and general inquiries."},
        {"role": "user", "content": query},
    ])


smolagents_model = get_smolagents_model()
agent = ToolCallingAgent(
    tools=[handle_technical_issue, handle_billing_issue, handle_general_inquiry],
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
    return "general"


@observe(name="router")
def route_and_handle(query: str, expected: str) -> dict:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    response = agent.run(query)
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
            with Timer("route+handle"):
                result = route_and_handle(query, expected)

        correct += int(result["correct"])
        label = "CORRECT" if result["correct"] else "WRONG"
        print(f"  Route: {result['route']} (expected {expected}) [{label}]")
        print_result("Response", result["response"])

    accuracy = correct / len(SUPPORT_QUERIES) * 100
    print(f"\n{'─' * 60}")
    print(f"  Routing accuracy: {correct}/{len(SUPPORT_QUERIES)} ({accuracy:.0f}%)")

    print_footer()
