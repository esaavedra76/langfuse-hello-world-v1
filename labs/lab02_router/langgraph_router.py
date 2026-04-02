"""Lab 02 - Router Pattern (LangGraph) — conditional-edge routing."""

import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

SUPPORT_QUERIES = [
    "I keep getting a 500 error when calling the /api/users endpoint. Started happening after your last update.",
    "Can I get a refund for the double charge on my last invoice? Order #12345.",
    "What new features are planned for Q3? I'd love to see better reporting tools.",
    "The webhook integration with Slack stopped working. No events are being delivered.",
    "How do I update my billing address? I recently moved offices.",
]
EXPECTED_ROUTES = ["technical", "billing", "general", "technical", "billing"]

FRAMEWORK, CATEGORIES = "langgraph", ["technical", "billing", "general"]


class RouterState(TypedDict):
    query: str
    route: str
    response: str


@observe(name="classify-route")
def classify_node(state: RouterState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": (
            "Classify the support query into exactly one category: "
            "technical, billing, or general. Reply with ONLY the category name."
        )},
        {"role": "user", "content": state["query"]},
    ])
    route = content.strip().lower()
    for cat in CATEGORIES:
        if cat in route:
            return {"route": cat}
    return {"route": "general"}


def route_decision(state: RouterState) -> str:
    return state["route"]


HANDLER_PROMPTS = {
    "technical": "You are a technical support specialist. Diagnose the issue and suggest specific troubleshooting steps.",
    "billing": "You are a billing support specialist. Help with invoices, payments, refunds, and pricing questions.",
    "general": "You are a general support agent. Help with account info, feature requests, and general inquiries.",
}


def _make_handler(category: str):
    @observe(name=f"handle-{category}")
    def _node(state: RouterState) -> dict:
        content = traced_llm_call([
            {"role": "system", "content": HANDLER_PROMPTS[category]},
            {"role": "user", "content": state["query"]},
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
    {"technical": "technical", "billing": "billing", "general": "general"},
)
for cat in CATEGORIES:
    graph.add_edge(cat, END)

router = graph.compile()


@observe(name="router")
def route_and_handle(query: str, expected: str) -> dict:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    result = router.invoke({"query": query, "route": "", "response": ""})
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
