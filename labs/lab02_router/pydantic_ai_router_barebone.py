"""
Lab 02 - Router Pattern (Pydantic AI) [BAREBONE]

Customer support ticket routing: classify incoming queries and route
to specialised handlers (technical, billing, general).

Self-contained script -- no imports from project shared modules.
"""

import os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()
# ── Prompt loading (supports PROMPT_SOURCE=langfuse) ─────────────────────

def _load_prompt(name: str, default: str) -> str:
    """Load prompt from Langfuse if PROMPT_SOURCE=langfuse, else use default."""
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            prompt = langfuse.get_prompt(name)
            return prompt.prompt
        except Exception:
            pass
    return default


_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

from pydantic_ai import Agent, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

# ---------------------------------------------------------------------------
# Inline prompts
# ---------------------------------------------------------------------------
ROUTER_PROMPT = _load_prompt("lab02_router_classify", "You are a support ticket router. Classify the query into exactly one category: technical, billing, or general. Reply with ONLY the category name, nothing else.")
TECHNICAL_PROMPT = _load_prompt("lab02_handle_technical", "You are a technical support specialist. Diagnose the issue and suggest specific troubleshooting steps.")
BILLING_PROMPT = _load_prompt("lab02_handle_billing", "You are a billing support specialist. Help with invoices, payments, refunds, and pricing questions.")
GENERAL_PROMPT = _load_prompt("lab02_handle_general", "You are a general support agent. Help with account info, feature requests, and general inquiries.")

# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Model & Agents
# ---------------------------------------------------------------------------
model = OpenAIChatModel(MODEL, provider=OllamaProvider(base_url=f"{OLLAMA_BASE.rstrip('/')}/v1"))
settings = ModelSettings(max_tokens=2048, temperature=0.7)

router_agent = Agent(model, system_prompt=ROUTER_PROMPT)
technical_agent = Agent(model, system_prompt=TECHNICAL_PROMPT)
billing_agent = Agent(model, system_prompt=BILLING_PROMPT)
general_agent = Agent(model, system_prompt=GENERAL_PROMPT)

handlers = {
    "technical": technical_agent,
    "billing": billing_agent,
    "general": general_agent,
}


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
# Core logic
# ---------------------------------------------------------------------------
@observe(name="router", as_type="chain")
def route_and_handle(query: str, expected: str) -> dict:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    # Classify
    t0 = time.perf_counter()
    route_result = router_agent.run_sync(query, model_settings=settings)
    classify_time = time.perf_counter() - t0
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
    t0 = time.perf_counter()
    response = handler.run_sync(query, model_settings=settings)
    handle_time = time.perf_counter() - t0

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
        metadata={
            "route": route,
            "correct": is_correct,
            "classify_seconds": round(classify_time, 2),
            "handle_seconds": round(handle_time, 2),
        },
    )
    return {"route": route, "response": response.output, "correct": is_correct}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"\n{'=' * 60}")
    print(f"  Lab 02 - Router Pattern ({FRAMEWORK}) [BAREBONE]")
    print(f"{'=' * 60}")

    correct = 0
    for i, (query, expected) in enumerate(zip(SUPPORT_QUERIES, EXPECTED_ROUTES), 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(SUPPORT_QUERIES)}")
        print(f"  Input: {query[:80]}...")

        with propagate_attributes(
            tags=["lab-02", "router", FRAMEWORK, "barebone"],
            metadata={"pattern": "router"},
        ):
            result = route_and_handle(query, expected)

        correct += int(result["correct"])
        label = "CORRECT" if result["correct"] else "WRONG"
        print(f"  Route: {result['route']} (expected {expected}) [{label}]")
        print(f"  Response: {result['response'][:120]}...")

    accuracy = correct / len(SUPPORT_QUERIES) * 100
    print(f"\n{'─' * 60}")
    print(f"  Routing accuracy: {correct}/{len(SUPPORT_QUERIES)} ({accuracy:.0f}%)")

    langfuse.flush()
    print(f"\n{'=' * 60}")
    print("  Done -- traces flushed to Langfuse")
    print(f"{'=' * 60}\n")
