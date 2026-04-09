"""
Lab 02 - Router Pattern (smolagents) [BAREBONE]

Customer support ticket routing: the ToolCallingAgent picks the right
handler tool based on the query, which effectively implements routing.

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

import requests
from smolagents import ToolCallingAgent, OpenAIServerModel, tool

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

FRAMEWORK = "smolagents"
ROUTE_MAP = {
    "handle_technical_issue": "technical",
    "handle_billing_issue": "billing",
    "handle_general_inquiry": "general",
}


# ---------------------------------------------------------------------------
# Raw LLM call via Ollama REST API (used inside tools)
# ---------------------------------------------------------------------------
def call_llm(messages, max_tokens=2048, temperature=0.7):
    if _PROVIDER == "gcp":
        api_key = os.environ["GEMINI_API_KEY"]
        contents, sys_parts = [], []
        for msg in messages:
            if msg["role"] == "system":
                sys_parts.append({"text": msg["content"] if isinstance(msg["content"], str) else str(msg["content"])})
                continue
            parts = []
            c = msg.get("content", "")
            if isinstance(c, str):
                parts.append({"text": c})
            elif isinstance(c, list):
                for part in c:
                    if part.get("type") == "text":
                        parts.append({"text": part["text"]})
            for img in msg.get("images", []):
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": img}})
            if parts:
                contents.append({"role": "model" if msg["role"] == "assistant" else "user", "parts": parts})
        body = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}}
        if sys_parts:
            body["systemInstruction"] = {"parts": sys_parts}
        resp = requests.post(
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/{MODEL}:generateContent?key={api_key}",
            json=body, headers={"Content-Type": "application/json"}, timeout=300,
        )
        resp.raise_for_status()
        return "".join(p.get("text", "") for p in resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", []))
    # Default: Ollama native API
    resp = requests.post(
        f"{OLLAMA_BASE}/api/chat",
        json={
            "model": MODEL,
            "messages": messages,
            "think": False,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": temperature},
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    """Langfuse-traced LLM call -- logs input, output, model, and token usage."""
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
        metadata={"provider": _PROVIDER},
    )
    content = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content)
    return content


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
# Handler tools (agent picks the right one = routing)
# ---------------------------------------------------------------------------
@tool
def handle_technical_issue(query: str) -> str:
    """Handle technical support queries: software bugs, API errors, integration failures, webhook issues, server errors.

    Args:
        query: The customer's technical support query.
    """
    return traced_llm_call([
        {"role": "system", "content": TECHNICAL_PROMPT},
        {"role": "user", "content": query},
    ])


@tool
def handle_billing_issue(query: str) -> str:
    """Handle billing queries: invoices, payments, refunds, pricing, billing address changes, charges.

    Args:
        query: The customer's billing support query.
    """
    return traced_llm_call([
        {"role": "system", "content": BILLING_PROMPT},
        {"role": "user", "content": query},
    ])


@tool
def handle_general_inquiry(query: str) -> str:
    """Handle general inquiries: account info, feature requests, roadmap questions, other non-technical non-billing topics.

    Args:
        query: The customer's general inquiry.
    """
    return traced_llm_call([
        {"role": "system", "content": GENERAL_PROMPT},
        {"role": "user", "content": query},
    ])


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
sm_model = OpenAIServerModel(
    model_id=MODEL,
    api_base=f"{OLLAMA_BASE}/v1",
    api_key="ollama",
)

agent = ToolCallingAgent(
    tools=[handle_technical_issue, handle_billing_issue, handle_general_inquiry],
    model=sm_model,
    max_steps=3,
)


# ---------------------------------------------------------------------------
# Route detection from step log
# ---------------------------------------------------------------------------
def _detect_route(agent_obj) -> str:
    """Inspect the agent's step log to find which tool was called."""
    for step in reversed(agent_obj.memory.steps):
        if hasattr(step, "tool_calls") and step.tool_calls:
            tool_name = step.tool_calls[0].name
            if tool_name in ROUTE_MAP:
                return ROUTE_MAP[tool_name]
    return "general"


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------
@observe(name="router", as_type="chain")
def route_and_handle(query: str, expected: str) -> dict:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    t0 = time.perf_counter()
    response = agent.run(query)
    elapsed = time.perf_counter() - t0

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
        metadata={"route": route, "correct": is_correct, "elapsed_seconds": round(elapsed, 2)},
    )
    return {"route": route, "response": str(response), "correct": is_correct}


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
