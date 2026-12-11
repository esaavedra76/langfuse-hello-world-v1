"""
Lab 02 - Router Pattern (Google ADK) [BAREBONE]

Self-contained router demo using Google ADK LlmAgent + LiteLlm.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()


def _load_prompt(name: str, default: str) -> str:
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            return langfuse.get_prompt(name).prompt
        except Exception:
            pass
    return default


_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

DATA = json.loads((Path(__file__).resolve().parents[2] / "synthetic_data" / "user_inputs" / "lab02_support_queries.json").read_text(encoding="utf-8"))
SUPPORT_QUERIES = DATA["queries"]
EXPECTED_ROUTES = DATA["expected_routes"]

FRAMEWORK = "google-adk"
CATEGORIES = ["technical", "billing", "general"]

ROUTER_PROMPT = _load_prompt("lab02_router_classify", "Classify the customer query into exactly one of: technical, billing, general. Reply with only that word.")
TECH_PROMPT = _load_prompt("lab02_handle_technical", "You are a technical support agent. Answer the user's technical problem.")
BILL_PROMPT = _load_prompt("lab02_handle_billing", "You are a billing support agent. Answer the user's billing question.")
GEN_PROMPT = _load_prompt("lab02_handle_general", "You are a general support agent. Answer politely.")

model = LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA_BASE)
router_agent = LlmAgent(name="router", model=model, instruction=ROUTER_PROMPT)
handlers = {
    "technical": LlmAgent(name="handle_technical", model=model, instruction=TECH_PROMPT),
    "billing": LlmAgent(name="handle_billing", model=model, instruction=BILL_PROMPT),
    "general": LlmAgent(name="handle_general", model=model, instruction=GEN_PROMPT),
}


def run_agent(agent, text: str, *, app: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name=app)

    async def _run():
        session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
        content = types.Content(role="user", parts=[types.Part(text=text)])
        out = ""
        async for event in runner.run_async(
            user_id="lab-user", session_id=session.id, new_message=content,
        ):
            if event.is_final_response() and event.content and event.content.parts:
                out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


@observe(name="router", as_type="chain")
def route_and_handle(query: str, expected: str) -> dict:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    route_raw = run_agent(router_agent, query, app="lab02-router")
    route = route_raw.strip().lower()
    for cat in CATEGORIES:
        if cat in route:
            route = cat
            break
    else:
        route = "general"

    handler = handlers.get(route, handlers["general"])
    response = run_agent(handler, query, app=f"lab02-handle-{route}")

    is_correct = route == expected
    score_trace("routing-accuracy", is_correct, data_type="BOOLEAN",
                comment=f"Routed to '{route}', expected '{expected}'")

    langfuse.update_current_span(output=response, metadata={"route": route, "correct": is_correct})
    return {"route": route, "response": response, "correct": is_correct}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 02: Router (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    correct = 0
    for i, (query, expected) in enumerate(zip(SUPPORT_QUERIES, EXPECTED_ROUTES), 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(SUPPORT_QUERIES)}")
        with propagate_attributes(tags=["lab-02", "router", FRAMEWORK, "barebone"]):
            result = route_and_handle(query, expected)
        correct += int(result["correct"])
        print(f"  Route: {result['route']} (expected {expected}) [{'CORRECT' if result['correct'] else 'WRONG'}]")
        print(f"  [response] {result['response'][:300]}")

    langfuse.flush()
    print(f"\n  Routing accuracy: {correct}/{len(SUPPORT_QUERIES)}")
    print("=" * 70)
