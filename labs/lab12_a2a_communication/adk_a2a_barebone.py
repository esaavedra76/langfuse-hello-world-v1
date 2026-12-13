"""
Lab 12 - A2A Agent Communication (Google ADK) [BAREBONE]

A2A protocol with specialist routing driven by a Google ADK LlmAgent
coordinator. Specialists run on the remote A2A server. Uses the shared provider settings.
"""

import asyncio
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()

from labs._a2a_protocol import A2AClient


def _load_prompt(name: str, default: str) -> str:
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            return langfuse.get_prompt(name).prompt
        except Exception:
            pass
    return default


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from labs._lab_common import MODEL, get_adk_model, get_provider, traced_llm_call

_PROVIDER = get_provider()

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.genai import types

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab12_a2a_communication.json")
with open(_data_path, encoding="utf-8") as f:
    _lab12_data = json.load(f)
AGENT_DEFS = _lab12_data["agents"]
QUERIES = _lab12_data["queries"]

FRAMEWORK = "google-adk"

SPECIALIST_PROMPT = _load_prompt("lab12_specialist", "You are a specialist agent.\nCapabilities: {capabilities}\nAnswer the assigned subtask concisely using your capabilities.")
SYNTHESIZE_PROMPT = _load_prompt("lab12_synthesize", "Synthesize specialist outputs into a single coherent answer.")
COORDINATOR_PROMPT = _load_prompt("lab12_coordinator", "You are a coordinator. Discover specialist agents, route sub-tasks to them, and synthesize results.")

a2a_client = A2AClient()
def register_specialists():
    a2a_client.clear_agents()
    for ad in AGENT_DEFS:
        capabilities = ", ".join(ad["capabilities"])
        a2a_client.register_agent(
            name=ad["name"],
            description=ad["description"],
            capabilities=ad["capabilities"],
            system_prompt=SPECIALIST_PROMPT.replace("{capabilities}", capabilities),
        )


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


def discover_agents() -> str:
    """Discover specialist agents in the A2A registry."""
    cards = a2a_client.list_agents()
    return "\n".join(f"- {c['name']}: {c['description']} ({', '.join(c['capabilities'])})" for c in cards)


def route_to_specialist(agent_name: str, subtask: str) -> str:
    """Route a subtask to a specialist agent.

    Args:
        agent_name: Specialist name.
        subtask: Subtask description.
    """
    try:
        result = a2a_client.send_task(agent_name, subtask, sender="coordinator")
        if result.get("state") == "completed" and result.get("artifacts"):
            return f"[{agent_name}]: {result['artifacts'][0]['content']}"
        if result.get("error"):
            return f"[{agent_name}] Error: {result['error']}"
        return f"[{agent_name}]: No output"
    except Exception as e:
        return f"Error routing to '{agent_name}': {e}"


def synthesize_results(original_query: str, specialist_outputs: str) -> str:
    """Combine specialist outputs into a final answer.

    Args:
        original_query: The original question.
        specialist_outputs: Combined specialist responses.
    """
    return traced_llm_call([
        {"role": "system", "content": SYNTHESIZE_PROMPT},
        {"role": "user", "content": f"Question: {original_query}\n\nResults:\n{specialist_outputs}"},
    ])


model = get_adk_model()
agent = LlmAgent(
    name="a2a_coordinator",
    model=model,
    instruction=COORDINATOR_PROMPT,
    tools=[discover_agents, route_to_specialist, synthesize_results],
)


def run_agent(agent, text, *, app):
    runner = InMemoryRunner(agent=agent, app_name=app)

    async def _run():
        session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
        content = types.Content(role="user", parts=[types.Part(text=text)])
        out = ""
        async for ev in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
            if ev.is_final_response() and ev.content and ev.content.parts:
                out = "".join(p.text for p in ev.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


@observe(name="a2a-coordinator", as_type="agent")
def run_a2a(qd: dict) -> dict:
    query = qd["query"]
    expected_agents = qd.get("expected_agents", [])
    expected_terms = qd.get("expected_answer_contains", [])

    langfuse.update_current_span(input=query, metadata={"pattern": "a2a-communication", "framework": FRAMEWORK})

    t0 = time.perf_counter()
    prompt = f"Discover agents, route sub-tasks, then synthesize.\n\nQuestion: {query}"
    answer = run_agent(agent, prompt, app="lab12-barebone")
    elapsed = time.perf_counter() - t0

    agents_used = [ea for ea in expected_agents if ea.lower() in answer.lower()]
    routing_acc = (len(agents_used) / len(expected_agents)) if expected_agents else 1.0
    score_trace("routing-accuracy", routing_acc)
    score_trace("task-completion", 1.0)
    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN")

    langfuse.update_current_span(output=answer, metadata={"agents_used": agents_used, "elapsed_s": round(elapsed, 2)})
    return {"answer": answer, "routing_accuracy": routing_acc, "agents_used": agents_used,
            "task_completion": 1.0, "grounded": grounded}


if __name__ == "__main__":
    register_specialists()
    print("=" * 70)
    print("  Lab 12: A2A Agent Communication (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)
    print(f"\n  Registered agents: {[c['name'] for c in a2a_client.list_agents()]}")

    for i, qd in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}  Q{i}: {qd['query']}")
        with propagate_attributes(tags=["lab-12", "a2a", FRAMEWORK, "barebone"]):
            r = run_a2a(qd)
        print(f"  Agents used: {r['agents_used']} | Routing: {r['routing_accuracy']:.2f}")
        print(f"  [Answer] {r['answer'][:300]}")

    langfuse.flush()
    print("=" * 70)
