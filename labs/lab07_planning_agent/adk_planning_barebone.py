"""
Lab 07 - Planning Agent (Google ADK) [BAREBONE]

Plan-then-execute loop using Google ADK LlmAgent with plain-function tools.
Inline workflow with shared provider configuration.
"""

import asyncio
import os
import sys
import time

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


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from labs._lab_common import MODEL, get_adk_model, get_provider, traced_llm_call

_PROVIDER = get_provider()

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.genai import types

GOALS = [
    "Research and summarize the key differences between three database technologies: PostgreSQL, MongoDB, and Redis.",
    "Create a comparison of Python web frameworks: FastAPI, Django, and Flask, covering performance, ease of use, and ecosystem.",
]

RESEARCH_DATABASE = {
    "postgresql": "PostgreSQL is an advanced open-source relational database. ACID compliant, supports JSON and complex queries.",
    "mongodb": "MongoDB is a document-oriented NoSQL database. Schema-flexible, horizontally scalable, uses BSON.",
    "redis": "Redis is an in-memory key-value store. Sub-millisecond latency, supports lists/sets/hashes. Best for caching.",
    "fastapi": "FastAPI is a modern Python web framework. Async-native, automatic OpenAPI docs, type-safe with Pydantic.",
    "django": "Django is a batteries-included Python web framework. ORM, admin panel, auth, migrations built-in.",
    "flask": "Flask is a lightweight Python micro-framework. Minimal core, extensible with plugins.",
}

PLAN_PROMPT = _load_prompt("lab07_planning_smolagents", "You are a planning research agent. First produce a numbered plan (5-8 steps), then execute each step using the available tools: research_topic, compare_items, write_summary. Always end with write_summary.")
SUMMARY_PROMPT = _load_prompt("lab07_write_summary", "Write a clear, structured summary from these research notes. Use bullet points.")
COMPARE_PROMPT = _load_prompt("lab07_compare", "Compare these two technologies on '{dimension}'. Be concise (2-3 sentences).")

FRAMEWORK = "google-adk"


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


def research_topic(topic: str) -> str:
    """Look up information about a technology topic.

    Args:
        topic: The technology name to research.
    """
    topic_lower = topic.lower().strip()
    for key, info in RESEARCH_DATABASE.items():
        if key in topic_lower or topic_lower in key:
            return info
    return f"No information found for '{topic}'."


def compare_items(item1_info: str, item2_info: str, dimension: str) -> str:
    """Compare two technologies on a specific dimension.

    Args:
        item1_info: Description of the first technology.
        item2_info: Description of the second technology.
        dimension: The dimension to compare on.
    """
    return traced_llm_call([
        {"role": "system", "content": COMPARE_PROMPT.format(dimension=dimension)},
        {"role": "user", "content": f"Technology A: {item1_info}\n\nTechnology B: {item2_info}"},
    ])


def write_summary(topic: str, research_notes: str) -> str:
    """Write a structured summary from research notes.

    Args:
        topic: The topic being summarized.
        research_notes: Research notes to synthesize.
    """
    return traced_llm_call([
        {"role": "system", "content": SUMMARY_PROMPT},
        {"role": "user", "content": f"Topic: {topic}\n\nResearch notes:\n{research_notes}"},
    ])


model = get_adk_model()
agent = LlmAgent(
    name="planning_agent",
    model=model,
    instruction=PLAN_PROMPT,
    tools=[research_topic, compare_items, write_summary],
)


def run_agent(agent, text: str, *, app: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name=app)

    async def _run():
        session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
        content = types.Content(role="user", parts=[types.Part(text=text)])
        out = ""
        async for event in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
            if event.is_final_response() and event.content and event.content.parts:
                out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


@observe(name="planning-agent", as_type="agent")
def execute_goal(goal: str) -> dict:
    langfuse.update_current_span(input=goal, metadata={"pattern": "planning", "framework": FRAMEWORK})
    t0 = time.perf_counter()
    result = run_agent(agent, goal, app="lab07-barebone")
    elapsed = time.perf_counter() - t0
    score_trace("plan-completion", 1.0 if result else 0.0, comment="Agent produced final output")
    langfuse.update_current_span(output=result, metadata={"elapsed_s": round(elapsed, 2)})
    return {"final": result}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 07: Planning Agent (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)
    for i, goal in enumerate(GOALS, 1):
        print(f"\n{'─' * 60}  Goal {i}: {goal[:80]}...")
        with propagate_attributes(tags=["lab-07", "planning", FRAMEWORK, "barebone"]):
            result = execute_goal(goal)
        print(f"  [Final] {result['final'][:300]}")
    langfuse.flush()
    print("=" * 70)
