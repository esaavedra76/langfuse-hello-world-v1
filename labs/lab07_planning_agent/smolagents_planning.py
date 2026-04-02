"""
Lab 07 - Planning Agent (smolagents)

Project task planner using the Planning agentic pattern.
smolagents' ToolCallingAgent handles the plan-then-execute loop
natively when given explicit planning instructions in the system prompt.
"""

import sys, os, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, get_smolagents_model,
    traced_llm_call, score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool

GOALS = [
    "Research and summarize the key differences between three database technologies: PostgreSQL, MongoDB, and Redis.",
    "Create a comparison of Python web frameworks: FastAPI, Django, and Flask, covering performance, ease of use, and ecosystem.",
]

RESEARCH_DATABASE = {
    "postgresql": "PostgreSQL is an advanced open-source relational database. ACID compliant, supports JSON, full-text search, and complex queries. Best for structured data, complex joins, and transactions.",
    "mongodb": "MongoDB is a document-oriented NoSQL database. Schema-flexible, horizontally scalable, uses BSON format. Best for unstructured data, rapid prototyping, and real-time analytics.",
    "redis": "Redis is an in-memory key-value store. Sub-millisecond latency, supports data structures (lists, sets, hashes). Best for caching, session storage, and real-time leaderboards.",
    "fastapi": "FastAPI is a modern Python web framework. Async-native, automatic OpenAPI docs, type-safe with Pydantic. High performance, great for APIs.",
    "django": "Django is a batteries-included Python web framework. ORM, admin panel, auth, migrations built-in. Best for full-featured web applications.",
    "flask": "Flask is a lightweight Python micro-framework. Minimal core, extensible with plugins. Best for small apps, microservices, and learning.",
}

FRAMEWORK = "smolagents"


@tool
def research_topic(topic: str) -> str:
    """Look up information about a technology topic from the research database.

    Args:
        topic: The technology name to research (e.g. 'postgresql', 'fastapi').

    Returns:
        Information about the technology or a not-found message.
    """
    topic_lower = topic.lower().strip()
    for key, info in RESEARCH_DATABASE.items():
        if key in topic_lower or topic_lower in key:
            return info
    return f"No information found for '{topic}'."


@tool
def compare_items(item1_info: str, item2_info: str, dimension: str) -> str:
    """Compare two technologies on a specific dimension using an LLM.

    Args:
        item1_info: Description of the first technology.
        item2_info: Description of the second technology.
        dimension: The dimension to compare on (e.g. 'performance', 'ease of use').

    Returns:
        A concise comparison of the two technologies.
    """
    return traced_llm_call([
        {"role": "system", "content": f"Compare these two technologies on '{dimension}'. Be concise (2-3 sentences)."},
        {"role": "user", "content": f"Technology A: {item1_info}\n\nTechnology B: {item2_info}"},
    ])


@tool
def write_summary(topic: str, research_notes: str) -> str:
    """Write a structured summary from research notes using an LLM.

    Args:
        topic: The overall topic being summarized.
        research_notes: Collected research notes to synthesize.

    Returns:
        A clear, structured summary with bullet points.
    """
    return traced_llm_call([
        {"role": "system", "content": "Write a clear, structured summary from these research notes. Use bullet points for key differences."},
        {"role": "user", "content": f"Topic: {topic}\n\nResearch notes:\n{research_notes}"},
    ])


smolagents_model = get_smolagents_model()
agent = ToolCallingAgent(
    tools=[research_topic, compare_items, write_summary],
    model=smolagents_model,
    max_steps=12,
    system_prompt=(
        "You are a planning research agent. Follow this two-phase approach:\n\n"
        "PHASE 1 - PLAN: First, create a numbered step-by-step plan (5-8 steps) "
        "for the research goal. Print the plan.\n\n"
        "PHASE 2 - EXECUTE: Then execute each step in order using the available tools:\n"
        "  - research_topic(topic) to look up technology information\n"
        "  - compare_items(info1, info2, dimension) to compare technologies\n"
        "  - write_summary(topic, notes) to create a final summary\n\n"
        "Always finish with a write_summary call to produce the final output."
    ),
)


def _get_tools_used(agent_obj) -> list[str]:
    """Inspect the agent's step log to find which tools were called."""
    names = []
    for step in agent_obj.step_log:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                names.append(tc.name)
    return names


@observe(name="planning-agent")
def execute_goal(goal: str) -> dict:
    langfuse.update_current_span(input=goal, metadata={"pattern": "planning", "framework": FRAMEWORK})

    t0 = time.perf_counter()
    result = agent.run(goal)
    elapsed = time.perf_counter() - t0

    tools_used = _get_tools_used(agent)
    step_count = len(tools_used)

    for i, tool_name in enumerate(tools_used):
        score_trace(f"step-{i + 1}-complete", 1.0, comment=tool_name)
    score_trace("plan-completion", 1.0 if step_count > 0 else 0.0,
                comment=f"{step_count} tool steps completed")

    # Extract plan from agent's first reasoning step
    plan_text = ""
    for step in agent.step_log:
        if hasattr(step, "model_output") and step.model_output:
            plan_text = str(step.model_output)
            break

    langfuse.update_current_span(
        output=str(result),
        metadata={"tools_called": tools_used, "step_count": step_count,
                  "elapsed_s": round(elapsed, 2), "plan": plan_text[:500]},
    )
    return {"plan": plan_text, "results": tools_used, "final": str(result)}


if __name__ == "__main__":
    print_header(7, "Planning Agent", FRAMEWORK)
    for i, goal in enumerate(GOALS, 1):
        print(f"\n{'─' * 60}")
        print(f"  Goal {i}/{len(GOALS)}: {goal[:80]}...")
        with propagate_attributes(tags=["lab-07", "planning", FRAMEWORK], metadata={"pattern": "planning"}):
            with Timer("planning-agent"):
                result = execute_goal(goal)
        print_result("Plan", result["plan"])
        print_result("Final", result["final"])
    print_footer()
