"""
Lab 07 - Planning Agent (Pydantic AI)

Project task planner using the Planning agentic pattern.
Given a high-level goal, a planner agent creates a step-by-step plan,
then an executor agent carries out each step using available tools.

Two-phase approach:
  1. Plan phase  - LLM generates a numbered research plan
  2. Execute phase - each step is executed in order, tracking completion
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_pydantic_model, pydantic_model_settings, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from pydantic_ai import Agent

# ── Test data ────────────────────────────────────────────────────────────────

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

FRAMEWORK = "pydantic-ai"

# ── Agents ───────────────────────────────────────────────────────────────────

model = get_pydantic_model()
settings = pydantic_model_settings()

planner = Agent(
    model,
    system_prompt=(
        "You create step-by-step research plans. Given a goal, output a numbered plan (5-8 steps).\n"
        "Each step should be one of: RESEARCH(topic), COMPARE(item1, item2, dimension), or SUMMARIZE(topic, notes).\n"
        "Format: 1. ACTION(args)\n2. ACTION(args)\n..."
    ),
)

executor = Agent(
    model,
    system_prompt=(
        "You are a research executor. Given a plan step and context from previous steps, "
        "use the available tools to execute it. Return a concise result."
    ),
)


@executor.tool_plain
def research_topic(topic: str) -> str:
    """Look up information about a technology topic."""
    topic_lower = topic.lower().strip()
    for key, info in RESEARCH_DATABASE.items():
        if key in topic_lower or topic_lower in key:
            return info
    return f"No information found for '{topic}'."


@executor.tool_plain
def compare_items(item1_info: str, item2_info: str, dimension: str) -> str:
    """Compare two items on a specific dimension using LLM."""
    return traced_llm_call([
        {"role": "system", "content": f"Compare these two technologies on '{dimension}'. Be concise (2-3 sentences)."},
        {"role": "user", "content": f"Technology A: {item1_info}\n\nTechnology B: {item2_info}"},
    ])


@executor.tool_plain
def write_summary(topic: str, research_notes: str) -> str:
    """Write a structured summary from research notes using LLM."""
    return traced_llm_call([
        {"role": "system", "content": "Write a clear, structured summary from these research notes. Use bullet points for key differences."},
        {"role": "user", "content": f"Topic: {topic}\n\nResearch notes:\n{research_notes}"},
    ])


# ── Planning agent ───────────────────────────────────────────────────────────

@observe(name="planning-agent")
def execute_goal(goal: str) -> dict:
    langfuse.update_current_span(
        input=goal,
        metadata={"pattern": "planning", "framework": FRAMEWORK},
    )

    # Phase 1: Plan
    plan_result = planner.run_sync(goal, model_settings=settings)
    plan = plan_result.output
    langfuse.update_current_span(metadata={"plan": plan})

    # Phase 2: Execute each step
    steps = [s.strip() for s in plan.split("\n") if s.strip() and s.strip()[0].isdigit()]
    results = []
    completed = 0
    for i, step in enumerate(steps):
        context = "\n".join(results[-3:]) if results else "(none)"
        step_result = executor.run_sync(
            f"Goal: {goal}\nPlan step: {step}\nPrevious results:\n{context}",
            model_settings=settings,
        )
        results.append(f"Step {i + 1}: {step_result.output}")
        completed += 1
        score_trace(f"step-{i + 1}-complete", 1.0, comment=step)

    # Score plan execution
    completion = completed / max(len(steps), 1)
    score_trace("plan-completion", completion, comment=f"{completed}/{len(steps)} steps completed")

    final = results[-1] if results else "No results"
    langfuse.update_current_span(
        output=final,
        metadata={"steps_planned": len(steps), "steps_completed": completed},
    )
    return {"plan": plan, "results": results, "final": final}


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print_header(7, "Planning Agent", FRAMEWORK)

    for i, goal in enumerate(GOALS, 1):
        print(f"\n{'─' * 60}")
        print(f"  Goal {i}/{len(GOALS)}: {goal[:80]}...")

        with propagate_attributes(
            tags=["lab-07", "planning", FRAMEWORK],
            metadata={"pattern": "planning"},
        ):
            with Timer("planning-agent"):
                result = execute_goal(goal)

        print_result("Plan", result["plan"])
        print_result("Final", result["final"])

    print_footer()
