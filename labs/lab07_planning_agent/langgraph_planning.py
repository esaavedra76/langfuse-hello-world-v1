"""
Lab 07 - Planning Agent (LangGraph)

Project task planner using the Planning agentic pattern.
Three-node graph: plan -> execute (loop) -> summarize
"""

import sys, os, re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from prompt_loader import load_prompt, load_user_inputs

_lab07_data = load_user_inputs("lab07_planning.json")
GOALS = _lab07_data["goals"]
RESEARCH_DATABASE = _lab07_data["research_database"]

FRAMEWORK = "langgraph"


def research_topic(topic: str) -> str:
    """Look up information about a technology topic."""
    topic_lower = topic.lower().strip()
    for key, info in RESEARCH_DATABASE.items():
        if key in topic_lower or topic_lower in key:
            return info
    return f"No information found for '{topic}'."


def compare_items(item1_info: str, item2_info: str, dimension: str) -> str:
    """Compare two items on a specific dimension using LLM."""
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab07_compare.txt").format(dimension=dimension)},
        {"role": "user", "content": f"Technology A: {item1_info}\n\nTechnology B: {item2_info}"},
    ])


def write_summary(topic: str, research_notes: str) -> str:
    """Write a structured summary from research notes using LLM."""
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab07_write_summary.txt")},
        {"role": "user", "content": f"Topic: {topic}\n\nResearch notes:\n{research_notes}"},
    ])


class PlanState(TypedDict):
    goal: str
    plan: list
    current_step: int
    step_results: list
    summary: str


@observe(name="create-plan")
def plan_node(state: PlanState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": load_prompt("lab07_planner_langgraph.txt")},
        {"role": "user", "content": state["goal"]},
    ])
    steps = [s.strip() for s in content.split("\n") if s.strip() and s.strip()[0].isdigit()]
    langfuse.update_current_span(output=content, metadata={"step_count": len(steps)})
    return {"plan": steps, "current_step": 0, "step_results": []}


@observe(name="execute-step")
def execute_node(state: PlanState) -> dict:
    idx = state["current_step"]
    step = state["plan"][idx]
    langfuse.update_current_span(input=step, metadata={"step_index": idx})
    result = _dispatch_step(step, state)
    score_trace(f"step-{idx + 1}-complete", 1.0, comment=step)
    langfuse.update_current_span(output=result)
    return {"current_step": idx + 1, "step_results": state["step_results"] + [result]}


def _dispatch_step(step: str, state: PlanState) -> str:
    """Parse a plan step and dispatch to the appropriate tool."""
    m = re.search(r"RESEARCH\(([^)]+)\)", step, re.IGNORECASE)
    if m:
        return research_topic(m.group(1).strip().strip("'\""))

    m = re.search(r"COMPARE\(([^,]+),\s*([^,]+),\s*([^)]+)\)", step, re.IGNORECASE)
    if m:
        info1 = research_topic(m.group(1).strip().strip("'\""))
        info2 = research_topic(m.group(2).strip().strip("'\""))
        return compare_items(info1, info2, m.group(3).strip().strip("'\""))

    m = re.search(r"SUMMARIZE?\(([^)]+)\)", step, re.IGNORECASE)
    if m:
        notes = "\n".join(state["step_results"][-5:])
        return write_summary(m.group(1).strip().strip("'\""), notes)

    # Fallback: let LLM execute the step
    context = "\n".join(state["step_results"][-3:]) if state["step_results"] else "(none)"
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab07_execute_step_fallback.txt")},
        {"role": "user", "content": f"Goal: {state['goal']}\nStep: {step}\nPrevious results:\n{context}"},
    ])


@observe(name="should_continue")
def should_continue(state: PlanState) -> str:
    result = "summarize" if state["current_step"] >= len(state["plan"]) else "execute"
    langfuse.update_current_span(
        output=result,
        metadata={"current_step": state["current_step"], "total_steps": len(state["plan"])},
    )
    return result


@observe(name="summarize-results")
def summarize_node(state: PlanState) -> dict:
    notes = "\n\n".join(f"Step {i + 1}: {r}" for i, r in enumerate(state["step_results"]))
    content = traced_llm_call([
        {"role": "system", "content": load_prompt("lab07_summarizer.txt")},
        {"role": "user", "content": f"Goal: {state['goal']}\n\nResearch results:\n{notes}"},
    ])
    completion = len(state["step_results"]) / max(len(state["plan"]), 1)
    score_trace("plan-completion", completion,
                comment=f"{len(state['step_results'])}/{len(state['plan'])} steps completed")
    langfuse.update_current_span(output=content)
    return {"summary": content}


graph = StateGraph(PlanState)
graph.add_node("plan", plan_node)
graph.add_node("execute", execute_node)
graph.add_node("summarize", summarize_node)
graph.add_edge(START, "plan")
graph.add_edge("plan", "execute")
graph.add_conditional_edges("execute", should_continue, {"execute": "execute", "summarize": "summarize"})
graph.add_edge("summarize", END)
planner = graph.compile()


@observe(name="planning-agent", as_type="agent")
def execute_goal(goal: str) -> dict:
    langfuse.update_current_span(input=goal, metadata={"pattern": "planning", "framework": FRAMEWORK})
    result = planner.invoke({
        "goal": goal, "plan": [], "current_step": 0, "step_results": [], "summary": "",
    })
    plan_text = "\n".join(result["plan"])
    langfuse.update_current_span(
        output=result["summary"],
        metadata={"steps_planned": len(result["plan"]), "steps_completed": len(result["step_results"])},
    )
    return {"plan": plan_text, "results": result["step_results"], "summary": result["summary"]}


if __name__ == "__main__":
    print_header(7, "Planning Agent", FRAMEWORK)
    for i, goal in enumerate(GOALS, 1):
        print(f"\n{'─' * 60}")
        print(f"  Goal {i}/{len(GOALS)}: {goal[:80]}...")
        with propagate_attributes(tags=["lab-07", "planning", FRAMEWORK], metadata={"pattern": "planning"}):
            with Timer("planning-agent"):
                result = execute_goal(goal)
        print_result("Plan", result["plan"])
        print_result("Final", result.get("summary", ""))
    print_footer()
