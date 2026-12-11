"""
Lab 07 - Planning Agent (Google ADK)

Project task planner using the Planning agentic pattern.
ADK's ``LlmAgent`` handles the plan-then-execute loop natively when given
explicit planning instructions in the system prompt.
"""

import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_adk_model, run_adk_agent_sync, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from google.adk.agents import LlmAgent
from prompt_loader import load_prompt, load_user_inputs

_lab07_data = load_user_inputs("lab07_planning.json")
GOALS = _lab07_data["goals"]
RESEARCH_DATABASE = _lab07_data["research_database"]

FRAMEWORK = "google-adk"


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


def compare_items(item1_info: str, item2_info: str, dimension: str) -> str:
    """Compare two technologies on a specific dimension using an LLM.

    Args:
        item1_info: Description of the first technology.
        item2_info: Description of the second technology.
        dimension: The dimension to compare on (e.g. 'performance').

    Returns:
        A concise comparison of the two technologies.
    """
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab07_compare.txt").format(dimension=dimension)},
        {"role": "user", "content": f"Technology A: {item1_info}\n\nTechnology B: {item2_info}"},
    ])


def write_summary(topic: str, research_notes: str) -> str:
    """Write a structured summary from research notes using an LLM.

    Args:
        topic: The overall topic being summarized.
        research_notes: Collected research notes to synthesize.

    Returns:
        A clear, structured summary with bullet points.
    """
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab07_write_summary.txt")},
        {"role": "user", "content": f"Topic: {topic}\n\nResearch notes:\n{research_notes}"},
    ])


model = get_adk_model()
agent = LlmAgent(
    name="planning_agent",
    model=model,
    instruction=load_prompt("lab07_planning_smolagents.txt"),
    tools=[research_topic, compare_items, write_summary],
)


@observe(name="planning-agent", as_type="agent")
def execute_goal(goal: str) -> dict:
    langfuse.update_current_span(input=goal, metadata={"pattern": "planning", "framework": FRAMEWORK})

    result = run_adk_agent_sync(agent, goal, app_name="lab07-planning")

    score_trace("plan-completion", 1.0 if result else 0.0, comment="Agent produced final plan output")

    langfuse.update_current_span(output=result, metadata={"pattern": "planning"})
    return {"plan": result[:500], "final": result}


if __name__ == "__main__":
    print_header(7, "Planning Agent", FRAMEWORK)
    for i, goal in enumerate(GOALS, 1):
        print(f"\n{'─' * 60}")
        print(f"  Goal {i}/{len(GOALS)}: {goal[:80]}...")
        with propagate_attributes(tags=["lab-07", "planning", FRAMEWORK], metadata={"pattern": "planning"}):
            with Timer("planning-agent"):
                result = execute_goal(goal)
        print_result("Final", result["final"])
    print_footer()
