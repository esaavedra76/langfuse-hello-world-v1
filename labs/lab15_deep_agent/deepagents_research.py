"""
Lab 15 - Deep Agent (LangChain ``deepagents`` harness)

Bundled "Claude Code-style" agentic pattern in a single library: planning
(write_todos) + virtual filesystem (read_file/write_file/edit_file/ls/glob/grep)
+ subagent delegation (task tool). Built on LangGraph; the LLM and tool
calls are traced via Langfuse's LangChain CallbackHandler, while the outer
agent run is wrapped in an @observe span so the trace nests cleanly.

Why this pattern: replicates the recipe used by Deep Research / Manus /
Claude Code — a single harness that bundles planning, scratchpad memory,
and subagents so the main agent's context stays clean across long tasks.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (  # noqa: E402
    langfuse,
    observe,
    propagate_attributes,
    score_trace,
    get_langchain_chat_model,
    print_header,
    print_result,
    print_footer,
    Timer,
)
from langfuse.langchain import CallbackHandler  # noqa: E402
from deepagents import create_deep_agent  # noqa: E402
from prompt_loader import load_prompt, load_user_inputs  # noqa: E402

_data = load_user_inputs("lab15_deep_agent.json")
GOALS = _data["goals"]
RESEARCH_DATABASE = _data["research_database"]

FRAMEWORK = "deepagents"


# ── Tools ───────────────────────────────────────────────────────────────────

def research_topic(topic: str) -> str:
    """Look up reference information about a technology topic.

    Args:
        topic: The technology name to look up (e.g. "postgresql", "fastapi").

    Returns:
        A short factual summary, or a "not found" message.
    """
    t = topic.lower().strip()
    for key, info in RESEARCH_DATABASE.items():
        if key in t or t in key:
            return info
    return f"No information found for '{topic}'. Try a different spelling."


# ── Subagent ────────────────────────────────────────────────────────────────

CRITIC_SUBAGENT = {
    "name": "critic",
    "description": (
        "Use this subagent to critique a draft research report. Pass the full "
        "draft as the task description. Returns a short structured critique."
    ),
    "system_prompt": load_prompt("lab15_critic_subagent.txt"),
}


# ── Build the deep agent (compiled once at import) ──────────────────────────

agent = create_deep_agent(
    model=get_langchain_chat_model(),
    tools=[research_topic],
    system_prompt=load_prompt("lab15_main_agent.txt"),
    subagents=[CRITIC_SUBAGENT],
)


def _extract_text(msg) -> str:
    """LangChain message ``content`` may be a string or a list of content blocks."""
    c = getattr(msg, "content", "")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(
            p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"
        )
    return str(c)


@observe(name="deep-agent", as_type="agent")
def run_goal(goal: str) -> dict:
    """Invoke the deep agent on a single research goal.

    The Langfuse CallbackHandler captures every LLM call, tool call, and
    subagent invocation made by the LangGraph runtime. The outer @observe
    span is the parent — Langfuse stitches the callback-emitted spans
    underneath it automatically.
    """
    handler = CallbackHandler()
    langfuse.update_current_span(
        input=goal,
        metadata={"pattern": "deep-agent", "framework": FRAMEWORK},
    )

    result = agent.invoke(
        {"messages": [{"role": "user", "content": goal}]},
        config={"callbacks": [handler]},
    )

    final = _extract_text(result["messages"][-1])
    todos = result.get("todos") or []
    files = result.get("files") or {}

    completed = sum(1 for t in todos if (t.get("status") if isinstance(t, dict) else None) == "completed")
    completion = (completed / len(todos)) if todos else 0.0
    score_trace(
        "plan-completion",
        completion,
        comment=f"{completed}/{len(todos)} todos completed; {len(files)} files written",
    )

    langfuse.update_current_span(
        output=final,
        metadata={
            "todo_count": len(todos),
            "todos_completed": completed,
            "file_count": len(files),
            "file_names": list(files.keys()),
        },
    )
    return {"final": final, "todos": todos, "files": list(files.keys())}


if __name__ == "__main__":
    print_header(15, "Deep Agent (planning + virtual FS + subagents)", FRAMEWORK)
    for i, goal in enumerate(GOALS, 1):
        print(f"\n{'─' * 60}")
        print(f"  Goal {i}/{len(GOALS)}: {goal[:80]}...")
        with propagate_attributes(
            tags=["lab-15", "deep-agent", FRAMEWORK],
            metadata={"pattern": "deep-agent"},
        ):
            with Timer("deep-agent"):
                result = run_goal(goal)
        print_result("Final", result["final"])
        print(f"\n  [Todos]    {len(result['todos'])} entries")
        print(f"  [Files]    {result['files']}")
    print_footer()
