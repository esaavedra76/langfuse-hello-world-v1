"""
Lab 07 - Planning Agent (LangGraph) [BAREBONE]

Three-node StateGraph: plan -> execute (loop) -> summarize.
The planner LLM generates a numbered plan with RESEARCH/COMPARE/SUMMARIZE
actions; the execute node dispatches each step via regex; the summarize
node synthesizes all results.

Self-contained script -- no imports from shared project modules.
Uses LangGraph StateGraph with raw Ollama HTTP calls and Langfuse tracing.
"""

import os, sys, re, time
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
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# -- Test data ----------------------------------------------------------------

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

# -- Inline prompts -----------------------------------------------------------

PLANNER_PROMPT = _load_prompt("lab07_planner", "You create step-by-step research plans. Given a goal, output a numbered plan (5-8 steps).\nEach step should be one of: RESEARCH(topic), COMPARE(item1, item2, dimension), or SUMMARIZE(topic, notes).\nFormat: 1. ACTION(args)")
EXECUTOR_PROMPT = _load_prompt("lab07_executor", "You are a research executor. Given a plan step and context from previous steps, use the available tools to execute it. Return a concise result.")
SYNTHESIZE_PROMPT = _load_prompt("lab07_summarizer", "Synthesize these research results into a clear, structured summary with bullet points.")

# -- Framework setup ----------------------------------------------------------

FRAMEWORK = "langgraph"

# -- Helpers ------------------------------------------------------------------


def call_llm(messages, max_tokens=2048, temperature=0.7):
    """Raw Ollama HTTP call."""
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
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": messages, "think": False, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }, timeout=300)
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


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# -- Tool implementations ----------------------------------------------------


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
        {"role": "system", "content": _load_prompt("lab07_compare", "Compare these two technologies on '{dimension}'. Be concise (2-3 sentences).").format(dimension=dimension)},
        {"role": "user", "content": f"Technology A: {item1_info}\n\nTechnology B: {item2_info}"},
    ])


WRITE_SUMMARY_PROMPT = _load_prompt("lab07_write_summary", "Write a clear, structured summary from these research notes. Use bullet points for key differences.")


def write_summary(topic: str, research_notes: str) -> str:
    """Write a structured summary from research notes using LLM."""
    return traced_llm_call([
        {"role": "system", "content": WRITE_SUMMARY_PROMPT},
        {"role": "user", "content": f"Topic: {topic}\n\nResearch notes:\n{research_notes}"},
    ])


# -- Graph state & nodes ------------------------------------------------------


class PlanState(TypedDict):
    goal: str
    plan: list
    current_step: int
    step_results: list
    summary: str


@observe(name="create-plan")
def plan_node(state: PlanState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": PLANNER_PROMPT},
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
        {"role": "system", "content": EXECUTOR_PROMPT},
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
        {"role": "system", "content": SYNTHESIZE_PROMPT},
        {"role": "user", "content": f"Goal: {state['goal']}\n\nResearch results:\n{notes}"},
    ])
    completion = len(state["step_results"]) / max(len(state["plan"]), 1)
    score_trace("plan-completion", completion,
                comment=f"{len(state['step_results'])}/{len(state['plan'])} steps completed")
    langfuse.update_current_span(output=content)
    return {"summary": content}


# -- Build graph --------------------------------------------------------------

graph = StateGraph(PlanState)
graph.add_node("plan", plan_node)
graph.add_node("execute", execute_node)
graph.add_node("summarize", summarize_node)
graph.add_edge(START, "plan")
graph.add_edge("plan", "execute")
graph.add_conditional_edges("execute", should_continue, {"execute": "execute", "summarize": "summarize"})
graph.add_edge("summarize", END)
planning_agent = graph.compile()

# -- Agent entry point --------------------------------------------------------


@observe(name="planning-agent", as_type="agent")
def execute_goal(goal: str) -> dict:
    langfuse.update_current_span(input=goal, metadata={"pattern": "planning", "framework": FRAMEWORK})
    result = planning_agent.invoke({
        "goal": goal, "plan": [], "current_step": 0, "step_results": [], "summary": "",
    })
    plan_text = "\n".join(result["plan"])
    langfuse.update_current_span(
        output=result["summary"],
        metadata={"steps_planned": len(result["plan"]), "steps_completed": len(result["step_results"])},
    )
    return {"plan": plan_text, "results": result["step_results"], "summary": result["summary"]}


# -- Main ---------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 07: Planning Agent (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, goal in enumerate(GOALS, 1):
        print(f"\n{'─' * 60}")
        print(f"  Goal {i}/{len(GOALS)}: {goal[:80]}...")

        with propagate_attributes(tags=["lab-07", "planning", FRAMEWORK, "barebone"]):
            result = execute_goal(goal)

        print(f"\n  [Plan]\n{result['plan']}")
        summary_display = result["summary"][:300] + ("..." if len(result["summary"]) > 300 else "")
        print(f"\n  [Summary] {summary_display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
