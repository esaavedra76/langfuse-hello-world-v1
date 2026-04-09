"""
Lab 07 - Planning Agent (smolagents) [BAREBONE]

smolagents' ToolCallingAgent handles the plan-then-execute loop natively
when given explicit planning instructions in the system prompt. The agent
plans steps and executes them using research_topic, compare_items, and
write_summary tools.

Self-contained script -- no imports from shared project modules.
Uses smolagents with Langfuse tracing.
"""

import os, sys, time, re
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

SMOLAGENTS_PLANNING_PROMPT = _load_prompt("lab07_planning_smolagents", "You are a planning research agent. Follow this two-phase approach:\n\nPHASE 1 - PLAN: First, create a numbered step-by-step plan (5-8 steps) for the research goal. Print the plan.\n\nPHASE 2 - EXECUTE: Then execute each step in order using the available tools:\n  - research_topic(topic) to look up technology information\n  - compare_items(info1, info2, dimension) to compare technologies\n  - write_summary(topic, notes) to create a final summary\n\nAlways finish with a write_summary call to produce the final output.")
SUMMARY_PROMPT = _load_prompt("lab07_write_summary", "Write a clear, structured summary from these research notes. Use bullet points for key differences.")

# -- Framework setup ----------------------------------------------------------

FRAMEWORK = "smolagents"

sm_model = OpenAIServerModel(model_id=MODEL, api_base=f"{OLLAMA_BASE}/v1", api_key="ollama")

# -- Helpers ------------------------------------------------------------------


def call_llm(messages, max_tokens=2048, temperature=0.7):
    """Raw Ollama HTTP call for sub-LLM calls inside tools."""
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


# -- Tools --------------------------------------------------------------------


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
        {"role": "system", "content": _load_prompt("lab07_compare", "Compare these two technologies on '{dimension}'. Be concise (2-3 sentences).").format(dimension=dimension)},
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
        {"role": "system", "content": SUMMARY_PROMPT},
        {"role": "user", "content": f"Topic: {topic}\n\nResearch notes:\n{research_notes}"},
    ])


# -- Agent --------------------------------------------------------------------

agent = ToolCallingAgent(
    tools=[research_topic, compare_items, write_summary],
    model=sm_model,
    max_steps=12,
    system_prompt=SMOLAGENTS_PLANNING_PROMPT,
)


# -- Tool-call extractor ------------------------------------------------------


def _get_tools_used(agent_obj) -> list[str]:
    """Inspect the agent's step log to find which tools were called."""
    names = []
    for step in agent_obj.memory.steps:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                names.append(tc.name)
    return names


# -- Agent entry point --------------------------------------------------------


@observe(name="planning-agent", as_type="agent")
def execute_goal(goal: str) -> dict:
    langfuse.update_current_span(
        input=goal,
        metadata={"pattern": "planning", "framework": FRAMEWORK},
    )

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
    for step in agent.memory.steps:
        if hasattr(step, "model_output") and step.model_output:
            plan_text = str(step.model_output)
            break

    langfuse.update_current_span(
        output=str(result),
        metadata={"tools_called": tools_used, "step_count": step_count,
                  "elapsed_s": round(elapsed, 2), "plan": plan_text[:500]},
    )
    return {"plan": plan_text, "results": tools_used, "final": str(result)}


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

        print(f"\n  [Plan]\n{result['plan'][:500]}")
        final_display = result["final"][:300] + ("..." if len(result["final"]) > 300 else "")
        print(f"\n  [Final] {final_display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
