"""
Lab 15 - Deep Agent (LangChain ``deepagents`` harness) [BAREBONE]

Self-contained version of the deep-agent lab — no imports from shared
project modules, inline prompts, inline knowledge base. The deepagents
library itself supplies the planning tool, virtual filesystem, and the
``task`` tool that spawns subagents; we only add one custom research tool
and one critic subagent.

Tracing: Langfuse's LangChain CallbackHandler captures every LLM call,
tool call, and subagent invocation. The outer @observe span is the parent.
"""

import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
from langfuse.langchain import CallbackHandler
from deepagents import create_deep_agent
from langchain_openai import ChatOpenAI

langfuse = get_client()


# ── Provider + model resolution (mirrors scripts/llm_client.py) ────────────

_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {
    "ollama": "OLLAMA_MODEL",
    "azure": "AZURE_MODEL",
    "gcp": "GEMINI_MODEL",
    "aws": "BEDROCK_MODEL",
}
MODEL = (
    os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "")
    or os.getenv("LLM_MODEL", "gemma4:e2b")
)


def _build_chat_model():
    """Return a LangChain BaseChatModel for the active provider."""
    if _PROVIDER == "ollama":
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return ChatOpenAI(
            model=MODEL,
            base_url=f"{base}/v1",
            api_key="ollama",
            temperature=0.7,
            max_tokens=2048,
        )
    if _PROVIDER == "azure":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_deployment=MODEL,
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview"),
            temperature=0.7,
            max_tokens=2048,
        )
    if _PROVIDER == "gcp":
        api_key = os.environ["GEMINI_API_KEY"]
        if api_key.startswith("AIza"):
            return ChatOpenAI(
                model=MODEL,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                api_key=api_key,
                temperature=0.7,
                max_tokens=2048,
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=MODEL,
            google_api_key=api_key,
            temperature=0.7,
            max_output_tokens=2048,
        )
    if _PROVIDER == "aws":
        from langchain_aws import ChatBedrockConverse

        return ChatBedrockConverse(
            model_id=MODEL,
            region_name=os.getenv("AWS_REGION", "us-east-1"),
            temperature=0.7,
            max_tokens=2048,
        )
    return ChatOpenAI(model=MODEL, temperature=0.7, max_tokens=2048)


# ── Inline test data ────────────────────────────────────────────────────────

GOALS = [
    "Compare three database technologies — PostgreSQL, MongoDB, and Redis — and recommend which one fits a real-time leaderboard service. Save the final report to final.md.",
    "Compare FastAPI, Django, and Flask for a small internal API that needs auto-generated OpenAPI docs and async support. Save the final report to final.md.",
]

RESEARCH_DATABASE = {
    "postgresql": "PostgreSQL is an advanced open-source relational database. ACID compliant, supports JSON, full-text search, and complex queries. Best for structured data, complex joins, and transactions.",
    "mongodb": "MongoDB is a document-oriented NoSQL database. Schema-flexible, horizontally scalable, uses BSON format. Best for unstructured data, rapid prototyping, and real-time analytics.",
    "redis": "Redis is an in-memory key-value store. Sub-millisecond latency, supports data structures (lists, sets, hashes, sorted sets). Best for caching, session storage, real-time leaderboards, and pub/sub.",
    "fastapi": "FastAPI is a modern Python web framework. Async-native, automatic OpenAPI docs, type-safe with Pydantic. High performance, great for APIs.",
    "django": "Django is a batteries-included Python web framework. ORM, admin panel, auth, migrations built-in. Sync-first; partial async in 4.x.",
    "flask": "Flask is a lightweight Python micro-framework. Minimal core, sync-first. No built-in OpenAPI; pluggable extensions.",
}


# ── Inline prompts ──────────────────────────────────────────────────────────

MAIN_AGENT_PROMPT = """You are a research assistant that produces structured technology reports.

Your workflow MUST be:
1. Call write_todos to outline 4-6 concrete steps before doing anything else.
2. Call research_topic(topic) for every entity named in the user's question.
3. Write a draft report to draft.md with write_file. The draft must include: a one-line problem statement, a comparison table or bullet list, and a recommendation with reasoning.
4. Delegate review to the "critic" subagent via the task tool. Pass the entire contents of draft.md as the subagent's task description.
5. Apply the critic's required edits and write the final version to final.md with write_file.
6. Reply to the user with: a 3-6 bullet executive summary, the path "final.md", and the names of the topics you researched.

Rules:
- Prefer many short tool calls over one long monologue.
- Do not invent facts not present in research_topic results.
- Mark each todo completed as you finish it."""

CRITIC_PROMPT = """You are a critic. You receive a draft research report and produce a short structured critique.

Output exactly these three sections, nothing else:

Strengths:
- (2 bullets)

Weaknesses:
- (2-3 bullets — be specific: missing entities, unclear comparisons, unsupported claims)

Required edits:
- (1-3 imperative sentences)

Do not rewrite the draft. Do not call any tools. Stay under 150 words."""


# ── Tool ────────────────────────────────────────────────────────────────────

def research_topic(topic: str) -> str:
    """Look up reference information about a technology topic."""
    t = topic.lower().strip()
    for key, info in RESEARCH_DATABASE.items():
        if key in t or t in key:
            return info
    return f"No information found for '{topic}'."


# ── Build agent ─────────────────────────────────────────────────────────────

CRITIC_SUBAGENT = {
    "name": "critic",
    "description": "Use this subagent to critique a draft research report. Pass the full draft as the task description.",
    "system_prompt": CRITIC_PROMPT,
}

agent = create_deep_agent(
    model=_build_chat_model(),
    tools=[research_topic],
    system_prompt=MAIN_AGENT_PROMPT,
    subagents=[CRITIC_SUBAGENT],
)

FRAMEWORK = "deepagents"


def _extract_text(msg) -> str:
    c = getattr(msg, "content", "")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(
            p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"
        )
    return str(c)


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(
        trace_id=langfuse.get_current_trace_id(),
        name=name,
        value=value,
        data_type=data_type,
    )
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


@observe(name="deep-agent", as_type="agent")
def run_goal(goal: str) -> dict:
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

    completed = sum(
        1 for t in todos if (t.get("status") if isinstance(t, dict) else None) == "completed"
    )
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
    print("=" * 70)
    print("  Lab 15: Deep Agent (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}  |  Provider: {_PROVIDER}")
    print("=" * 70)

    for i, goal in enumerate(GOALS, 1):
        print(f"\n{'─' * 60}")
        print(f"  Goal {i}/{len(GOALS)}: {goal[:80]}...")
        with propagate_attributes(tags=["lab-15", "deep-agent", FRAMEWORK, "barebone"]):
            result = run_goal(goal)

        summary = result["final"][:300] + ("..." if len(result["final"]) > 300 else "")
        print(f"\n  [Final] {summary}")
        print(f"\n  [Todos]    {len(result['todos'])} entries")
        print(f"  [Files]    {result['files']}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
