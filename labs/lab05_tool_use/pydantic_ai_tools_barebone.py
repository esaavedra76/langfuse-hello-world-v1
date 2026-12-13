"""
Lab 05 - Tool-Use Agent (Pydantic AI) [BAREBONE]

Research assistant that connects to an MCP server exposing three tools:
calculator, knowledge_lookup, and text_analyzer. The agent decides which
tools to call to answer each query.

Inline workflow with shared provider configuration.
Uses Pydantic AI's native MCP support with MCPToolset.

Requires: docker compose up -d mcp-tools-server
MCP Server: http://localhost:8002/mcp
"""

import os, sys, time, asyncio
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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from labs._lab_common import MODEL, get_provider, get_pydantic_model

_PROVIDER = get_provider()

from pydantic_ai import Agent, ModelSettings
from pydantic_ai.mcp import MCPToolset

# ── Provider-aware model setup ────────────────────────────────────────────

_get_pydantic_model = get_pydantic_model

# -- Test data ----------------------------------------------------------------

MCP_URL = os.getenv("MCP_TOOLS_SERVER_URL", "http://localhost:8002/mcp")

QUERIES = [
    "What is Python and how many characters are in its description?",
    "Calculate 15% of 2500 and tell me about Docker.",
    "How many words are in the Rust description? Also, what's 42 * 17?",
]

# -- Framework setup ----------------------------------------------------------

FRAMEWORK = "pydantic-ai"
model = _get_pydantic_model()
settings = ModelSettings(max_tokens=2048, temperature=0.7)

SYSTEM_PROMPT = _load_prompt("lab05_research_assistant_tools", (
    "You are a research assistant. Use the available tools to answer "
    "questions accurately. Always use tools when a calculation or lookup "
    "is needed - never guess."
))

mcp_server = MCPToolset(MCP_URL)
agent = Agent(
    model,
    system_prompt=SYSTEM_PROMPT,
    toolsets=[mcp_server],
)

# -- Scoring ------------------------------------------------------------------

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# -- Tool-call counter --------------------------------------------------------

def _count_tool_calls(result) -> list[str]:
    """Extract tool names from the agent's message history."""
    names = []
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                names.append(part.tool_name)
    return names


# -- Agent entry point --------------------------------------------------------

@observe(name="tool-use-agent", as_type="agent")
async def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-use", "framework": FRAMEWORK, "mcp_url": MCP_URL},
    )

    t0 = time.perf_counter()
    result = await agent.run(query, model_settings=settings)
    elapsed = time.perf_counter() - t0

    tools_used = _count_tool_calls(result)
    used_tools = len(tools_used) > 0

    score_trace(
        "tool-usage", 1.0 if used_tools else 0.0,
        comment="Agent used tools" if used_tools else "No tools used",
    )
    score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tools_used}")

    langfuse.update_current_span(
        output=result.output,
        metadata={
            "tools_called": tools_used,
            "tool_count": len(tools_used),
            "tool_time_s": round(elapsed, 2),
        },
    )
    return result.output


# -- Main ---------------------------------------------------------------------

async def main():
    print("=" * 70)
    print("  Lab 05: Tool-Use Agent (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}  |  Provider: {_PROVIDER}")
    print(f"  MCP Server: {MCP_URL}")
    print("=" * 70)

    async with agent:
        for i, query in enumerate(QUERIES, 1):
            print(f"\n{'─' * 60}")
            print(f"  Query {i}/{len(QUERIES)}")
            print(f"  Input: {query}")

            with propagate_attributes(tags=["lab-05", "tool-use", FRAMEWORK, "barebone"]):
                answer = await answer_query(query)

            display = answer[:300] + ("..." if len(answer) > 300 else "")
            print(f"  [Answer] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
