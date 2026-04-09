"""
Lab 05 - Tool-Use Agent (smolagents) [BAREBONE]

Research assistant that connects to an MCP server exposing three tools:
calculator, knowledge_lookup, and text_analyzer. Uses smolagents'
ToolCallingAgent which natively decides which tools to call and chains results.

Self-contained script -- no imports from shared project modules.
Uses smolagents with MCP-backed tool implementations and Langfuse tracing.

Requires: docker compose up -d mcp-tools-server
MCP Server: http://localhost:8002/mcp
"""

import os, sys, time, asyncio
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()

_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

from smolagents import ToolCallingAgent, OpenAIServerModel, tool
from fastmcp import Client

# -- Provider-aware model setup -----------------------------------------------

def _get_smolagents_model():
    if _PROVIDER == "ollama":
        return OpenAIServerModel(model_id=MODEL, api_base=f"{OLLAMA_BASE}/v1", api_key="ollama")
    elif _PROVIDER == "gcp":
        return OpenAIServerModel(
            model_id=MODEL,
            api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=os.environ["GEMINI_API_KEY"],
        )
    return OpenAIServerModel(model_id=MODEL)


# -- Config -------------------------------------------------------------------

MCP_URL = os.getenv("MCP_TOOLS_SERVER_URL", "http://localhost:8002/mcp")
FRAMEWORK = "smolagents"

QUERIES = [
    "What is Python and how many characters are in its description?",
    "Calculate 15% of 2500 and tell me about Docker.",
    "How many words are in the Rust description? Also, what's 42 * 17?",
]

# -- Scoring ------------------------------------------------------------------

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# ── MCP helper ───────────────────────────────────────────────────────────

def _call_mcp(tool_name: str, args: dict) -> str:
    """Call an MCP tool via streamable HTTP and return the text result."""
    async def _do():
        async with Client(MCP_URL) as client:
            result = await client.call_tool(tool_name, args)
            texts = [c.text for c in result.content if hasattr(c, "text")]
            return "\n".join(texts) if texts else "(empty result)"
    try:
        return asyncio.run(_do())
    except Exception as e:
        return f"Error calling MCP tool '{tool_name}': {e}"


# ── MCP-backed tool wrappers ────────────────────────────────────────────

@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Use Python syntax like '15/100 * 2500' or '42 * 17'.

    Args:
        expression: A Python math expression to evaluate.

    Returns:
        The result of the calculation or an error message.
    """
    return _call_mcp("calculator", {"expression": expression})


@tool
def knowledge_lookup(topic: str) -> str:
    """Look up information about a technology topic. Available topics: python, rust, docker, kubernetes, langfuse.

    Args:
        topic: The technology topic to look up.

    Returns:
        Information about the topic or available topics if not found.
    """
    return _call_mcp("knowledge_lookup", {"topic": topic})


@tool
def text_analyzer(text: str, metric: str) -> str:
    """Analyze text with a given metric. metric can be: 'words' (word count), 'chars' (character count), 'sentences' (sentence count).

    Args:
        text: The text to analyze.
        metric: The metric to compute: words, chars, or sentences.

    Returns:
        The requested text metric.
    """
    return _call_mcp("text_analyzer", {"text": text, "metric": metric})


# -- Agent --------------------------------------------------------------------

sm_model = _get_smolagents_model()
agent = ToolCallingAgent(
    tools=[calculator, knowledge_lookup, text_analyzer],
    model=sm_model,
    max_steps=6,
)


def _get_tools_used(agent_obj) -> list[str]:
    """Inspect the agent's step log to find which tools were called."""
    names = []
    for step in agent_obj.memory.steps:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                names.append(tc.name)
    return names


# -- Agent entry point --------------------------------------------------------

@observe(name="tool-use-agent", as_type="agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-use", "framework": FRAMEWORK, "mcp_url": MCP_URL},
    )

    t0 = time.perf_counter()
    result = agent.run(query)
    elapsed = time.perf_counter() - t0

    tools_used = _get_tools_used(agent)
    used_tools = len(tools_used) > 0

    score_trace(
        "tool-usage", 1.0 if used_tools else 0.0,
        comment="Agent used tools" if used_tools else "No tools used",
    )
    score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tools_used}")

    langfuse.update_current_span(
        output=str(result),
        metadata={
            "tools_called": tools_used,
            "tool_count": len(tools_used),
            "tool_time_s": round(elapsed, 2),
        },
    )
    return str(result)


# -- Main ---------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 05: Tool-Use Agent (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}  |  Provider: {_PROVIDER}")
    print(f"  MCP Server: {MCP_URL}")
    print("=" * 70)

    for i, query in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)}")
        print(f"  Input: {query}")

        with propagate_attributes(tags=["lab-05", "tool-use", FRAMEWORK, "barebone"]):
            answer = answer_query(query)

        display = answer[:300] + ("..." if len(answer) > 300 else "")
        print(f"  [Answer] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
