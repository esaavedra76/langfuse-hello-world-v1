"""
Lab 05 - Tool-Use Agent (Google ADK)

Research assistant that connects to a remote MCP server exposing calculator,
knowledge_lookup, and text_analyzer tools over streamable HTTP.

Requires: docker compose up -d mcp-tools-server
MCP Server: http://localhost:8002/mcp

Uses Google ADK LlmAgent with plain-function tools that proxy to the MCP
server via fastmcp. Langfuse tracing is captured through @observe.
"""

import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_adk_model, run_adk_agent_sync,
    score_trace, print_header, print_result, print_footer, Timer,
)
from google.adk.agents import LlmAgent
from prompt_loader import load_prompt, load_user_inputs
from fastmcp import Client

_lab05_data = load_user_inputs("lab05_tool_use.json")
QUERIES = _lab05_data["queries"]
MCP_URL = os.getenv("MCP_TOOLS_SERVER_URL", "http://localhost:8002/mcp")

FRAMEWORK = "google-adk"


def _call_mcp(tool_name: str, args: dict) -> str:
    async def _do():
        async with Client(MCP_URL) as client:
            result = await client.call_tool(tool_name, args)
            texts = [c.text for c in result.content if hasattr(c, "text")]
            return "\n".join(texts) if texts else "(empty result)"

    try:
        return asyncio.run(_do())
    except Exception as e:
        return f"Error calling MCP tool '{tool_name}': {e}"


def calculator(expression: str) -> str:
    """Evaluate a mathematical expression like '15/100 * 2500' or '42 * 17'.

    Args:
        expression: Python-syntax math expression.

    Returns:
        The numeric result or an error string.
    """
    return _call_mcp("calculator", {"expression": expression})


def knowledge_lookup(topic: str) -> str:
    """Look up information about a technology topic. Available topics include python, rust, docker, kubernetes, langfuse.

    Args:
        topic: The technology topic to look up.

    Returns:
        A short description or a list of available topics.
    """
    return _call_mcp("knowledge_lookup", {"topic": topic})


def text_analyzer(text: str, metric: str) -> str:
    """Analyze text. metric must be one of: 'words', 'chars', 'sentences', 'keywords'.

    Args:
        text: The text to analyze.
        metric: The metric name.

    Returns:
        The requested metric or an error string.
    """
    return _call_mcp("text_analyzer", {"text": text, "metric": metric})


model = get_adk_model()
agent = LlmAgent(
    name="research_assistant",
    model=model,
    instruction=load_prompt("lab05_research_assistant.txt"),
    tools=[calculator, knowledge_lookup, text_analyzer],
)


@observe(name="tool-use-agent", as_type="agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-use", "framework": FRAMEWORK, "mcp_url": MCP_URL},
    )

    t0 = time.perf_counter()
    result = run_adk_agent_sync(agent, query, app_name="lab05-tool-use")
    elapsed = time.perf_counter() - t0

    langfuse.update_current_span(
        output=result,
        metadata={"elapsed_s": round(elapsed, 2)},
    )
    score_trace("tool-usage", 1.0, comment="Agent ran with tool access")
    return result


if __name__ == "__main__":
    print_header(5, "Tool-Use Agent", FRAMEWORK)

    for i, query in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)}")
        print(f"  Input: {query}")

        with propagate_attributes(
            tags=["lab-05", "tool-use", FRAMEWORK],
            metadata={"pattern": "tool-use"},
        ):
            with Timer("answer"):
                answer = answer_query(query)

        print_result("Answer", answer)

    print_footer()
