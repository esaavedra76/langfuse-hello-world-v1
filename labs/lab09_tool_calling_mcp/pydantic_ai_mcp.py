"""
Lab 09 - Tool Calling + MCP (Pydantic AI)

IoT sensor monitoring agent that connects to a remote MCP server (FastMCP +
MongoDB) via streamable HTTP. The MCP server exposes tools for querying IoT
sensor data stored in MongoDB.

Requires: docker compose up -d mcp-server mongodb
MCP Server: http://localhost:8001/mcp

Uses Pydantic AI's native MCP support with MCPServerStreamableHTTP.
"""

import sys, os, time, asyncio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_pydantic_model, pydantic_model_settings,
    score_trace, print_header, print_result, print_footer, Timer,
)
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPServerStreamableHTTP
from prompt_loader import load_prompt, load_user_inputs

_lab09_data = load_user_inputs("lab09_tool_calling_mcp.json")
QUERIES = [q["query"] for q in _lab09_data["queries"]]
EXPECTED_TOOLS = {q["query"]: q["expected_tools"] for q in _lab09_data["queries"]}
MCP_URL = os.getenv("MCP_SERVER_URL") or _lab09_data.get("mcp_server_url", "http://localhost:8001/mcp")

FRAMEWORK = "pydantic-ai"
SYSTEM_PROMPT = load_prompt("lab09_mcp_agent.txt")

model = get_pydantic_model()
mcp_server = MCPServerStreamableHTTP(url=MCP_URL)
agent = Agent(
    model,
    system_prompt=SYSTEM_PROMPT,
    toolsets=[mcp_server],
)


# ── Tool-call counter ────────────────────────────────────────────────────

def _count_tool_calls(result) -> list[str]:
    """Extract tool names from the agent's message history."""
    names = []
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                names.append(part.tool_name)
    return names


# ── Agent entry point ────────────────────────────────────────────────────

@observe(name="tool-calling-mcp", as_type="agent")
async def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-calling-mcp", "framework": FRAMEWORK, "mcp_url": MCP_URL},
    )

    t0 = time.perf_counter()
    result = await agent.run(query, model_settings=pydantic_model_settings())
    elapsed = time.perf_counter() - t0

    tools_used = _count_tool_calls(result)
    used_tools = len(tools_used) > 0

    # Score: tool-count
    score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tools_used}")

    # Score: tool-selection-accuracy
    expected = EXPECTED_TOOLS.get(query, [])
    if expected:
        matched = sum(1 for t in expected if t in tools_used)
        accuracy = matched / len(expected)
    else:
        accuracy = 1.0 if used_tools else 0.0
    score_trace("tool-selection-accuracy", round(accuracy, 2),
                comment=f"Expected: {expected}, Used: {tools_used}")

    # Score: answer-quality (1.0 if tools were used, 0.5 otherwise)
    score_trace("answer-quality", 1.0 if used_tools else 0.5,
                comment="Tools used for answer" if used_tools else "No tools used")

    langfuse.update_current_span(
        output=result.output,
        metadata={
            "tools_called": tools_used,
            "tool_count": len(tools_used),
            "tool_time_s": round(elapsed, 2),
        },
    )
    return result.output


# ── Main ─────────────────────────────────────────────────────────────────

async def main():
    print_header(9, "Tool Calling + MCP", FRAMEWORK)

    async with agent.run_mcp_servers():
        for i, query in enumerate(QUERIES, 1):
            print(f"\n{'─' * 60}")
            print(f"  Query {i}/{len(QUERIES)}")
            print(f"  Input: {query}")

            with propagate_attributes(
                tags=["lab-09", "tool-calling", "mcp", FRAMEWORK],
                metadata={"pattern": "tool-calling-mcp"},
            ):
                with Timer("answer"):
                    answer = await answer_query(query)

            print_result("Answer", answer)

    print_footer()


if __name__ == "__main__":
    asyncio.run(main())
