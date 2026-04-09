"""
Lab 05 - Tool-Use Agent (Pydantic AI)

Research assistant that connects to a remote MCP server exposing calculator,
knowledge_lookup, and text_analyzer tools over streamable HTTP.

Requires: docker compose up -d mcp-tools-server
MCP Server: http://localhost:8002/mcp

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

_lab05_data = load_user_inputs("lab05_tool_use.json")
QUERIES = _lab05_data["queries"]
MCP_URL = os.getenv("MCP_TOOLS_SERVER_URL", "http://localhost:8002/mcp")

FRAMEWORK = "pydantic-ai"

model = get_pydantic_model()
mcp_server = MCPServerStreamableHTTP(url=MCP_URL)
agent = Agent(
    model,
    system_prompt=load_prompt("lab05_research_assistant.txt"),
    toolsets=[mcp_server],
)


def _count_tool_calls(result) -> list[str]:
    names = []
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                names.append(part.tool_name)
    return names


@observe(name="tool-use-agent", as_type="agent")
async def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-use", "framework": FRAMEWORK, "mcp_url": MCP_URL},
    )

    t0 = time.perf_counter()
    result = await agent.run(query, model_settings=pydantic_model_settings())
    tool_time = time.perf_counter() - t0

    tools_used = _count_tool_calls(result)
    used_tools = len(tools_used) > 0

    score_trace("tool-usage", 1.0 if used_tools else 0.0,
                comment="Agent used tools" if used_tools else "No tools used")
    score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tools_used}")

    langfuse.update_current_span(
        output=result.output,
        metadata={
            "tools_called": tools_used,
            "tool_count": len(tools_used),
            "tool_time_s": round(tool_time, 2),
        },
    )
    return result.output


async def main():
    print_header(5, "Tool-Use Agent", FRAMEWORK)

    async with agent.run_mcp_servers():
        for i, query in enumerate(QUERIES, 1):
            print(f"\n{'─' * 60}")
            print(f"  Query {i}/{len(QUERIES)}")
            print(f"  Input: {query}")

            with propagate_attributes(
                tags=["lab-05", "tool-use", FRAMEWORK],
                metadata={"pattern": "tool-use"},
            ):
                with Timer("answer"):
                    answer = await answer_query(query)

            print_result("Answer", answer)

    print_footer()


if __name__ == "__main__":
    asyncio.run(main())
