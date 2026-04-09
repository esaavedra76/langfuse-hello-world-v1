"""
Lab 09 - Tool Calling + MCP (smolagents)

IoT sensor monitoring agent that connects to a remote MCP server (FastMCP +
MongoDB) via streamable HTTP. Tools are thin wrappers that route calls to the
MCP server.

Requires: docker compose up -d mcp-server mongodb
MCP Server: http://localhost:8001/mcp

Uses smolagents ToolCallingAgent with MCP-backed tool implementations.
"""

import sys, os, time, asyncio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_smolagents_model,
    score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool
from prompt_loader import load_user_inputs
from fastmcp import Client

_lab09_data = load_user_inputs("lab09_tool_calling_mcp.json")
QUERIES = [q["query"] for q in _lab09_data["queries"]]
EXPECTED_TOOLS = {q["query"]: q["expected_tools"] for q in _lab09_data["queries"]}
MCP_URL = os.getenv("MCP_SERVER_URL") or _lab09_data.get("mcp_server_url", "http://localhost:8001/mcp")

FRAMEWORK = "smolagents"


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
# Each tool is a thin wrapper routing to the MCP server over HTTP.

@tool
def list_sensors(location: str = "") -> str:
    """List all available IoT sensors, optionally filtered by location.

    Args:
        location: Filter by location (greenhouse, warehouse, rooftop, server_room). Empty for all.

    Returns:
        JSON array of sensor metadata.
    """
    return _call_mcp("list_sensors", {"location": location})


@tool
def get_sensor_info(sensor_id: str) -> str:
    """Get detailed metadata for a specific sensor.

    Args:
        sensor_id: The sensor identifier (e.g. 'greenhouse-temp-01').

    Returns:
        JSON object with sensor details.
    """
    return _call_mcp("get_sensor_info", {"sensor_id": sensor_id})


@tool
def get_latest_reading(sensor_id: str) -> str:
    """Get the most recent measurement for a sensor.

    Args:
        sensor_id: The sensor identifier.

    Returns:
        JSON object with the latest reading (timestamp, value, unit).
    """
    return _call_mcp("get_latest_reading", {"sensor_id": sensor_id})


@tool
def query_measurements(sensor_id: str, hours_back: int = 24, limit: int = 50) -> str:
    """Query historical measurements for a sensor within a time window.

    Args:
        sensor_id: The sensor identifier.
        hours_back: How many hours back to query (default 24, max 720).
        limit: Maximum number of results to return (default 50, max 200).

    Returns:
        JSON array of measurements sorted by time descending.
    """
    return _call_mcp("query_measurements", {"sensor_id": sensor_id, "hours_back": hours_back, "limit": limit})


@tool
def aggregate_measurements(sensor_id: str, hours_back: int = 24) -> str:
    """Get aggregated statistics (min, max, avg, count) for a sensor over a time window.

    Args:
        sensor_id: The sensor identifier.
        hours_back: How many hours back to aggregate (default 24, max 720).

    Returns:
        JSON object with min, max, avg, count, and the sensor's unit.
    """
    return _call_mcp("aggregate_measurements", {"sensor_id": sensor_id, "hours_back": hours_back})


@tool
def compare_sensors(sensor_ids: str, hours_back: int = 24) -> str:
    """Compare aggregated statistics across multiple sensors.

    Args:
        sensor_ids: Comma-separated sensor IDs (e.g. 'greenhouse-temp-01,warehouse-temp-01').
        hours_back: How many hours back to compare (default 24, max 720).

    Returns:
        JSON array with aggregated stats for each sensor.
    """
    return _call_mcp("compare_sensors", {"sensor_ids": sensor_ids, "hours_back": hours_back})


@tool
def detect_anomalies(sensor_id: str, hours_back: int = 168) -> str:
    """Find anomalous readings for a sensor (flagged measurements outside normal range).

    Args:
        sensor_id: The sensor identifier.
        hours_back: How many hours back to search (default 168 = 7 days, max 720).

    Returns:
        JSON array of anomalous readings with timestamps and values.
    """
    return _call_mcp("detect_anomalies", {"sensor_id": sensor_id, "hours_back": hours_back})


@tool
def get_sensor_summary(location: str = "") -> str:
    """Get a summary of all sensor activity: latest reading + 24h stats per sensor.

    Args:
        location: Filter by location (empty for all).

    Returns:
        JSON array with each sensor's latest value and 24h aggregated stats.
    """
    return _call_mcp("get_sensor_summary", {"location": location})


# ── Agent setup ───────────────────────────────────────────────────────────

smolagents_model = get_smolagents_model()
agent = ToolCallingAgent(
    tools=[list_sensors, get_sensor_info, get_latest_reading, query_measurements,
           aggregate_measurements, compare_sensors, detect_anomalies, get_sensor_summary],
    model=smolagents_model,
    max_steps=8,
)


def _get_tools_used(agent_obj) -> list[str]:
    """Inspect the agent's step log to find which tools were called."""
    names = []
    for step in agent_obj.memory.steps:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                names.append(tc.name)
    return names


# ── Agent entry point ────────────────────────────────────────────────────

@observe(name="tool-calling-mcp", as_type="agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-calling-mcp", "framework": FRAMEWORK, "mcp_url": MCP_URL},
    )

    t0 = time.perf_counter()
    result = agent.run(query)
    elapsed = time.perf_counter() - t0

    tools_used = _get_tools_used(agent)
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

    # Score: answer-quality
    score_trace("answer-quality", 1.0 if used_tools else 0.5,
                comment="Tools used for answer" if used_tools else "No tools used")

    langfuse.update_current_span(
        output=str(result),
        metadata={
            "tools_called": tools_used,
            "tool_count": len(tools_used),
            "tool_time_s": round(elapsed, 2),
        },
    )
    return str(result)


if __name__ == "__main__":
    print_header(9, "Tool Calling + MCP", FRAMEWORK)

    for i, query in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)}")
        print(f"  Input: {query}")

        with propagate_attributes(
            tags=["lab-09", "tool-calling", "mcp", FRAMEWORK],
            metadata={"pattern": "tool-calling-mcp"},
        ):
            with Timer("answer"):
                answer = answer_query(query)

        print_result("Answer", answer)

    print_footer()
