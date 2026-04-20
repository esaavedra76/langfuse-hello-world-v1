"""
Lab 09 - Tool Calling + MCP (Google ADK)

IoT sensor monitoring agent using Google ADK LlmAgent with plain-function tools
that proxy calls to a remote MCP server (FastMCP + MongoDB) via streamable HTTP.

Requires: docker compose up -d mcp-server mongodb
MCP Server: http://localhost:8001/mcp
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
from prompt_loader import load_user_inputs
from fastmcp import Client

_lab09_data = load_user_inputs("lab09_tool_calling_mcp.json")
QUERIES = [q["query"] for q in _lab09_data["queries"]]
EXPECTED_TOOLS = {q["query"]: q["expected_tools"] for q in _lab09_data["queries"]}
MCP_URL = os.getenv("MCP_SERVER_URL") or _lab09_data.get("mcp_server_url", "http://localhost:8001/mcp")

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


def list_sensors(location: str = "") -> str:
    """List all available IoT sensors, optionally filtered by location.

    Args:
        location: Filter by location. Empty for all.
    """
    return _call_mcp("list_sensors", {"location": location})


def get_sensor_info(sensor_id: str) -> str:
    """Get detailed metadata for a specific sensor.

    Args:
        sensor_id: The sensor identifier.
    """
    return _call_mcp("get_sensor_info", {"sensor_id": sensor_id})


def get_latest_reading(sensor_id: str) -> str:
    """Get the most recent measurement for a sensor.

    Args:
        sensor_id: The sensor identifier.
    """
    return _call_mcp("get_latest_reading", {"sensor_id": sensor_id})


def query_measurements(sensor_id: str, hours_back: int = 24, limit: int = 50) -> str:
    """Query historical measurements for a sensor.

    Args:
        sensor_id: The sensor identifier.
        hours_back: How many hours back (max 720).
        limit: Maximum number of results (max 200).
    """
    return _call_mcp("query_measurements", {"sensor_id": sensor_id, "hours_back": hours_back, "limit": limit})


def aggregate_measurements(sensor_id: str, hours_back: int = 24) -> str:
    """Get aggregated stats (min, max, avg, count) for a sensor.

    Args:
        sensor_id: The sensor identifier.
        hours_back: How many hours back (max 720).
    """
    return _call_mcp("aggregate_measurements", {"sensor_id": sensor_id, "hours_back": hours_back})


def compare_sensors(sensor_ids: str, hours_back: int = 24) -> str:
    """Compare aggregated stats across multiple sensors.

    Args:
        sensor_ids: Comma-separated sensor IDs.
        hours_back: How many hours back (max 720).
    """
    return _call_mcp("compare_sensors", {"sensor_ids": sensor_ids, "hours_back": hours_back})


def detect_anomalies(sensor_id: str, hours_back: int = 168) -> str:
    """Find anomalous readings for a sensor.

    Args:
        sensor_id: The sensor identifier.
        hours_back: How many hours back (default 168 = 7 days).
    """
    return _call_mcp("detect_anomalies", {"sensor_id": sensor_id, "hours_back": hours_back})


def get_sensor_summary(location: str = "") -> str:
    """Get a summary of all sensor activity.

    Args:
        location: Filter by location.
    """
    return _call_mcp("get_sensor_summary", {"location": location})


model = get_adk_model()
agent = LlmAgent(
    name="iot_monitor",
    model=model,
    instruction="You are an IoT sensor monitoring assistant. Use the MCP-backed tools to answer questions about sensors, readings, and anomalies. Always use tools — never guess.",
    tools=[list_sensors, get_sensor_info, get_latest_reading, query_measurements,
           aggregate_measurements, compare_sensors, detect_anomalies, get_sensor_summary],
)


@observe(name="tool-calling-mcp", as_type="agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-calling-mcp", "framework": FRAMEWORK, "mcp_url": MCP_URL},
    )

    t0 = time.perf_counter()
    result = run_adk_agent_sync(agent, query, app_name="lab09-mcp")
    elapsed = time.perf_counter() - t0

    score_trace("answer-quality", 1.0 if result else 0.0, comment="Produced answer")
    langfuse.update_current_span(output=result, metadata={"tool_time_s": round(elapsed, 2)})
    return result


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
