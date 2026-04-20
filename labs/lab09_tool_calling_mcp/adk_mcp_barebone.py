"""
Lab 09 - Tool Calling + MCP (Google ADK) [BAREBONE]

Self-contained ADK LlmAgent with function tools that proxy to the IoT MCP
server (FastMCP + MongoDB). No imports from shared project modules.
"""

import asyncio
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()


def _load_prompt(name: str, default: str) -> str:
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            return langfuse.get_prompt(name).prompt
        except Exception:
            pass
    return default


_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MCP_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8001/mcp")

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types
from fastmcp import Client

QUERIES = [
    "List all sensors in the greenhouse and give me the latest reading for each.",
    "What is the 24-hour average temperature in the server_room? Are there any anomalies in the last 7 days?",
    "Compare the greenhouse-temp-01 and warehouse-temp-01 sensors over the last 24 hours.",
]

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
    """List sensors optionally filtered by location.

    Args:
        location: Location filter or empty.
    """
    return _call_mcp("list_sensors", {"location": location})


def get_latest_reading(sensor_id: str) -> str:
    """Latest measurement for a sensor.

    Args:
        sensor_id: Sensor identifier.
    """
    return _call_mcp("get_latest_reading", {"sensor_id": sensor_id})


def aggregate_measurements(sensor_id: str, hours_back: int = 24) -> str:
    """Aggregated stats for a sensor window.

    Args:
        sensor_id: Sensor identifier.
        hours_back: Hours back to aggregate.
    """
    return _call_mcp("aggregate_measurements", {"sensor_id": sensor_id, "hours_back": hours_back})


def detect_anomalies(sensor_id: str, hours_back: int = 168) -> str:
    """Anomalous readings for a sensor.

    Args:
        sensor_id: Sensor identifier.
        hours_back: Hours back to search.
    """
    return _call_mcp("detect_anomalies", {"sensor_id": sensor_id, "hours_back": hours_back})


def compare_sensors(sensor_ids: str, hours_back: int = 24) -> str:
    """Compare stats across sensors.

    Args:
        sensor_ids: Comma-separated sensor IDs.
        hours_back: Hours back.
    """
    return _call_mcp("compare_sensors", {"sensor_ids": sensor_ids, "hours_back": hours_back})


model = LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA_BASE)
agent = LlmAgent(
    name="iot_monitor",
    model=model,
    instruction=_load_prompt("lab09_mcp_system", "You are an IoT sensor monitoring assistant. Use the available tools to answer questions about sensors, readings, and anomalies. Always use tools — never guess."),
    tools=[list_sensors, get_latest_reading, aggregate_measurements, detect_anomalies, compare_sensors],
)


def run_agent(agent, text: str, *, app: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name=app)

    async def _run():
        session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
        content = types.Content(role="user", parts=[types.Part(text=text)])
        out = ""
        async for event in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
            if event.is_final_response() and event.content and event.content.parts:
                out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


@observe(name="tool-calling-mcp", as_type="agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-calling-mcp", "framework": FRAMEWORK, "mcp_url": MCP_URL},
    )
    t0 = time.perf_counter()
    result = run_agent(agent, query, app="lab09-barebone")
    elapsed = time.perf_counter() - t0
    score_trace("answer-quality", 1.0 if result else 0.0)
    langfuse.update_current_span(output=result, metadata={"elapsed_s": round(elapsed, 2)})
    return result


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 09: Tool Calling + MCP (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}  |  MCP: {MCP_URL}")
    print("=" * 70)

    for i, query in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}  Q{i}: {query}")
        with propagate_attributes(tags=["lab-09", "tool-calling", "mcp", FRAMEWORK, "barebone"]):
            answer = answer_query(query)
        print(f"  [Answer] {answer[:300]}")

    langfuse.flush()
    print("=" * 70)
