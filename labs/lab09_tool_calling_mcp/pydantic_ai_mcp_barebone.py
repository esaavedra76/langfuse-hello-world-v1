"""
Lab 09 - Tool Calling + MCP (Pydantic AI) [BAREBONE]

IoT sensor monitoring agent that connects to a remote MCP server via
streamable HTTP. Self-contained script — no imports from shared modules.

Requires: docker compose up -d mcp-server mongodb
MCP Server: http://localhost:8001/mcp

Uses Pydantic AI's native MCP support with MCPToolset.
"""

import os, sys, time, asyncio
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()

# ── Prompt loading (supports PROMPT_SOURCE=langfuse) ─────────────────────

def _load_prompt(name: str, default: str) -> str:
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

from pydantic_ai import Agent, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.mcp import MCPToolset

# ── Provider-aware model setup ────────────────────────────────────────────

def _get_pydantic_model():
    from pydantic_ai.providers.openai import OpenAIProvider
    if _PROVIDER == "ollama":
        from pydantic_ai.providers.ollama import OllamaProvider
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        return OpenAIChatModel(MODEL, provider=OllamaProvider(base_url=f"{base_url}/v1"))
    elif _PROVIDER == "gcp":
        api_key = os.environ["GEMINI_API_KEY"]
        return OpenAIChatModel(MODEL, provider=OpenAIProvider(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=api_key))
    elif _PROVIDER == "azure":
        return OpenAIChatModel(MODEL, provider=OpenAIProvider(
            base_url=os.environ["AZURE_OPENAI_ENDPOINT"] + "/openai/",
            api_key=os.environ["AZURE_OPENAI_API_KEY"]))
    return OpenAIChatModel(MODEL, provider=OpenAIProvider())

# -- Test data ----------------------------------------------------------------

MCP_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8001/mcp")

QUERIES = [
    "What sensors are installed in the greenhouse and what are their latest readings?",
    "What was the average temperature in the server room over the last 7 days?",
    "Compare the humidity levels between the greenhouse and warehouse for the past 48 hours.",
    "Are there any anomalous temperature readings in the greenhouse? Show me any spikes or drops from the past week.",
    "Give me a full summary of all sensor activity in the server room over the last 24 hours.",
]

EXPECTED_TOOLS = {
    QUERIES[0]: ["list_sensors", "get_latest_reading"],
    QUERIES[1]: ["aggregate_measurements"],
    QUERIES[2]: ["compare_sensors"],
    QUERIES[3]: ["detect_anomalies"],
    QUERIES[4]: ["get_sensor_summary"],
}

# -- Framework setup ----------------------------------------------------------

FRAMEWORK = "pydantic-ai"
model = _get_pydantic_model()
settings = ModelSettings(max_tokens=2048, temperature=0.7)

SYSTEM_PROMPT = _load_prompt("lab09_mcp_agent", (
    "You are an IoT operations assistant with access to sensor monitoring tools via MCP.\n\n"
    "Available tool categories:\n"
    "- Sensor discovery: list sensors by location, get sensor metadata\n"
    "- Live readings: get the latest reading for any sensor\n"
    "- Historical queries: query measurements over a time window\n"
    "- Aggregation: compute min/max/avg statistics\n"
    "- Comparison: compare readings across multiple sensors\n"
    "- Anomaly detection: find flagged anomalous readings\n"
    "- Summaries: location-wide activity summary\n\n"
    "Instructions:\n"
    "- Use the appropriate tools to answer the user's question\n"
    "- Chain tool calls when one result feeds into another\n"
    "- Be precise with sensor IDs and time ranges\n"
    "- Present numeric results with their units\n"
    "- Summarize findings clearly after gathering all needed data"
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
    names = []
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                names.append(part.tool_name)
    return names


# -- Agent entry point --------------------------------------------------------

@observe(name="tool-calling-mcp", as_type="agent")
async def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-calling-mcp", "framework": FRAMEWORK, "mcp_url": MCP_URL},
    )

    t0 = time.perf_counter()
    result = await agent.run(query, model_settings=settings)
    elapsed = time.perf_counter() - t0

    tools_used = _count_tool_calls(result)
    used_tools = len(tools_used) > 0

    score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tools_used}")

    expected = EXPECTED_TOOLS.get(query, [])
    if expected:
        matched = sum(1 for t in expected if t in tools_used)
        accuracy = matched / len(expected)
    else:
        accuracy = 1.0 if used_tools else 0.0
    score_trace("tool-selection-accuracy", round(accuracy, 2),
                comment=f"Expected: {expected}, Used: {tools_used}")

    score_trace("answer-quality", 1.0 if used_tools else 0.5,
                comment="Tools used for answer" if used_tools else "No tools used")

    langfuse.update_current_span(
        output=result.output,
        metadata={"tools_called": tools_used, "tool_count": len(tools_used), "tool_time_s": round(elapsed, 2)},
    )
    return result.output


# -- Main ---------------------------------------------------------------------

async def main():
    print("=" * 70)
    print("  Lab 09: Tool Calling + MCP (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}  |  Provider: {_PROVIDER}")
    print(f"  MCP Server: {MCP_URL}")
    print("=" * 70)

    async with agent:
        for i, query in enumerate(QUERIES, 1):
            print(f"\n{'─' * 60}")
            print(f"  Query {i}/{len(QUERIES)}")
            print(f"  Input: {query}")

            with propagate_attributes(tags=["lab-09", "tool-calling", "mcp", FRAMEWORK, "barebone"]):
                answer = await answer_query(query)

            display = answer[:300] + ("..." if len(answer) > 300 else "")
            print(f"  [Answer] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
