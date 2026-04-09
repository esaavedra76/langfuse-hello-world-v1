# MCP & Advanced Tool Calling Guide

A practical guide to the Model Context Protocol (MCP) and advanced tool calling patterns for agentic applications, with Langfuse observability.

## What is MCP?

The **Model Context Protocol (MCP)** is an open standard created by Anthropic for connecting AI models to external tools and data sources. It decouples tool definition (servers) from tool consumption (clients), enabling:

- **Tool providers** to expose capabilities without knowing which model will use them
- **Model clients** to discover and call tools dynamically at runtime
- **Standardized communication** via JSON-RPC over streamable HTTP, SSE, or stdio transport

### MCP Architecture

![MCP Architecture](images/mcp-architecture.svg)

### Key Concepts

| Concept | Description |
|---------|-------------|
| **MCP Server** | Process that exposes tools via the MCP protocol. Defined using `fastmcp` or the `mcp` SDK. |
| **MCP Client** | Process that connects to an MCP server, discovers tools, and invokes them on behalf of an LLM agent. |
| **Tool Schema** | JSON schema describing a tool's name, description, and parameters. Auto-generated from function signatures and docstrings. |
| **Transport** | Communication layer: `streamable-http` (HTTP, production), `sse` (Server-Sent Events), or `stdio` (subprocess, local dev). |
| **Resources** | MCP can also expose data resources (files, database content) -- not just tools. |
| **Prompts** | MCP servers can expose prompt templates that clients can use. |

## MCP in This Project

This project runs **two real MCP servers in Docker**. Lab scripts connect over HTTP -- no mocked tools, no in-process stubs.

### Infrastructure

```
Lab 05 (host) --HTTP--> mcp-tools-server:8002 (Docker)
                        FastMCP streamable-http
                        3 tools: calculator, knowledge_lookup, text_analyzer

Lab 09 (host) --HTTP--> mcp-server:8001 (Docker) --pymongo--> mongodb:27017 (Docker)
                        FastMCP streamable-http               12 sensors, ~35k measurements
```

| Service | Port | Description | Used by |
|---------|------|-------------|---------|
| `mcp-tools-server` | `8002` | Research tools (calculator, knowledge lookup, text analyzer) | Lab 05 |
| `mcp-server` | `8001` | IoT sensor tools (8 tools) backed by MongoDB | Lab 09 |
| `mongodb` | `27017` | MongoDB 8 with synthetic IoT sensor measurements | Lab 09 |

Start all MCP infrastructure:

```bash
docker compose up -d mcp-tools-server mcp-server mongodb
```

The IoT MCP server auto-seeds MongoDB with 30 days of synthetic data on first startup.

**API Documentation:**
- Research tools: http://localhost:8002/docs (Swagger UI) | http://localhost:8002/openapi.json
- IoT sensor tools: http://localhost:8001/docs (Swagger UI) | http://localhost:8001/openapi.json

### The MCP Server

The server lives in `mcp_server/server.py` and runs as a Docker container built from `mcp_server/Dockerfile`. It exposes 8 tools for querying IoT sensor data:

| Tool | Description | Parameters |
|------|-------------|------------|
| `list_sensors` | List sensors by location | `location` (optional) |
| `get_sensor_info` | Get metadata for a sensor | `sensor_id` |
| `get_latest_reading` | Most recent measurement | `sensor_id` |
| `query_measurements` | Historical readings over a time window | `sensor_id`, `hours_back`, `limit` |
| `aggregate_measurements` | Min/max/avg stats over a time window | `sensor_id`, `hours_back` |
| `compare_sensors` | Compare stats across multiple sensors | `sensor_ids` (comma-separated), `hours_back` |
| `detect_anomalies` | Find flagged anomalous readings | `sensor_id`, `hours_back` |
| `get_sensor_summary` | Location-wide activity summary with 24h stats | `location` (optional) |

Sensors span 4 locations: **greenhouse** (temperature, humidity, soil moisture, light), **warehouse** (temperature, humidity, CO2), **rooftop** (wind speed, pressure), **server room** (temperature x2, humidity).

```python
from fastmcp import FastMCP
from pymongo import MongoClient

mcp = FastMCP("iot-sensor-server")

@mcp.tool()
def list_sensors(location: str = "") -> str:
    """List all available IoT sensors, optionally filtered by location."""
    query = {"location": location} if location else {}
    return json.dumps(list(sensors_col.find(query, {"_id": 0})), indent=2)

@mcp.tool()
def aggregate_measurements(sensor_id: str, hours_back: int = 24) -> str:
    """Get aggregated statistics (min, max, avg, count) for a sensor."""
    # MongoDB aggregation pipeline against real data
    ...

# ... 6 more tools querying MongoDB

if __name__ == "__main__":
    seed_database()  # Seeds MongoDB if empty
    mcp.run(transport="streamable-http", host="0.0.0.0", port=8001)
```

### Framework Integration

Each framework connects to the MCP server differently:

| Framework | MCP Integration | How It Works |
|-----------|----------------|--------------|
| **Pydantic AI** | Native (`MCPServerStreamableHTTP`) | Tools auto-discovered; agent calls them via MCP protocol |
| **LangGraph** | `fastmcp.Client` + text parsing | Tools discovered at startup; TOOL: calls dispatched to MCP |
| **smolagents** | `@tool` wrappers over `fastmcp.Client` | Thin wrappers route each call to MCP over HTTP |

### Using MCP with Pydantic AI

Pydantic AI has native MCP support. The agent discovers tools automatically:

```python
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPServerStreamableHTTP

server = MCPServerStreamableHTTP(url="http://localhost:8001/mcp")
agent = Agent(model, system_prompt=SYSTEM_PROMPT, toolsets=[server])

async with agent.run_mcp_servers():
    result = await agent.run("What sensors are in the greenhouse?")
```

### Using MCP with LangGraph (Manual)

LangGraph uses `fastmcp.Client` to discover and call tools. The system prompt is built dynamically from MCP tool listings:

```python
from fastmcp import Client

MCP_URL = "http://localhost:8001/mcp"

def _call_mcp(tool_name: str, args: dict) -> str:
    async def _do():
        async with Client(MCP_URL) as client:
            result = await client.call_tool(tool_name, args)
            return "\n".join(c.text for c in result.content if hasattr(c, "text"))
    return asyncio.run(_do())

# Discover tools at startup and build system prompt
MCP_TOOLS = _discover_tools()
SYSTEM_PROMPT = base_prompt + "\n".join(f"  TOOL: {t.name}(...)" for t in MCP_TOOLS)
```

Tool calls are parsed from LLM text output (`TOOL: list_sensors(location=greenhouse)`) and dispatched to the MCP server.

### Using MCP with smolagents (Wrapper)

smolagents uses thin `@tool` wrappers that route calls to the MCP server:

```python
from smolagents import tool
from fastmcp import Client

@tool
def list_sensors(location: str = "") -> str:
    """List all available IoT sensors, optionally filtered by location.

    Args:
        location: Filter by location. Empty for all.

    Returns:
        JSON array of sensor metadata.
    """
    return _call_mcp("list_sensors", {"location": location})
```

Each tool definition mirrors the MCP server's tool schema. The `@tool` decorator makes it compatible with smolagents' `ToolCallingAgent`.

## Advanced Tool Calling Patterns

### 1. Tool Chaining

One tool's output feeds into another tool's input:

```
Query: "What sensors are in the greenhouse and what are their latest readings?"
-> list_sensors(location=greenhouse) -> [sensor_ids...]
-> get_latest_reading(sensor_id=greenhouse-temp-01) -> latest value
-> get_latest_reading(sensor_id=greenhouse-humidity-01) -> latest value
```

**Langfuse observation**: Multiple tool call spans in sequence; the agent's reasoning between them shows the chain logic.

### 2. Parallel Tool Calls

Multiple independent tools called simultaneously:

```
Query: "Compare humidity in the greenhouse vs warehouse"
-> compare_sensors(sensor_ids=greenhouse-humidity-01,warehouse-humidity-01)
```

Or, if the agent chains instead:

```
-> aggregate_measurements(greenhouse-humidity-01) || aggregate_measurements(warehouse-humidity-01)
```

**Langfuse observation**: Two tool spans with overlapping timing (in async frameworks).

### 3. Tool Selection from Large Registry

With 8 tools, the agent must select the right subset:

```
Query: "Average temperature in the server room over 7 days"
-> aggregate_measurements(serverroom-temp-01, hours_back=168) (NOT list_sensors, NOT detect_anomalies)
```

**Langfuse observation**: `tool-selection-accuracy` score tracks whether the correct tools were chosen.

### 4. Error Recovery

When a tool call fails, the agent should retry or use an alternative:

```
get_latest_reading(sensor_id=greenhouse-temp) -> "Sensor not found. Available: greenhouse-temp-01, ..."
-> Agent corrects: get_latest_reading(sensor_id=greenhouse-temp-01) -> value
```

**Langfuse observation**: Failed tool call visible in trace; retry pattern shows adaptation.

## Langfuse Observability for Tool Calling

### Key Scores

| Score | Type | What It Measures |
|-------|------|-----------------|
| `tool-count` | NUMERIC | Total number of tool calls per query |
| `tool-selection-accuracy` | NUMERIC (0-1) | Were the right tools selected? |
| `answer-quality` | NUMERIC (0-1) | Quality of the final synthesized answer |

### What to Look For in Langfuse

1. **Tool Call Spans**: Each tool invocation appears as a child span with `as_type="tool"` — distinct icon and filtering in the Langfuse UI
2. **Reasoning Between Calls**: LLM generation spans between tool calls show the agent's decision-making
3. **Tool Selection Patterns**: Which tools get called for which query types -- reveals tool description quality
4. **Error Handling**: Failed tool calls and the agent's recovery strategy
5. **Cost per Query**: Queries requiring many tool calls cost more tokens -- monitor the distribution
6. **Agent Entry Point**: Labs 05 and 09 use `as_type="agent"` on the top-level entry point, distinguishing the orchestrating agent from its child tool spans

### Langfuse UI Walkthrough

1. **Filter by lab-09 tag**: Sidebar -> Tracing -> Tags -> select `lab-09`
2. **Inspect tool calls**: Click trace -> expand child spans -> look for tool-named spans
3. **Check tool arguments**: Click a tool span -> Input tab shows the arguments passed
4. **Compare frameworks**: Add second tag filter (e.g., `pydantic-ai` vs `langgraph`) -> compare tool selection
5. **Score distribution**: Dashboard -> filter by `lab-09` -> `tool-selection-accuracy` chart

## MCP Best Practices

### Server Design

1. **One tool per function**: Each tool should do one thing well
2. **Descriptive names and docstrings**: The LLM reads these to decide when to use each tool
3. **Validate inputs**: Check argument types and ranges before executing
4. **Return strings**: All tool results should be human-readable strings
5. **Handle errors gracefully**: Return error messages as strings, don't raise exceptions
6. **Back with real data**: Connect to databases, APIs, or file systems -- avoid mocks in production

### Client Integration

1. **Tool discovery at startup**: List tools once, cache schemas for the session
2. **Schema formatting**: Convert MCP tool schemas to the format your LLM expects
3. **Timeout handling**: MCP calls can hang -- set reasonable timeouts
4. **Cleanup**: Always close MCP client sessions properly (use `async with`)

### Security

1. **Least privilege**: MCP servers should only expose tools the agent needs
2. **Input validation**: Never pass unsanitized tool arguments to system commands
3. **Audit trail**: Langfuse traces provide a complete audit log of all tool calls

## Further Reading

- [Lab 09: Tool Calling + MCP](labs-guide.md#lab-09-tool-calling--mcp) -- Hands-on lab with 3 frameworks
- [OpenAPI Spec](http://localhost:8001/openapi.json) -- MCP server tool documentation
- [MCP Specification](https://modelcontextprotocol.io) -- Official MCP documentation
- [Pydantic AI MCP Integration](https://ai.pydantic.dev/mcp/) -- Native MCP support
- [FastMCP](https://github.com/jlowin/fastmcp) -- Python MCP server framework
