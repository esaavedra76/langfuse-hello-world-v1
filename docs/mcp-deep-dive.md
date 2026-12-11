# Model Context Protocol (MCP) Deep Dive

## What is MCP

The Model Context Protocol (MCP) is an open standard created by Anthropic for connecting LLM-powered agents to external tools, resources, and data sources. It decouples tool implementation from agent logic, allowing any compliant agent to discover and use any compliant server's capabilities without custom integration code.

The analogy is USB for AI: just as USB provides a universal plug-and-play interface for peripherals, MCP provides a universal interface for AI tool connectivity. A tool provider implements an MCP server once, and every MCP-compatible agent can use it immediately.

Key properties:

- **Open standard** — specification is public, any framework can implement it
- **Language-agnostic** — servers and clients can be written in any language
- **Decoupled** — tool authors and agent authors work independently
- **Discoverable** — agents query servers at runtime to learn available tools

## Protocol Architecture

MCP follows a client-server model:

```
MCP Client (agent)  <──JSON-RPC 2.0──>  MCP Server (tools/resources)
```

The **MCP Client** lives inside (or alongside) the agent. It connects to one or more MCP Servers, discovers their capabilities, and invokes tools or reads resources on behalf of the agent.

The **MCP Server** exposes tools, resources, and prompts. It handles incoming JSON-RPC requests, executes the requested operation, and returns results.

All communication uses **JSON-RPC 2.0** as the message format. Every request is a JSON object with `jsonrpc`, `method`, `params`, and `id` fields; every response contains either a `result` or an `error`.

![MCP Architecture](images/mcp-architecture.svg)

### Capability Negotiation

The following handshake applies to legacy protocol versions. MCP 2026-07-28 uses stateless HTTP requests with an `MCP-Protocol-Version` header. FastMCP handles protocol negotiation for the labs. [MCP 2026-07-28 specification announcement](https://blog.modelcontextprotocol.io/posts/2026-07-28/)

During initialization, client and server exchange capability declarations:

1. Client sends `initialize` with its supported capabilities
2. Server responds with its capabilities (tools, resources, prompts)
3. Client sends `initialized` notification to confirm
4. Normal operation begins

This handshake ensures both sides know what the other supports before any tool calls are made.

## Core Concepts

### Tools

Tools are functions the server exposes for agents to call. Each tool has:

- **Name** — unique identifier (e.g., `list_sensors`, `calculator`)
- **Description** — natural language explanation the LLM uses to decide when to call it
- **Input schema** — JSON Schema defining expected parameters and types
- **Output** — string content returned to the agent

The agent decides when and how to call tools based on their descriptions and the current conversation context. The server has no control over when its tools are invoked; it simply exposes them and handles incoming calls.

Discovery flow:

```
Client ──> tools/list ──> Server
Client <── [{name, description, inputSchema}, ...] <── Server
```

Invocation flow:

```
Client ──> tools/call {name, arguments} ──> Server
Client <── {content: [{type: "text", text: "..."}]} <── Server
```

### Resources

Resources are data the server exposes for context enrichment. Unlike tools, reading a resource has no side effects — it is a pure data retrieval operation.

Each resource is identified by a URI:

- `file:///path/to/document.txt` — file system resources
- `db://sensors/temperature` — database records
- `api://weather/current` — API-backed data

Resources can be **static** (listed upfront via `resources/list`) or **dynamic** (resolved via URI templates). Agents can read resources to gather context before making decisions or tool calls.

### Prompts

Prompts are reusable prompt templates served by the MCP server. They enable prompt management at the server level rather than hardcoding prompts in agent code.

Each prompt has:

- **Name** — identifier for the template
- **Description** — what the prompt is for
- **Arguments** — parameterized slots the client fills in

This allows prompt versioning, A/B testing, and centralized management without changing agent code.

## Transport Layers

MCP defines how messages travel between client and server through transport layers. The protocol is transport-agnostic; the same JSON-RPC messages work over any supported transport.

### stdio

Standard input/output transport. The MCP server runs as a subprocess of the client, and communication happens over stdin/stdout pipes.

- **Simplest setup** — no network configuration needed
- **Local-only** — server must run on the same machine as the client
- **Used by** Claude Desktop, IDE integrations (VS Code, Cursor), CLI tools
- **Startup**: client spawns the server process and writes/reads JSON-RPC messages via pipes

```
Agent Process
  └── spawns ──> MCP Server Process
       stdin  <── JSON-RPC requests
       stdout ──> JSON-RPC responses
```

### Streamable HTTP (formerly SSE)

HTTP-based transport that supports remote servers and network deployment.

- **Remote-capable** — server can run anywhere reachable over HTTP
- **POST for requests** — client sends JSON-RPC requests via HTTP POST
- **Optional SSE for streaming** — server can stream responses via Server-Sent Events
- **Stateless or stateful** — supports both session-based and sessionless modes

```
Agent ──HTTP POST──> https://server:8001/mcp
Agent <──200 JSON──< (single response)
   or
Agent <──SSE stream──< (streaming response)
```

**This is the transport used in this project** — both MCP servers expose `/mcp` endpoints over HTTP, accessible from any container or host on the Docker network.

> **Note:** The earlier "HTTP+SSE" transport (separate SSE endpoint for server-to-client messages) has been superseded by Streamable HTTP. The new transport uses a single HTTP endpoint and is simpler to deploy.

## MCP in This Project

### Infrastructure

```bash
docker compose up -d
```

Two real MCP servers run in Docker alongside the main application stack:

| Server | Port | Purpose | Tools | Backend |
|--------|------|---------|-------|---------|
| mcp-server | 8001 | IoT sensor data | 8 tools (list_sensors, get_latest_reading, aggregate, anomaly detection, etc.) | MongoDB |
| mcp-tools-server | 8002 | Research tools | 3 tools (calculator, knowledge_lookup, text_analyzer) | In-memory |

Both servers are built with [FastMCP](https://github.com/jlowin/fastmcp), a Python framework that simplifies MCP server development. FastMCP handles the JSON-RPC protocol layer, transport setup, and tool registration so developers focus on tool logic.

### MCP Server — IoT Sensors (Port 8001)

The primary MCP server provides rich IoT sensor data access backed by MongoDB.

**Data:**
- 13 sensors across 4 locations (warehouse, office, greenhouse, server-room)
- 30 days of synthetic measurements (~35k records)
- Sensor types: temperature, humidity, pressure, CO2, light, soil_moisture

**Tools (8):**

| Tool | Description |
|------|-------------|
| `list_sensors` | List all sensors, optionally filtered by location or type |
| `get_sensor_info` | Get metadata for a specific sensor |
| `get_latest_reading` | Get the most recent reading from a sensor |
| `query_measurements` | Query historical measurements with time range and limit |
| `aggregate_measurements` | Compute min/max/avg/count over a time range |
| `compare_sensors` | Compare readings across multiple sensors |
| `detect_anomalies` | Find anomalous readings using statistical thresholds |
| `get_sensor_summary` | Get a full summary for a sensor (info + stats + latest) |

This server is the backbone of Lab 09 (Tool Calling + MCP), where agents issue multi-step queries that chain several tools together to answer complex questions about sensor data.

### MCP Tools Server — Research (Port 8002)

A lightweight MCP server with three general-purpose tools for research and analysis tasks.

**Tools (3):**

| Tool | Description |
|------|-------------|
| `calculator` | Safe mathematical expression evaluator |
| `knowledge_lookup` | Lookup from a 5-topic knowledge base (quantum computing, climate change, artificial intelligence, space exploration, renewable energy) |
| `text_analyzer` | Text analysis returning word count, character count, sentence count, and average word length |

This server is used by Lab 05 (Tool Use), where agents learn to select and call the right tool for a given research query.

## Framework Integration

Each of the three agent frameworks in this project integrates with MCP differently, reflecting their design philosophies.

### Pydantic AI (Native MCP)

Pydantic AI has first-class MCP support. The framework handles discovery, invocation, and tracing automatically.

```python
from pydantic_ai.mcp import MCPToolset

mcp_server = MCPToolset("http://localhost:8001/mcp")
agent = Agent(model, toolsets=[mcp_server])

async with agent:
    result = await agent.run(query)
```

How it works:

1. `MCPToolset` creates a client pointing at the server URL
2. `async with agent` connects to the server and calls `tools/list` to discover available tools
3. Discovered tools appear as native Pydantic AI tools — the agent sees them alongside any locally defined tools
4. When the agent calls a tool, Pydantic AI routes the call to the MCP server via JSON-RPC
5. OTEL auto-traces each tool call as a span with input/output

This is the most ergonomic integration: zero boilerplate for tool discovery and invocation.

### LangGraph (Manual HTTP)

LangGraph does not have built-in MCP support, so integration is manual via HTTP calls to the JSON-RPC endpoint.

```python
def _call_mcp(tool_name: str, args: dict) -> str:
    resp = requests.post(MCP_URL, json={
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": args},
        "id": 1,
    })
    return resp.json()["result"]["content"][0]["text"]
```

Tool dispatch happens in a dedicated function decorated for Langfuse tracing:

```python
@observe(name="execute-tool", as_type="tool")
def execute_tool(tool_name: str, tool_args: dict) -> str:
    return _call_mcp(tool_name, tool_args)
```

This approach gives full control over error handling, retries, and response parsing. The trade-off is more boilerplate code and manual tool schema management.

### smolagents (Wrapper Functions)

smolagents uses `@tool` decorated wrapper functions that internally call the MCP server.

```python
@tool
def list_sensors(location: str) -> str:
    """List all IoT sensors at a location.

    Args:
        location: Location name to filter by
    """
    return _call_mcp("list_sensors", {"location": location})
```

Each MCP tool gets a Python wrapper with:

- A docstring the agent uses for tool selection (smolagents reads these at runtime)
- Typed parameters matching the MCP tool's input schema
- An internal call to `_call_mcp()` for the actual JSON-RPC invocation

smolagents auto-traces tool calls via OTEL, so each wrapper invocation appears as a span in Langfuse.

## Langfuse Observability

MCP tool calls generate rich observability data when combined with Langfuse tracing. This section covers how tool-calling traces are structured and what to look for.

### Observation Types for Tool Calling

| Function | as_type | Example |
|----------|---------|---------|
| Tool dispatch | `"tool"` | `@observe(name="execute-tool", as_type="tool")` |
| Agent entry point | `"agent"` | `@observe(name="tool-use-agent", as_type="agent")` |
| LLM reasoning | `"generation"` | `@observe(as_type="generation")` via `traced_llm_call()` |
| Routing decisions | span (default) | `@observe(name="should_continue")` |

The `as_type` parameter controls how the observation appears in the Langfuse UI:

- **tool** observations show input arguments and return values with a tool icon
- **generation** observations display token counts, model info, and cost estimates
- **agent** observations serve as the top-level container grouping all child spans

### Key Scores

Scores are attached to traces to quantify agent performance:

| Score | Type | Description |
|-------|------|-------------|
| `tool-count` | NUMERIC | Number of tool calls per query |
| `tool-selection-accuracy` | NUMERIC 0-1 | Did the agent pick the right tools for the query? |
| `answer-quality` | NUMERIC 0-1 | Quality of the final synthesized answer |

These scores enable filtering and comparison across traces in the Langfuse dashboard — for example, finding queries where the agent made excessive tool calls or selected irrelevant tools.

### What to Look For in Langfuse

When reviewing MCP-based agent traces in the Langfuse UI:

- **Tool call spans**: each MCP invocation appears as a child span with the tool name, input arguments, and returned content
- **Reasoning between calls**: LLM generation spans between tool calls show the agent's chain of thought — why it chose a particular tool next
- **Tool selection patterns**: across many traces, observe which tools are called for which query types to validate agent behavior
- **Error handling**: failed tool calls (server errors, invalid arguments) and whether the agent recovers gracefully
- **Cost per query**: aggregate token usage across all generation spans plus tool call overhead to understand the cost of complex multi-tool queries
- **Latency breakdown**: identify whether time is spent in LLM reasoning or tool execution to optimize the right bottleneck

## Labs Using MCP

| Lab | MCP Server | Pattern | What It Does |
|-----|------------|---------|--------------|
| 05 | mcp-tools-server (8002) | Tool Use | Research queries using calculator, knowledge lookup, text analysis |
| 09 | mcp-server (8001) | Tool Calling + MCP | IoT sensor queries across 8 tools with multi-step reasoning |

Both labs demonstrate the full MCP lifecycle: tool discovery, agent-driven tool selection, multi-step tool chaining, and observability through Langfuse.

## MCP vs A2A: When to Use Which

MCP and A2A (Agent-to-Agent) are complementary protocols that serve different purposes:

| Aspect | MCP | A2A |
|--------|-----|-----|
| **Purpose** | Connect agents to tools | Connect agents to agents |
| **Communication** | Agent -> Tool (one-way invocation) | Agent <-> Agent (bidirectional tasks) |
| **Protocol** | JSON-RPC 2.0 | REST HTTP (task lifecycle) |
| **State** | Stateless tool calls | Stateful task lifecycle (submitted -> working -> completed) |
| **Discovery** | Tool schemas via `tools/list` | Agent Cards with capabilities |
| **Granularity** | Fine-grained function calls | Coarse-grained task delegation |
| **Use when** | Agent needs external data/actions | Agent needs another agent's expertise |

**Rule of thumb:** If the operation is a function call (get data, compute something, perform an action), use MCP. If the operation requires another agent to plan, reason, and produce a result, use A2A.

In practice, the two protocols compose naturally: an A2A agent that receives a task may internally use MCP tools to fulfill it.

## Best Practices

1. **Design tools to be composable** — small, focused tools that agents can chain together are more flexible than monolithic tools that try to do everything
2. **Provide clear descriptions** — the LLM uses tool descriptions to decide what to call; vague descriptions lead to poor tool selection
3. **Validate inputs server-side** — never trust agent-generated arguments; validate types, ranges, and required fields before executing
4. **Return structured results** — consistent output format helps the LLM reason about results and chain subsequent calls
5. **Use typed schemas** — JSON Schema for all tool parameters with descriptions, types, enums, and defaults
6. **Handle errors gracefully** — return descriptive error messages, not stack traces; the agent needs to understand what went wrong to recover
7. **Log tool calls** — every MCP call should be traceable in Langfuse for debugging, performance analysis, and cost tracking
8. **Keep tools stateless** — each tool call should be independent; rely on the agent (or external storage) for state management
9. **Version your servers** — as tool interfaces evolve, maintain backward compatibility or use capability negotiation to handle differences
10. **Test tools in isolation** — MCP tools should be testable without an agent by sending raw JSON-RPC requests

## Further Reading

- [MCP Specification](https://modelcontextprotocol.io/specification) — the full protocol specification
- [MCP GitHub](https://github.com/modelcontextprotocol) — reference implementations and SDKs
- [Tool Calling Guide](mcp-tool-calling-guide.md) — practical hands-on integration guide for this project
