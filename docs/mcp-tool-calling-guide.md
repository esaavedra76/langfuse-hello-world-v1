# MCP & Advanced Tool Calling Guide

A practical guide to the Model Context Protocol (MCP) and advanced tool calling patterns for agentic applications, with Langfuse observability.

## What is MCP?

The **Model Context Protocol (MCP)** is an open standard created by Anthropic for connecting AI models to external tools and data sources. It decouples tool definition (servers) from tool consumption (clients), enabling:

- **Tool providers** to expose capabilities without knowing which model will use them
- **Model clients** to discover and call tools dynamically at runtime
- **Standardized communication** via JSON-RPC over stdio or SSE transport

### MCP Architecture

```
┌─────────────┐     JSON-RPC     ┌─────────────┐
│  MCP Client  │ ◄──────────────► │  MCP Server  │
│  (LLM Agent) │   stdio / SSE   │  (Tool Host)  │
└─────────────┘                  └─────────────┘
       │                                │
       ├── List available tools         ├── Expose tool schemas
       ├── Call tool with arguments     ├── Validate arguments
       └── Receive tool results         └── Execute and return
```

### Key Concepts

| Concept | Description |
|---------|-------------|
| **MCP Server** | Process that exposes tools via the MCP protocol. Defined using `fastmcp` or the `mcp` SDK. |
| **MCP Client** | Process that connects to an MCP server, discovers tools, and invokes them on behalf of an LLM agent. |
| **Tool Schema** | JSON schema describing a tool's name, description, and parameters. Auto-generated from function signatures and docstrings. |
| **Transport** | Communication layer: `stdio` (subprocess, most common for local) or `SSE` (HTTP, for remote servers). |
| **Resources** | MCP can also expose data resources (files, database content) — not just tools. |
| **Prompts** | MCP servers can expose prompt templates that clients can use. |

## MCP in This Project

Lab 09 demonstrates MCP tool calling across three frameworks:

| Framework | MCP Integration | How It Works |
|-----------|----------------|--------------|
| **Pydantic AI** | Native (built-in) | `MCPServerStdio` in agent config; tools auto-discovered |
| **LangGraph** | Manual (via `mcp` SDK) | Async client session; tool schemas formatted for LLM |
| **smolagents** | Adapter pattern | MCP tools wrapped as `@tool` functions at startup |

### The MCP Server (`mcp_server.py`)

The lab includes a standalone MCP server exposing 8 tools:

```python
from fastmcp import FastMCP

mcp = FastMCP("lab09-tools")

@mcp.tool()
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression."""
    return str(eval(expression, {"__builtins__": {}}, safe_math))

@mcp.tool()
def lookup_knowledge(topic: str) -> str:
    """Look up a topic in the knowledge base."""
    return KNOWLEDGE_BASE.get(topic, f"Not found. Available: {list(KNOWLEDGE_BASE)}")

# ... 6 more tools: analyze_text, convert_units, get_current_date,
#     format_data, search_documents, validate_json

if __name__ == "__main__":
    mcp.run()  # Starts MCP server on stdio
```

### Using MCP with Pydantic AI

Pydantic AI has native MCP support via `pydantic-ai[mcp]`:

```python
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPServerStdio

# Connect to MCP server as a subprocess
server = MCPServerStdio("python", ["labs/lab09_tool_calling_mcp/mcp_server.py"])

agent = Agent(model, mcp_servers=[server])

async with agent.run_mcp_servers():
    result = await agent.run("Calculate 15% of 2500")
```

The agent automatically discovers all tools exposed by the MCP server and can call them during its reasoning loop.

### Using MCP with LangGraph (Manual)

LangGraph doesn't have native MCP support. Use the `mcp` SDK directly:

```python
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def get_mcp_tools():
    server = StdioServerParameters(command="python", args=["mcp_server.py"])
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            return tools
```

Then format the tool schemas for your LLM and dispatch calls manually.

### Using MCP with smolagents (Adapter)

smolagents doesn't have native MCP support. Use an adapter pattern:

```python
# At startup: discover MCP tools and create @tool wrappers
for mcp_tool in mcp_tools:
    @tool
    def wrapper(**kwargs):
        """..."""  # Generated from MCP tool schema
        return mcp_client.call_tool(mcp_tool.name, kwargs)
```

## Advanced Tool Calling Patterns

### 1. Tool Chaining

One tool's output feeds into another tool's input:

```
Query: "Calculate 15% of 2500, convert to EUR"
→ calculate("2500 * 0.15") → "375"
→ convert_units(375, "USD", "EUR") → "345 EUR"
```

**Langfuse observation**: Two tool call spans in sequence; the agent's reasoning between them shows the chain logic.

### 2. Parallel Tool Calls

Multiple independent tools called simultaneously:

```
Query: "What is Docker and what's today's date?"
→ lookup_knowledge("docker") ‖ get_current_date()
```

**Langfuse observation**: Two tool spans with overlapping timing (in async frameworks).

### 3. Tool Selection from Large Registry

With 8+ tools, the agent must select the right subset:

```
Query: "Analyze the text for keywords" → analyze_text() (NOT calculate, NOT convert_units)
```

**Langfuse observation**: `tool-selection-accuracy` score tracks whether the correct tools were chosen.

### 4. Error Recovery

When a tool call fails, the agent should retry or use an alternative:

```
calculate("sqrt(-1)") → "Error: math domain error"
→ Agent reasons: "sqrt of negative number; let me reformulate..."
→ calculate("abs(-1) ** 0.5") → "1.0"
```

**Langfuse observation**: Failed tool call visible in trace; retry pattern shows adaptation.

## Langfuse Observability for Tool Calling

### Key Scores

| Score | Type | What It Measures |
|-------|------|-----------------|
| `tool-count` | NUMERIC | Total number of tool calls per query |
| `tool-selection-accuracy` | NUMERIC (0-1) | Were the right tools selected? |
| `answer-quality` | NUMERIC (0-1) | Quality of the final synthesized answer |
| `mcp-discovery` | BOOLEAN | Did the agent successfully discover MCP tools? |

### What to Look For in Langfuse

1. **Tool Call Spans**: Each tool invocation appears as a child span with input arguments and return value
2. **Reasoning Between Calls**: LLM generation spans between tool calls show the agent's decision-making
3. **Tool Selection Patterns**: Which tools get called for which query types — reveals tool description quality
4. **Error Handling**: Failed tool calls and the agent's recovery strategy
5. **Cost per Query**: Queries requiring many tool calls cost more tokens — monitor the distribution

### Langfuse UI Walkthrough

1. **Filter by lab-09 tag**: Sidebar → Tracing → Tags → select `lab-09`
2. **Inspect tool calls**: Click trace → expand child spans → look for tool-named spans
3. **Check tool arguments**: Click a tool span → Input tab shows the arguments passed
4. **Compare frameworks**: Add second tag filter (e.g., `pydantic-ai` vs `langgraph`) → compare tool selection
5. **Score distribution**: Dashboard → filter by `lab-09` → `tool-selection-accuracy` chart

## MCP Best Practices

### Server Design

1. **One tool per function**: Each tool should do one thing well
2. **Descriptive names and docstrings**: The LLM reads these to decide when to use each tool
3. **Validate inputs**: Check argument types and ranges before executing
4. **Return strings**: All tool results should be human-readable strings
5. **Handle errors gracefully**: Return error messages as strings, don't raise exceptions

### Client Integration

1. **Tool discovery at startup**: List tools once, cache schemas for the session
2. **Schema formatting**: Convert MCP tool schemas to the format your LLM expects
3. **Timeout handling**: MCP calls can hang — set reasonable timeouts
4. **Cleanup**: Always close MCP client sessions properly (use `async with`)

### Security

1. **Least privilege**: MCP servers should only expose tools the agent needs
2. **Input validation**: Never pass unsanitized tool arguments to system commands
3. **Sandbox execution**: Use `eval()` only with restricted `__builtins__`
4. **Audit trail**: Langfuse traces provide a complete audit log of all tool calls

## RAG as a Tool Calling Pattern

RAG can be modeled as a tool-calling pattern where the retrieval step is a tool:

```python
@agent.tool_plain
def search_documents(query: str) -> str:
    """Search the knowledge base for relevant documents."""
    results = bm25_search(query, documents, top_k=3)
    return "\n\n".join(f"[{r['id']}] {r['content']}" for r in results)
```

This makes RAG composable with other tools — the agent can search for information AND calculate, convert units, etc. in the same conversation.

## Further Reading

- [Lab 09: Tool Calling + MCP](labs-guide.md#lab-09-tool-calling--mcp) — Hands-on lab with 3 frameworks
- [Lab 08: RAG Agent](labs-guide.md#lab-08-rag-agent) — RAG as a retrieval tool pattern
- [MCP Specification](https://modelcontextprotocol.io) — Official MCP documentation
- [Pydantic AI MCP Integration](https://ai.pydantic.dev/mcp/) — Native MCP support
- [FastMCP](https://github.com/jlowin/fastmcp) — Python MCP server framework
