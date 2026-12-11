"""
Lab 09 - Tool Calling + MCP (LangGraph)

IoT sensor monitoring agent that connects to a remote MCP server (FastMCP +
MongoDB) via streamable HTTP. Uses LangGraph StateGraph with a manual
tool-calling loop. Tool calls are parsed from LLM text output and dispatched
to the MCP server.

Requires: docker compose up -d mcp-server mongodb
MCP Server: http://localhost:8001/mcp
"""

import sys, os, re, time, asyncio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from prompt_loader import load_prompt, load_user_inputs
from fastmcp import Client

_lab09_data = load_user_inputs("lab09_tool_calling_mcp.json")
QUERIES = [q["query"] for q in _lab09_data["queries"]]
EXPECTED_TOOLS = {q["query"]: q["expected_tools"] for q in _lab09_data["queries"]}
MCP_URL = os.getenv("MCP_SERVER_URL") or _lab09_data.get("mcp_server_url", "http://localhost:8001/mcp")

FRAMEWORK = "langgraph"
MAX_TOOL_ROUNDS = 10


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


def _discover_tools() -> list:
    """Discover available tools from the MCP server at startup."""
    async def _do():
        async with Client(MCP_URL) as client:
            return await client.list_tools()
    try:
        return asyncio.run(_do())
    except Exception as e:
        print(f"  [WARNING] Could not connect to MCP server at {MCP_URL}: {e}")
        print(f"  [WARNING] Start it with: docker compose up -d mcp-server mongodb")
        return []


# Discover tools and build the system prompt dynamically
MCP_TOOLS = _discover_tools()

# Build tool schema lookup for positional arg mapping
_TOOL_PARAMS: dict[str, list[str]] = {}
for _t in MCP_TOOLS:
    props = (_t.input_schema or {}).get("properties", {})
    _TOOL_PARAMS[_t.name] = list(props.keys())

# Build system prompt with tool-calling instructions
_BASE_PROMPT = load_prompt("lab09_mcp_agent.txt")
_tool_lines = []
for _t in MCP_TOOLS:
    params = _TOOL_PARAMS.get(_t.name, [])
    sig = ", ".join(params) if params else ""
    _tool_lines.append(f"  TOOL: {_t.name}({sig})")

SYSTEM_PROMPT = _BASE_PROMPT + "\n\nTo use a tool reply EXACTLY with one of:\n"
SYSTEM_PROMPT += "\n".join(_tool_lines)
SYSTEM_PROMPT += "\n\nWhen you have the final answer reply: ANSWER: your complete answer"


class ToolState(TypedDict):
    query: str
    messages: list
    tool_calls: list
    final_answer: str


# ── Tool parsing & dispatch ──────────────────────────────────────────────

def _parse_args(raw: str, tool_name: str) -> dict:
    """Parse tool arguments from text. Supports key=value and positional formats."""
    if not raw or not raw.strip():
        return {}

    param_names = _TOOL_PARAMS.get(tool_name, [])

    # Try key=value format: split on known-param boundaries so commas inside
    # values (e.g. sensor_ids=a,b, hours_back=24) don't break the split.
    if "=" in raw and param_names:
        pattern = r",\s*(?=" + "|".join(re.escape(p) + r"\s*=" for p in param_names) + ")"
        parts = re.split(pattern, raw)
        args = {}
        for part in parts:
            if "=" in part:
                k, v = part.split("=", 1)
                args[k.strip()] = v.strip().strip("'\"")
        if args:
            return args

    # Fallback: positional args — map to parameter names by order
    parts = [a.strip().strip("'\"") for a in re.split(r''',\s*(?=(?:[^"']*["'][^"']*["'])*[^"']*$)''', raw)]
    args = {}
    if len(parts) > len(param_names) and param_names:
        # More args than params — first param likely contains commas (e.g. sensor_ids)
        excess = len(parts) - len(param_names)
        args[param_names[0]] = ",".join(parts[: excess + 1])
        for i, val in enumerate(parts[excess + 1 :], 1):
            if i < len(param_names):
                args[param_names[i]] = val
    else:
        for i, val in enumerate(parts):
            if i < len(param_names):
                args[param_names[i]] = val
            else:
                args[f"arg{i}"] = val
    return args


@observe(name="execute-tool", as_type="tool")
def execute_tool(tool_line: str) -> str:
    """Parse a TOOL: line and dispatch to the MCP server."""
    # No-args case
    match_no_args = re.match(r"(\w+)\(\s*\)", tool_line.strip())
    match = re.match(r"(\w+)\((.+)\)", tool_line.strip(), re.DOTALL)

    if match_no_args and not match:
        name = match_no_args.group(1)
        langfuse.update_current_span(input={"tool": name, "args": {}})
        result = _call_mcp(name, {})
        langfuse.update_current_span(output=result)
        return result

    if not match:
        return f"Could not parse tool call: {tool_line}"

    name = match.group(1)
    raw_args = match.group(2)
    args = _parse_args(raw_args, name)
    langfuse.update_current_span(input={"tool": name, "args": args})
    result = _call_mcp(name, args)
    langfuse.update_current_span(output=result)
    return result


# ── Graph nodes ──────────────────────────────────────────────────────────

@observe(name="tool-loop")
def tool_loop_node(state: ToolState) -> dict:
    messages = list(state["messages"])
    tool_calls = list(state.get("tool_calls") or [])
    content = traced_llm_call(messages)

    if "ANSWER:" in content:
        return {"final_answer": content.split("ANSWER:", 1)[-1].strip(),
                "messages": messages + [{"role": "assistant", "content": content}]}
    if "TOOL:" in content:
        tool_line = content.split("TOOL:", 1)[-1].split("\n")[0].strip()
        result = execute_tool(tool_line)
        tool_calls.append(tool_line)
        messages += [{"role": "assistant", "content": content},
                     {"role": "user", "content": f"Tool result: {result}"}]
        return {"messages": messages, "tool_calls": tool_calls}
    return {"final_answer": content, "messages": messages + [{"role": "assistant", "content": content}]}


@observe(name="should_continue")
def should_continue(state: ToolState) -> str:
    tool_calls = len(state.get("tool_calls") or [])
    if state.get("final_answer"):
        result = END
    elif tool_calls >= MAX_TOOL_ROUNDS:
        result = END
    else:
        result = "tool_loop"
    langfuse.update_current_span(
        output=result,
        metadata={"has_final_answer": bool(state.get("final_answer")), "tool_calls": tool_calls},
    )
    return result


graph = StateGraph(ToolState)
graph.add_node("tool_loop", tool_loop_node)
graph.add_edge(START, "tool_loop")
graph.add_conditional_edges("tool_loop", should_continue, {"tool_loop": "tool_loop", END: END})
tool_agent = graph.compile()


# ── Agent entry point ────────────────────────────────────────────────────

@observe(name="tool-calling-mcp", as_type="agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(input=query, metadata={"pattern": "tool-calling-mcp", "framework": FRAMEWORK})
    t0 = time.perf_counter()
    result = tool_agent.invoke({
        "query": query,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": query}],
        "tool_calls": [], "final_answer": "",
    })
    elapsed = time.perf_counter() - t0
    tools_used = result.get("tool_calls") or []
    answer = result.get("final_answer") or "(no answer)"

    # Extract tool names from the raw tool_calls lines
    tool_names = []
    for tc in tools_used:
        m = re.match(r"(\w+)\(", tc)
        if m:
            tool_names.append(m.group(1))

    # Score: tool-count
    score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tool_names}")

    # Score: tool-selection-accuracy
    expected = EXPECTED_TOOLS.get(query, [])
    if expected:
        matched = sum(1 for t in expected if t in tool_names)
        accuracy = matched / len(expected)
    else:
        accuracy = 1.0 if tool_names else 0.0
    score_trace("tool-selection-accuracy", round(accuracy, 2),
                comment=f"Expected: {expected}, Used: {tool_names}")

    # Score: answer-quality
    score_trace("answer-quality", 1.0 if tool_names else 0.5,
                comment="Tools used for answer" if tool_names else "No tools used")

    langfuse.update_current_span(
        output=answer,
        metadata={"tools_called": tool_names, "tool_count": len(tools_used), "tool_time_s": round(elapsed, 2)},
    )
    return answer


if __name__ == "__main__":
    print_header(9, "Tool Calling + MCP", FRAMEWORK)
    for i, query in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)}")
        print(f"  Input: {query}")
        with propagate_attributes(tags=["lab-09", "tool-calling", "mcp", FRAMEWORK], metadata={"pattern": "tool-calling-mcp"}):
            with Timer("answer"):
                answer = answer_query(query)
        print_result("Answer", answer)
    print_footer()
