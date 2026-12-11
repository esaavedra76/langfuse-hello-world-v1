"""
Lab 05 - Tool-Use Agent (LangGraph)

Research assistant that connects to a remote MCP server exposing calculator,
knowledge_lookup, and text_analyzer tools over streamable HTTP. Uses a manual
tool-calling loop with text-based TOOL: dispatch.

Requires: docker compose up -d mcp-tools-server
MCP Server: http://localhost:8002/mcp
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

_lab05_data = load_user_inputs("lab05_tool_use.json")
QUERIES = _lab05_data["queries"]
MCP_URL = os.getenv("MCP_TOOLS_SERVER_URL", "http://localhost:8002/mcp")

FRAMEWORK = "langgraph"
MAX_TOOL_ROUNDS = 8


# ── MCP helper ───────────────────────────────────────────────────────────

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


def _discover_tools() -> list:
    async def _do():
        async with Client(MCP_URL) as client:
            return await client.list_tools()
    try:
        return asyncio.run(_do())
    except Exception as e:
        print(f"  [WARNING] Could not connect to MCP server at {MCP_URL}: {e}")
        print(f"  [WARNING] Start it with: docker compose up -d mcp-tools-server")
        return []


MCP_TOOLS = _discover_tools()

_TOOL_PARAMS: dict[str, list[str]] = {}
for _t in MCP_TOOLS:
    props = (_t.input_schema or {}).get("properties", {})
    _TOOL_PARAMS[_t.name] = list(props.keys())

_BASE_PROMPT = load_prompt("lab05_research_assistant.txt")

_tool_lines = []
for _t in MCP_TOOLS:
    params = _TOOL_PARAMS.get(_t.name, [])
    sig = ", ".join(params) if params else ""
    _tool_lines.append(f"- {_t.name}({sig}): {_t.description or ''}")

SYSTEM_PROMPT = _BASE_PROMPT + """

STRICT RULES:
- For ANY math: you MUST call calculator. Do NOT compute in your head.
- For ANY tech topic info: you MUST call knowledge_lookup. Do NOT use your training data.
- For counting words/chars/sentences: you MUST call text_analyzer. Do NOT count yourself.
- You may call multiple tools one at a time. After each tool result, decide if you need another.

Available tools:
""" + "\n".join(_tool_lines) + """

To use a tool, reply with ONLY this line, nothing else: TOOL: tool_name(arg1, arg2)
When you have all the information, reply: ANSWER: your complete final answer

IMPORTANT: Your very first response MUST be a TOOL: call, not an answer."""


class ToolState(TypedDict):
    query: str
    messages: list
    tool_calls: list
    final_answer: str


def _parse_args(raw: str, tool_name: str) -> dict:
    if not raw or not raw.strip():
        return {}

    param_names = _TOOL_PARAMS.get(tool_name, [])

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

    parts = [a.strip().strip("'\"") for a in re.split(r''',\s*(?=(?:[^"']*["'][^"']*["'])*[^"']*$)''', raw)]
    args = {}
    if len(parts) > len(param_names) and param_names:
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
    match = re.match(r"(\w+)\((.+)\)", tool_line.strip(), re.DOTALL)
    if not match:
        return f"Could not parse tool call: {tool_line}"
    name = match.group(1)
    raw_args = match.group(2)
    args = _parse_args(raw_args, name)
    langfuse.update_current_span(input={"tool": name, "args": args})
    result = _call_mcp(name, args)
    langfuse.update_current_span(output=result)
    return result


@observe(name="tool-loop")
def tool_loop_node(state: ToolState) -> dict:
    messages = list(state["messages"])
    tool_calls = list(state.get("tool_calls") or [])
    content = traced_llm_call(messages)

    if "TOOL:" in content:
        tool_line = content.split("TOOL:", 1)[-1].split("\n")[0].strip()
        langfuse.update_current_span(
            metadata={"decision": "tool_call", "tool_line": tool_line, "round": len(tool_calls) + 1},
        )
        result = execute_tool(tool_line)
        tool_calls.append(tool_line)
        messages += [{"role": "assistant", "content": content},
                     {"role": "user", "content": f"Tool result: {result}"}]
        return {"messages": messages, "tool_calls": tool_calls}
    if "ANSWER:" in content:
        return {"final_answer": content.split("ANSWER:", 1)[-1].strip(),
                "messages": messages + [{"role": "assistant", "content": content}]}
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


@observe(name="tool-use-agent", as_type="agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(input=query, metadata={"pattern": "tool-use", "framework": FRAMEWORK})
    t0 = time.perf_counter()
    result = tool_agent.invoke({
        "query": query,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": query}],
        "tool_calls": [], "final_answer": "",
    })
    elapsed = time.perf_counter() - t0
    tools_used = result.get("tool_calls") or []
    answer = result.get("final_answer") or "(no answer)"
    tool_names = [m.group(1) for t in tools_used if (m := re.match(r"(\w+)\(", t))]
    score_trace("tool-usage", 1.0 if tools_used else 0.0,
                comment="Agent used tools" if tools_used else "No tools used")
    score_trace("tool-count", float(len(tools_used)),
                comment=f"Sequence: {' -> '.join(tool_names)}" if tool_names else "No tools")
    langfuse.update_current_span(
        output=answer,
        metadata={"tools_called": tools_used, "tool_count": len(tools_used), "tool_time_s": round(elapsed, 2)},
    )
    return answer


if __name__ == "__main__":
    print_header(5, "Tool-Use Agent", FRAMEWORK)
    for i, query in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)}")
        print(f"  Input: {query}")
        with propagate_attributes(tags=["lab-05", "tool-use", FRAMEWORK], metadata={"pattern": "tool-use"}):
            with Timer("answer"):
                answer = answer_query(query)
        print_result("Answer", answer)
    print_footer()
