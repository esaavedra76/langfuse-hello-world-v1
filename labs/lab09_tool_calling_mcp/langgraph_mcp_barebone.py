"""
Lab 09 - Tool Calling + MCP (LangGraph) [BAREBONE]

IoT sensor monitoring agent that connects to a remote MCP server via
streamable HTTP. Self-contained script — no imports from shared modules.

Uses LangGraph StateGraph with raw LLM calls. Tool calls are parsed from
LLM text output and dispatched to the MCP server.

Requires: docker compose up -d mcp-server mongodb
MCP Server: http://localhost:8001/mcp
"""

import os, sys, re, time, asyncio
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
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

import requests
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from fastmcp import Client

# -- Config -------------------------------------------------------------------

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

_TOOL_PARAMS: dict[str, list[str]] = {}
for _t in MCP_TOOLS:
    props = (_t.input_schema or {}).get("properties", {})
    _TOOL_PARAMS[_t.name] = list(props.keys())

_BASE_PROMPT = _load_prompt("lab09_mcp_agent", (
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

_tool_lines = []
for _t in MCP_TOOLS:
    params = _TOOL_PARAMS.get(_t.name, [])
    sig = ", ".join(params) if params else ""
    _tool_lines.append(f"  TOOL: {_t.name}({sig})")

SYSTEM_PROMPT = _BASE_PROMPT + "\n\nTo use a tool reply EXACTLY with one of:\n"
SYSTEM_PROMPT += "\n".join(_tool_lines)
SYSTEM_PROMPT += "\n\nWhen you have the final answer reply: ANSWER: your complete answer"

# -- LLM helpers --------------------------------------------------------------

def call_llm(messages, max_tokens=2048, temperature=0.7):
    if _PROVIDER == "gcp":
        api_key = os.environ["GEMINI_API_KEY"]
        contents, sys_parts = [], []
        for msg in messages:
            if msg["role"] == "system":
                sys_parts.append({"text": msg["content"] if isinstance(msg["content"], str) else str(msg["content"])})
                continue
            parts = []
            c = msg.get("content", "")
            if isinstance(c, str):
                parts.append({"text": c})
            if parts:
                contents.append({"role": "model" if msg["role"] == "assistant" else "user", "parts": parts})
        body = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}}
        if sys_parts:
            body["systemInstruction"] = {"parts": sys_parts}
        resp = requests.post(
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/{MODEL}:generateContent?key={api_key}",
            json=body, headers={"Content-Type": "application/json"}, timeout=300,
        )
        resp.raise_for_status()
        return "".join(p.get("text", "") for p in resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", []))
    # Default: Ollama native API
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": messages, "think": False, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }, timeout=300)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
        metadata={"provider": _PROVIDER},
    )
    content = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content)
    return content


# -- Scoring ------------------------------------------------------------------

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# -- Tool parsing & dispatch --------------------------------------------------

def _parse_args(raw: str, tool_name: str) -> dict:
    """Parse tool arguments. Supports key=value and positional formats."""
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
    """Parse a TOOL: line and dispatch to the MCP server."""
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


# -- Graph state & nodes ------------------------------------------------------

class ToolState(TypedDict):
    query: str
    messages: list
    tool_calls: list
    final_answer: str


@observe(name="tool-loop")
def tool_loop_node(state: ToolState) -> dict:
    messages = list(state["messages"])
    tool_calls = list(state.get("tool_calls") or [])
    content = traced_llm_call(messages)

    if "ANSWER:" in content:
        return {
            "final_answer": content.split("ANSWER:", 1)[-1].strip(),
            "messages": messages + [{"role": "assistant", "content": content}],
        }
    if "TOOL:" in content:
        tool_line = content.split("TOOL:", 1)[-1].split("\n")[0].strip()
        result = execute_tool(tool_line)
        tool_calls.append(tool_line)
        messages += [
            {"role": "assistant", "content": content},
            {"role": "user", "content": f"Tool result: {result}"},
        ]
        return {"messages": messages, "tool_calls": tool_calls}
    return {
        "final_answer": content,
        "messages": messages + [{"role": "assistant", "content": content}],
    }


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


# -- Agent entry point --------------------------------------------------------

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

    tool_names = []
    for tc in tools_used:
        m = re.match(r"(\w+)\(", tc)
        if m:
            tool_names.append(m.group(1))

    score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tool_names}")

    expected = EXPECTED_TOOLS.get(query, [])
    if expected:
        matched = sum(1 for t in expected if t in tool_names)
        accuracy = matched / len(expected)
    else:
        accuracy = 1.0 if tool_names else 0.0
    score_trace("tool-selection-accuracy", round(accuracy, 2),
                comment=f"Expected: {expected}, Used: {tool_names}")

    score_trace("answer-quality", 1.0 if tool_names else 0.5,
                comment="Tools used for answer" if tool_names else "No tools used")

    langfuse.update_current_span(
        output=answer,
        metadata={"tools_called": tool_names, "tool_count": len(tools_used), "tool_time_s": round(elapsed, 2)},
    )
    return answer


# -- Main ---------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 09: Tool Calling + MCP (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}  |  Provider: {_PROVIDER}")
    print(f"  MCP Server: {MCP_URL}")
    print("=" * 70)

    for i, query in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)}")
        print(f"  Input: {query}")

        with propagate_attributes(tags=["lab-09", "tool-calling", "mcp", FRAMEWORK, "barebone"]):
            answer = answer_query(query)

        display = answer[:300] + ("..." if len(answer) > 300 else "")
        print(f"  [Answer] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
