"""
Lab 09 - Tool Calling + MCP (LangGraph)

Advanced tool-calling agent with 8 tools spanning math, text analysis,
knowledge lookup, date/time, unit conversion, data formatting, summarization,
and string manipulation.

Uses LangGraph StateGraph with a manual tool-calling loop and Langfuse tracing.
"""

import sys, os, re, time, json, math, datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from prompt_loader import load_prompt, load_user_inputs

_lab09_data = load_user_inputs("lab09_tool_calling_mcp.json")
KNOWLEDGE_BASE = _lab09_data["knowledge_base"]
QUERIES = [q["query"] for q in _lab09_data["queries"]]
EXPECTED_TOOLS = {q["query"]: q["expected_tools"] for q in _lab09_data["queries"]}

FRAMEWORK = "langgraph"
MAX_TOOL_ROUNDS = 10

# Build system prompt with tool-calling instructions appended
_BASE_PROMPT = load_prompt("lab09_mcp_agent.txt")
SYSTEM_PROMPT = _BASE_PROMPT + """

To use a tool reply EXACTLY with one of:
  TOOL: calculate(expression)
  TOOL: lookup_knowledge(topic)
  TOOL: analyze_text(text, metric)
  TOOL: convert_units(value, from_unit, to_unit)
  TOOL: get_current_date()
  TOOL: format_data(data, output_format)
  TOOL: generate_summary(text, max_sentences)
  TOOL: reverse_text(text)

When you have the final answer reply: ANSWER: your complete answer"""


class ToolState(TypedDict):
    query: str
    messages: list
    tool_calls: list
    final_answer: str


# ── Tool implementations ─────────────────────────────────────────────────

def calculate(expression: str) -> str:
    try:
        allowed = {
            "__builtins__": {},
            "sqrt": math.sqrt, "abs": abs, "round": round,
            "pow": pow, "pi": math.pi, "min": min, "max": max,
        }
        result = eval(expression, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"


def lookup_knowledge(topic: str) -> str:
    topic = topic.lower().strip()
    return KNOWLEDGE_BASE.get(topic, f"Not found. Available: {', '.join(KNOWLEDGE_BASE)}")


def analyze_text(text: str, metric: str) -> str:
    m = metric.lower().strip()
    if m == "words":   return f"Word count: {len(text.split())}"
    if m == "chars":   return f"Character count: {len(text)}"
    if m == "sentences": return f"Sentence count: {text.count('.') + text.count('!') + text.count('?')}"
    if m == "keywords":
        words = text.lower().split()
        kw = sorted(w for w in set(words) if len(w) > 4 and words.count(w) <= 2)
        return f"Keywords: {', '.join(kw[:10])}"
    return f"Unknown metric '{m}'. Use: words, chars, sentences, keywords"


def convert_units(value_str: str, from_unit: str, to_unit: str) -> str:
    try:
        value = float(value_str)
    except ValueError:
        return f"Error: '{value_str}' is not a valid number."
    key = f"{from_unit.lower().strip()}_to_{to_unit.lower().strip()}"
    conversions = {
        "usd_to_eur": lambda v: v * 0.92,
        "eur_to_usd": lambda v: v / 0.92,
        "km_to_miles": lambda v: v * 0.621371,
        "miles_to_km": lambda v: v / 0.621371,
        "kg_to_lbs": lambda v: v * 2.20462,
        "lbs_to_kg": lambda v: v / 2.20462,
        "celsius_to_fahrenheit": lambda v: v * 9 / 5 + 32,
        "fahrenheit_to_celsius": lambda v: (v - 32) * 5 / 9,
    }
    if key in conversions:
        result = conversions[key](value)
        return f"{value} {from_unit} = {round(result, 4)} {to_unit}"
    return f"Unsupported: {from_unit} -> {to_unit}. Supported: USD/EUR, km/miles, kg/lbs, celsius/fahrenheit"


def get_current_date() -> str:
    now = datetime.datetime.now()
    return f"Current date/time: {now.strftime('%Y-%m-%d %H:%M:%S')} ({now.strftime('%A')})"


def format_data(data: str, output_format: str) -> str:
    fmt = output_format.lower().strip()
    try:
        pairs = {}
        for pair in data.split(";"):
            pair = pair.strip()
            if "=" in pair:
                k, v = pair.split("=", 1)
                pairs[k.strip()] = v.strip()
        if not pairs:
            return "Error: No valid key=value pairs found."
        if fmt == "json":
            return json.dumps(pairs, indent=2)
        elif fmt == "csv":
            return ",".join(pairs.keys()) + "\n" + ",".join(pairs.values())
        elif fmt in ("markdown", "md", "table"):
            header = "| " + " | ".join(pairs.keys()) + " |"
            sep = "| " + " | ".join("---" for _ in pairs) + " |"
            row = "| " + " | ".join(pairs.values()) + " |"
            return f"{header}\n{sep}\n{row}"
        return f"Unknown format '{fmt}'. Use: json, csv, markdown"
    except Exception as e:
        return f"Error: {e}"


def generate_summary(text: str, max_sentences_str: str) -> str:
    try:
        max_sentences = int(max_sentences_str)
    except ValueError:
        max_sentences = 2
    sentences, current = [], ""
    for char in text:
        current += char
        if char in ".!?":
            sentences.append(current.strip())
            current = ""
    if current.strip():
        sentences.append(current.strip())
    n = max(1, min(max_sentences, len(sentences)))
    return " ".join(sentences[:n])


def reverse_text(text: str) -> str:
    return f"Reversed: {text[::-1]}"


TOOLS = {
    "calculate": calculate,
    "lookup_knowledge": lookup_knowledge,
    "analyze_text": analyze_text,
    "convert_units": convert_units,
    "get_current_date": get_current_date,
    "format_data": format_data,
    "generate_summary": generate_summary,
    "reverse_text": reverse_text,
}


@observe(name="execute-tool")
def execute_tool(tool_line: str) -> str:
    """Parse a TOOL: line and dispatch to the right function."""
    # Handle zero-arg tools like get_current_date()
    match_no_args = re.match(r"(\w+)\(\s*\)", tool_line.strip())
    match = re.match(r"(\w+)\((.+)\)", tool_line.strip(), re.DOTALL)

    if match_no_args and not match:
        name = match_no_args.group(1)
        if name not in TOOLS:
            return f"Unknown tool '{name}'. Available: {', '.join(TOOLS)}"
        langfuse.update_current_span(input={"tool": name, "args": []})
        result = TOOLS[name]()
        langfuse.update_current_span(output=result)
        return result

    if not match:
        return f"Could not parse tool call: {tool_line}"
    name, raw_args = match.group(1), match.group(2)
    if name not in TOOLS:
        return f"Unknown tool '{name}'. Available: {', '.join(TOOLS)}"
    # Split args respecting quoted strings
    args = [a.strip().strip("'\"") for a in re.split(r''',\s*(?=(?:[^"']*["'][^"']*["'])*[^"']*$)''', raw_args)]
    langfuse.update_current_span(input={"tool": name, "args": args})
    result = TOOLS[name](*args)
    langfuse.update_current_span(output=result)
    return result


# ── Graph node ────────────────────────────────────────────────────────────

@observe(name="tool-loop")
def tool_loop_node(state: ToolState) -> dict:
    messages = list(state["messages"])
    tool_calls = list(state.get("tool_calls") or [])
    content = traced_llm_call(messages)

    if "ANSWER:" in content:
        return {"final_answer": content.split("ANSWER:", 1)[-1].strip(),
                "messages": messages + [{"role": "assistant", "content": content}]}
    if "TOOL:" in content:
        tool_line = content.split("TOOL:", 1)[-1].strip()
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

@observe(name="tool-calling-mcp")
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
