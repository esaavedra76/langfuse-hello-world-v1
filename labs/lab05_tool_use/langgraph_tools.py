"""
Lab 05 - Tool-Use Agent (LangGraph)

Research assistant with three tools (calculator, knowledge_lookup, text_analyzer).
A manual tool-calling loop lets the LLM decide which tool to invoke, executes it,
feeds the result back, and repeats until the LLM produces a final answer.
Uses LangGraph StateGraph with Langfuse tracing.
"""

import sys, os, re, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from prompt_loader import load_prompt, load_user_inputs

_lab05_data = load_user_inputs("lab05_tool_use.json")
KNOWLEDGE_BASE = _lab05_data["knowledge_base"]
QUERIES = _lab05_data["queries"]
FRAMEWORK = "langgraph"
MAX_TOOL_ROUNDS = 8

SYSTEM_PROMPT = load_prompt("lab05_research_assistant_tools.txt")

class ToolState(TypedDict):
    query: str
    messages: list
    tool_calls: list
    final_answer: str

# ── Tool implementations ──────────────────────────────────────────────────

def calculator(expression: str) -> str:
    try:
        result = eval(expression, {"__builtins__": {}},
                      {"abs": abs, "round": round, "min": min, "max": max, "pow": pow})
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"

def knowledge_lookup(topic: str) -> str:
    topic = topic.lower().strip()
    return KNOWLEDGE_BASE.get(topic, f"Not found. Available: {', '.join(KNOWLEDGE_BASE)}")

def text_analyzer(text: str, metric: str) -> str:
    m = metric.lower()
    if m == "words":   return f"Word count: {len(text.split())}"
    if m == "chars":   return f"Character count: {len(text)}"
    if m == "sentences": return f"Sentence count: {text.count('.') + text.count('!') + text.count('?')}"
    if m == "keywords":
        words = text.lower().split()
        kw = sorted(w for w in set(words) if len(w) > 4 and words.count(w) <= 2)
        return f"Keywords: {', '.join(kw[:10])}"
    return f"Unknown metric '{m}'. Use: words, chars, sentences, keywords"

TOOLS = {"calculator": calculator, "knowledge_lookup": knowledge_lookup, "text_analyzer": text_analyzer}

@observe(name="execute-tool")
def execute_tool(tool_line: str) -> str:
    """Parse a TOOL: line and dispatch to the right function."""
    match = re.match(r"(\w+)\((.+)\)", tool_line.strip())
    if not match:
        return f"Could not parse tool call: {tool_line}"
    name, raw_args = match.group(1), match.group(2)
    if name not in TOOLS:
        return f"Unknown tool '{name}'. Available: {', '.join(TOOLS)}"
    args = [a.strip().strip("'\"") for a in re.split(r''',\s*(?=(?:[^"']*["'][^"']*["'])*[^"']*$)''', raw_args)]
    langfuse.update_current_span(
        input={"tool": name, "args": args},
        metadata={"tool_name": name},
    )
    result = TOOLS[name](*args)
    langfuse.update_current_span(output=result)
    return result

# ── Graph node ────────────────────────────────────────────────────────────

@observe(name="tool-loop")
def tool_loop_node(state: ToolState) -> dict:
    messages = list(state["messages"])
    tool_calls = list(state.get("tool_calls") or [])
    content = traced_llm_call(messages)

    # Check TOOL: first — if the model emits both TOOL: and ANSWER: in one
    # response, execute the tool (the premature answer didn't use the result).
    if "TOOL:" in content:
        tool_line = content.split("TOOL:", 1)[-1].split("\n")[0].strip()
        langfuse.update_current_span(
            metadata={"decision": "tool_call", "tool_line": tool_line,
                      "round": len(tool_calls) + 1},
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

@observe(name="tool-use-agent")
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
                comment=f"Sequence: {' → '.join(tool_names)}" if tool_names else "No tools")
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
