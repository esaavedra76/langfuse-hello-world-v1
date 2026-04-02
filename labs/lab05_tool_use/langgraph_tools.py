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

KNOWLEDGE_BASE = {
    "python": "Python was created by Guido van Rossum in 1991. It emphasizes code readability with significant whitespace.",
    "rust": "Rust is a systems programming language focused on safety and performance. It was first released in 2015 by Mozilla.",
    "docker": "Docker is a platform for containerized applications. It uses OS-level virtualization to deliver software in containers.",
    "kubernetes": "Kubernetes (K8s) is an open-source container orchestration platform originally developed by Google.",
    "langfuse": "Langfuse is an open-source LLM observability platform supporting traces, scores, prompts, and experiments.",
}
QUERIES = [
    "What is Python and how many characters are in its description?",
    "Calculate 15% of 2500 and tell me about Docker.",
    "How many words are in the Rust description? Also, what's 42 * 17?",
]
FRAMEWORK = "langgraph"
MAX_TOOL_ROUNDS = 8

SYSTEM_PROMPT = (
    "You are a research assistant. Use tools to answer accurately - never guess.\n\n"
    "Available tools:\n"
    "- calculator(expression): Evaluate a Python math expression like '15/100 * 2500'.\n"
    "- knowledge_lookup(topic): Look up a tech topic (python/rust/docker/kubernetes/langfuse).\n"
    "- text_analyzer(text, metric): Analyze text. metric: words, chars, sentences, keywords.\n\n"
    "To use a tool reply EXACTLY: TOOL: tool_name(arg1, arg2)\n"
    "When done reply: ANSWER: your complete final answer"
)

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

def should_continue(state: ToolState) -> str:
    if state.get("final_answer"):
        return END
    return END if len(state.get("tool_calls") or []) >= MAX_TOOL_ROUNDS else "tool_loop"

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
    score_trace("tool-usage", 1.0 if tools_used else 0.0,
                comment="Agent used tools" if tools_used else "No tools used")
    score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tools_used}")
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
