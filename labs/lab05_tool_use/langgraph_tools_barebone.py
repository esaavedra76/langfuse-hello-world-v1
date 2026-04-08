"""
Lab 05 - Tool-Use Agent (LangGraph) [BAREBONE]

Research assistant with three tools (calculator, knowledge_lookup, text_analyzer).
A manual tool-calling loop lets the LLM decide which tool to invoke, executes it,
feeds the result back, and repeats until the LLM produces a final answer.

Self-contained script -- no imports from shared project modules.
Uses LangGraph StateGraph with raw Ollama HTTP calls and Langfuse tracing.
"""

import os, sys, re, time
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()

# ── Prompt loading (supports PROMPT_SOURCE=langfuse) ─────────────────────

def _load_prompt(name: str, default: str) -> str:
    """Load prompt from Langfuse if PROMPT_SOURCE=langfuse, else use default."""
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

# -- Test data ----------------------------------------------------------------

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

# -- Inline system prompt (with tool-calling instructions) --------------------

FRAMEWORK = "langgraph"
MAX_TOOL_ROUNDS = 8

SYSTEM_PROMPT = _load_prompt("lab05_research_assistant_tools", """You are a research assistant. You MUST use the tools below — NEVER answer from memory.

STRICT RULES:
- For ANY math: you MUST call calculator. Do NOT compute in your head.
- For ANY tech topic info: you MUST call knowledge_lookup. Do NOT use your training data.
- For counting words/chars/sentences: you MUST call text_analyzer. Do NOT count yourself.
- You may call multiple tools one at a time. After each tool result, decide if you need another.

Available tools:
- calculator(expression): Evaluate a Python math expression like '15/100 * 2500'.
- knowledge_lookup(topic): Look up a tech topic (python/rust/docker/kubernetes/langfuse).
- text_analyzer(text, metric): Analyze text. metric: words, chars, sentences.

To use a tool, reply with ONLY this line, nothing else: TOOL: tool_name(arg1, arg2)
When you have all the information, reply: ANSWER: your complete final answer

IMPORTANT: Your very first response MUST be a TOOL: call, not an answer.""")

# -- LLM helpers --------------------------------------------------------------


def call_llm(messages, max_tokens=2048, temperature=0.7):
    """Call the LLM — auto-detects provider from LLM_PROVIDER."""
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
            for img in msg.get("images", []):
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": img}})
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
    """Langfuse-traced LLM call -- logs input, output, model, and token usage."""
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


# -- Tool implementations ----------------------------------------------------

def calculator(expression: str) -> str:
    try:
        allowed = {"abs": abs, "round": round, "min": min, "max": max, "pow": pow}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"


def knowledge_lookup(topic: str) -> str:
    topic = topic.lower().strip()
    return KNOWLEDGE_BASE.get(topic, f"Not found. Available: {', '.join(KNOWLEDGE_BASE)}")


def text_analyzer(text: str, metric: str) -> str:
    m = metric.lower()
    if m == "words":
        return f"Word count: {len(text.split())}"
    if m == "chars":
        return f"Character count: {len(text)}"
    if m == "sentences":
        return f"Sentence count: {text.count('.') + text.count('!') + text.count('?')}"
    return f"Unknown metric '{m}'. Use: words, chars, sentences"


TOOLS = {
    "calculator": calculator,
    "knowledge_lookup": knowledge_lookup,
    "text_analyzer": text_analyzer,
}


@observe(name="execute-tool")
def execute_tool(tool_line: str) -> str:
    """Parse a TOOL: line and dispatch to the right function."""
    match = re.match(r"(\w+)\((.+)\)", tool_line.strip())
    if not match:
        return f"Could not parse tool call: {tool_line}"
    name, raw_args = match.group(1), match.group(2)
    if name not in TOOLS:
        return f"Unknown tool '{name}'. Available: {', '.join(TOOLS)}"
    # Split args respecting quoted strings
    args = [a.strip().strip("'\"") for a in re.split(r''',\s*(?=(?:[^"']*["'][^"']*["'])*[^"']*$)''', raw_args)]
    langfuse.update_current_span(
        input={"tool": name, "args": args},
        metadata={"tool_name": name},
    )
    result = TOOLS[name](*args)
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

    # Check TOOL: first — if the model emits both TOOL: and ANSWER: in one
    # response, execute the tool (the premature answer didn't use the result).
    if "TOOL:" in content:
        # Extract the first TOOL: line only
        tool_line = content.split("TOOL:", 1)[-1].split("\n")[0].strip()
        # Log the LLM's decision so it's visible in the trace
        langfuse.update_current_span(
            metadata={"decision": "tool_call", "tool_line": tool_line,
                      "round": len(tool_calls) + 1},
        )
        result = execute_tool(tool_line)
        tool_calls.append(tool_line)
        messages += [
            {"role": "assistant", "content": content},
            {"role": "user", "content": f"Tool result: {result}"},
        ]
        return {"messages": messages, "tool_calls": tool_calls}

    if "ANSWER:" in content:
        return {
            "final_answer": content.split("ANSWER:", 1)[-1].strip(),
            "messages": messages + [{"role": "assistant", "content": content}],
        }

    # No TOOL: or ANSWER: prefix -- treat as final answer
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


# -- Build graph: loop tool_loop until ANSWER or max rounds -------------------

graph = StateGraph(ToolState)
graph.add_node("tool_loop", tool_loop_node)
graph.add_edge(START, "tool_loop")
graph.add_conditional_edges("tool_loop", should_continue, {"tool_loop": "tool_loop", END: END})
tool_agent = graph.compile()


# -- Agent entry point --------------------------------------------------------

@observe(name="tool-use-agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-use", "framework": FRAMEWORK},
    )

    t0 = time.perf_counter()
    result = tool_agent.invoke({
        "query": query,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ],
        "tool_calls": [],
        "final_answer": "",
    })
    elapsed = time.perf_counter() - t0

    tools_used = result.get("tool_calls") or []
    answer = result.get("final_answer") or "(no answer)"

    # Extract just the tool names from the raw TOOL: lines
    tool_names = []
    for t in tools_used:
        m = re.match(r"(\w+)\(", t)
        if m:
            tool_names.append(m.group(1))

    score_trace(
        "tool-usage", 1.0 if tools_used else 0.0,
        comment="Agent used tools" if tools_used else "No tools used",
    )
    score_trace("tool-count", float(len(tools_used)),
                comment=f"Sequence: {' → '.join(tool_names)}" if tool_names else "No tools")

    langfuse.update_current_span(
        output=answer,
        metadata={
            "tools_called": tools_used,
            "tool_count": len(tools_used),
            "tool_time_s": round(elapsed, 2),
        },
    )
    return answer


# -- Main ---------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 05: Tool-Use Agent (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, query in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)}")
        print(f"  Input: {query}")

        with propagate_attributes(tags=["lab-05", "tool-use", FRAMEWORK, "barebone"]):
            answer = answer_query(query)

        display = answer[:300] + ("..." if len(answer) > 300 else "")
        print(f"  [Answer] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
