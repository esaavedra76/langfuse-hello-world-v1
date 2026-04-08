"""
Lab 09 - Tool Calling + MCP (LangGraph) [BAREBONE]

Advanced tool-calling agent with 8 tools spanning math, text analysis,
knowledge lookup, date/time, unit conversion, data formatting, summarization,
and string manipulation.

Self-contained script -- no imports from shared project modules.
Uses LangGraph StateGraph with raw LLM calls and Langfuse tracing.
"""

import os, sys, re, time, json, math, datetime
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
    "python": "Python is a high-level, interpreted programming language created by Guido van Rossum in 1991. It emphasizes code readability and supports multiple paradigms including OOP, functional, and procedural programming.",
    "docker": "Docker is a platform for containerizing applications. Created by Solomon Hykes in 2013, it uses OS-level virtualization to package software with dependencies.",
    "kubernetes": "Kubernetes (K8s) is an open-source container orchestration platform originally developed by Google, first released in 2014. It automates deployment, scaling, and management of containerized applications.",
    "rest_api": "REST (Representational State Transfer) is an architectural style for APIs using HTTP methods (GET, POST, PUT, DELETE). Key principles: statelessness, resource-based URLs.",
    "git": "Git is a distributed version control system created by Linus Torvalds in 2005. It tracks source code changes using commits, branches, and merges.",
    "machine_learning": "Machine learning is a subset of AI enabling systems to learn from data. Types: supervised, unsupervised, reinforcement. Common algorithms: linear regression, decision trees, neural networks.",
    "langfuse": "Langfuse is an open-source LLM observability platform. It provides tracing, scoring, prompt management, cost tracking, and dataset management.",
    "rag": "RAG (Retrieval-Augmented Generation) combines information retrieval with text generation. Pipeline: index documents, retrieve relevant chunks, generate grounded answers.",
}

QUERIES = [
    "What is 15% of 2500 and convert the result to euros assuming 1 USD = 0.92 EUR?",
    "How many words and sentences are in the following text: 'Machine learning enables systems to learn from data. It uses algorithms to find patterns. Neural networks are inspired by the brain.'",
    "What is Docker and when was Kubernetes first released? Also tell me today's date.",
    "Calculate the compound interest on $10000 at 5% for 3 years, then format the result as a JSON object with fields principal, rate, years, and final_amount.",
    "What are the main features of Python? Analyze the response for keyword density.",
]

EXPECTED_TOOLS = {
    QUERIES[0]: ["calculate", "convert_units"],
    QUERIES[1]: ["analyze_text"],
    QUERIES[2]: ["lookup_knowledge", "get_current_date"],
    QUERIES[3]: ["calculate", "format_data"],
    QUERIES[4]: ["lookup_knowledge", "analyze_text"],
}

# -- Inline system prompt ─────────────────────────────────────────────────

FRAMEWORK = "langgraph"
MAX_TOOL_ROUNDS = 10

SYSTEM_PROMPT = _load_prompt("lab09_mcp_agent", (
    "You are a research assistant with access to multiple tools via the Model Context Protocol (MCP).\n\n"
    "Available tool categories:\n"
    "- Math: calculate expressions\n"
    "- Text analysis: count words, sentences, extract keywords\n"
    "- Knowledge: look up topics in the knowledge base\n"
    "- Date/Time: get the current date\n"
    "- Unit conversion: convert between units (currency, length, weight, temperature)\n"
    "- Data formatting: format data as JSON, CSV, or markdown tables\n\n"
    "Instructions:\n"
    "- Use the appropriate tools to answer the user's question\n"
    "- Chain tool calls when one result feeds into another\n"
    "- Be precise with tool arguments\n"
    "- Summarize the final answer clearly after gathering all needed information"
)) + """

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

# -- LLM helpers --------------------------------------------------------------


def call_llm(messages, max_tokens=2048, temperature=0.7):
    """Call the LLM -- auto-detects provider from LLM_PROVIDER."""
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

def calculate(expression: str) -> str:
    try:
        allowed = {"__builtins__": {}, "sqrt": math.sqrt, "abs": abs, "round": round,
                    "pow": pow, "pi": math.pi, "min": min, "max": max}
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
        "usd_to_eur": lambda v: v * 0.92, "eur_to_usd": lambda v: v / 0.92,
        "km_to_miles": lambda v: v * 0.621371, "miles_to_km": lambda v: v / 0.621371,
        "kg_to_lbs": lambda v: v * 2.20462, "lbs_to_kg": lambda v: v / 2.20462,
        "celsius_to_fahrenheit": lambda v: v * 9 / 5 + 32, "fahrenheit_to_celsius": lambda v: (v - 32) * 5 / 9,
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
    args = [a.strip().strip("'\"") for a in re.split(r''',\s*(?=(?:[^"']*["'][^"']*["'])*[^"']*$)''', raw_args)]
    langfuse.update_current_span(input={"tool": name, "args": args})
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

    if "ANSWER:" in content:
        return {
            "final_answer": content.split("ANSWER:", 1)[-1].strip(),
            "messages": messages + [{"role": "assistant", "content": content}],
        }
    if "TOOL:" in content:
        tool_line = content.split("TOOL:", 1)[-1].strip()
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
