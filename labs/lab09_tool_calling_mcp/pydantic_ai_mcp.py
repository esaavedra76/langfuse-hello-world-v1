"""
Lab 09 - Tool Calling + MCP (Pydantic AI)

Advanced tool-calling agent with 8 tools spanning math, text analysis,
knowledge lookup, date/time, unit conversion, data formatting, summarization,
and string manipulation.

Uses Pydantic AI's @agent.tool_plain decorators with Langfuse tracing.
"""

import sys, os, time, json, math, datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_pydantic_model, pydantic_model_settings,
    score_trace, print_header, print_result, print_footer, Timer,
)
from pydantic_ai import Agent
from prompt_loader import load_prompt, load_user_inputs

_lab09_data = load_user_inputs("lab09_tool_calling_mcp.json")
KNOWLEDGE_BASE = _lab09_data["knowledge_base"]
QUERIES = [q["query"] for q in _lab09_data["queries"]]
EXPECTED_TOOLS = {q["query"]: q["expected_tools"] for q in _lab09_data["queries"]}

FRAMEWORK = "pydantic-ai"
SYSTEM_PROMPT = load_prompt("lab09_mcp_agent.txt")

model = get_pydantic_model()
agent = Agent(
    model,
    system_prompt=SYSTEM_PROMPT,
)

# ── Tool 1: calculate ────────────────────────────────────────────────────

@agent.tool_plain
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression. Supports +, -, *, /, **, sqrt, abs, round, pow, pi."""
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

# ── Tool 2: lookup_knowledge ─────────────────────────────────────────────

@agent.tool_plain
def lookup_knowledge(topic: str) -> str:
    """Look up a topic in the knowledge base. Available: python, docker, kubernetes, rest_api, git, machine_learning, langfuse, rag."""
    topic = topic.lower().strip()
    if topic in KNOWLEDGE_BASE:
        return KNOWLEDGE_BASE[topic]
    return f"Not found. Available topics: {', '.join(KNOWLEDGE_BASE.keys())}"

# ── Tool 3: analyze_text ─────────────────────────────────────────────────

@agent.tool_plain
def analyze_text(text: str, metric: str) -> str:
    """Analyze text. Metrics: words, chars, sentences, keywords."""
    m = metric.lower().strip()
    if m == "words":
        return f"Word count: {len(text.split())}"
    if m == "chars":
        return f"Character count: {len(text)}"
    if m == "sentences":
        return f"Sentence count: {text.count('.') + text.count('!') + text.count('?')}"
    if m == "keywords":
        words = text.lower().split()
        kw = sorted(w for w in set(words) if len(w) > 4 and words.count(w) <= 2)
        return f"Keywords: {', '.join(kw[:10])}"
    return f"Unknown metric '{m}'. Use: words, chars, sentences, keywords"

# ── Tool 4: convert_units ────────────────────────────────────────────────

@agent.tool_plain
def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between units. Supports: USD/EUR, km/miles, kg/lbs, celsius/fahrenheit."""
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
    return f"Unsupported conversion: {from_unit} -> {to_unit}. Supported pairs: USD/EUR, km/miles, kg/lbs, celsius/fahrenheit"

# ── Tool 5: get_current_date ─────────────────────────────────────────────

@agent.tool_plain
def get_current_date() -> str:
    """Get the current date and time."""
    now = datetime.datetime.now()
    return f"Current date/time: {now.strftime('%Y-%m-%d %H:%M:%S')} ({now.strftime('%A')})"

# ── Tool 6: format_data ──────────────────────────────────────────────────

@agent.tool_plain
def format_data(data: str, output_format: str) -> str:
    """Format data as JSON, CSV, or markdown table. Input data as key=value pairs separated by semicolons (e.g., 'name=Alice;age=30;city=NYC')."""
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

# ── Tool 7: generate_summary ─────────────────────────────────────────────

@agent.tool_plain
def generate_summary(text: str, max_sentences: int) -> str:
    """Generate a summary by extracting the first N sentences from the text."""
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

# ── Tool 8: reverse_text ─────────────────────────────────────────────────

@agent.tool_plain
def reverse_text(text: str) -> str:
    """Reverse the given text string. Useful for puzzles and text manipulation tasks."""
    return f"Reversed: {text[::-1]}"

# ── Tool-call counter ────────────────────────────────────────────────────

def _count_tool_calls(result) -> list[str]:
    """Extract tool names from the agent's message history."""
    names = []
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                names.append(part.tool_name)
    return names

# ── Agent entry point ────────────────────────────────────────────────────

@observe(name="tool-calling-mcp")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-calling-mcp", "framework": FRAMEWORK},
    )

    t0 = time.perf_counter()
    result = agent.run_sync(query, model_settings=pydantic_model_settings())
    elapsed = time.perf_counter() - t0

    tools_used = _count_tool_calls(result)
    used_tools = len(tools_used) > 0

    # Score: tool-count
    score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tools_used}")

    # Score: tool-selection-accuracy
    expected = EXPECTED_TOOLS.get(query, [])
    if expected:
        matched = sum(1 for t in expected if t in tools_used)
        accuracy = matched / len(expected)
    else:
        accuracy = 1.0 if used_tools else 0.0
    score_trace("tool-selection-accuracy", round(accuracy, 2),
                comment=f"Expected: {expected}, Used: {tools_used}")

    # Score: answer-quality (1.0 if tools were used, 0.5 otherwise)
    score_trace("answer-quality", 1.0 if used_tools else 0.5,
                comment="Tools used for answer" if used_tools else "No tools used")

    langfuse.update_current_span(
        output=result.output,
        metadata={
            "tools_called": tools_used,
            "tool_count": len(tools_used),
            "tool_time_s": round(elapsed, 2),
        },
    )
    return result.output


if __name__ == "__main__":
    print_header(9, "Tool Calling + MCP", FRAMEWORK)

    for i, query in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)}")
        print(f"  Input: {query}")

        with propagate_attributes(
            tags=["lab-09", "tool-calling", "mcp", FRAMEWORK],
            metadata={"pattern": "tool-calling-mcp"},
        ):
            with Timer("answer"):
                answer = answer_query(query)

        print_result("Answer", answer)

    print_footer()
