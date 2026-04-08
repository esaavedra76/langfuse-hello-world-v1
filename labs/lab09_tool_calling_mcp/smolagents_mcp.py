"""
Lab 09 - Tool Calling + MCP (smolagents)

Advanced tool-calling agent with 8 tools spanning math, text analysis,
knowledge lookup, date/time, unit conversion, data formatting, summarization,
and string manipulation.

Uses smolagents ToolCallingAgent with Langfuse tracing.
"""

import sys, os, time, json, math, datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_smolagents_model,
    score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool
from prompt_loader import load_user_inputs

_lab09_data = load_user_inputs("lab09_tool_calling_mcp.json")
KNOWLEDGE_BASE = _lab09_data["knowledge_base"]
QUERIES = [q["query"] for q in _lab09_data["queries"]]
EXPECTED_TOOLS = {q["query"]: q["expected_tools"] for q in _lab09_data["queries"]}

FRAMEWORK = "smolagents"


# ── Tool 1: calculate ────────────────────────────────────────────────────

@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression. Supports +, -, *, /, **, sqrt, abs, round, pow, pi.

    Args:
        expression: A Python math expression to evaluate.

    Returns:
        The result of the calculation or an error message.
    """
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

@tool
def lookup_knowledge(topic: str) -> str:
    """Look up a topic in the knowledge base. Available: python, docker, kubernetes, rest_api, git, machine_learning, langfuse, rag.

    Args:
        topic: The technology topic to look up.

    Returns:
        Information about the topic or available topics if not found.
    """
    topic = topic.lower().strip()
    if topic in KNOWLEDGE_BASE:
        return KNOWLEDGE_BASE[topic]
    return f"Not found. Available: {', '.join(KNOWLEDGE_BASE.keys())}"


# ── Tool 3: analyze_text ─────────────────────────────────────────────────

@tool
def analyze_text(text: str, metric: str) -> str:
    """Analyze text. Metrics: words, chars, sentences, keywords.

    Args:
        text: The text to analyze.
        metric: The metric to compute: words, chars, sentences, or keywords.

    Returns:
        The requested text metric.
    """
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

@tool
def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between units. Supports: USD/EUR, km/miles, kg/lbs, celsius/fahrenheit.

    Args:
        value: The numeric value to convert.
        from_unit: Source unit (e.g., USD, km, kg, celsius).
        to_unit: Target unit (e.g., EUR, miles, lbs, fahrenheit).

    Returns:
        The converted value as a string.
    """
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


# ── Tool 5: get_current_date ─────────────────────────────────────────────

@tool
def get_current_date() -> str:
    """Get the current date and time. No arguments needed.

    Returns:
        The current date, time, and day of the week.
    """
    now = datetime.datetime.now()
    return f"Current date/time: {now.strftime('%Y-%m-%d %H:%M:%S')} ({now.strftime('%A')})"


# ── Tool 6: format_data ──────────────────────────────────────────────────

@tool
def format_data(data: str, output_format: str) -> str:
    """Format data as JSON, CSV, or markdown table. Input data as key=value pairs separated by semicolons.

    Args:
        data: Key=value pairs separated by semicolons (e.g., 'name=Alice;age=30;city=NYC').
        output_format: Output format: json, csv, or markdown.

    Returns:
        The formatted data string.
    """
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

@tool
def generate_summary(text: str, max_sentences: int) -> str:
    """Generate a summary by extracting the first N sentences from the text.

    Args:
        text: The text to summarize.
        max_sentences: Maximum number of sentences to include.

    Returns:
        The extracted summary.
    """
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

@tool
def reverse_text(text: str) -> str:
    """Reverse the given text string. Useful for puzzles and text manipulation tasks.

    Args:
        text: The text to reverse.

    Returns:
        The reversed text.
    """
    return f"Reversed: {text[::-1]}"


# ── Agent setup ───────────────────────────────────────────────────────────

smolagents_model = get_smolagents_model()
agent = ToolCallingAgent(
    tools=[calculate, lookup_knowledge, analyze_text, convert_units,
           get_current_date, format_data, generate_summary, reverse_text],
    model=smolagents_model,
    max_steps=8,
)


def _get_tools_used(agent_obj) -> list[str]:
    """Inspect the agent's step log to find which tools were called."""
    names = []
    for step in agent_obj.memory.steps:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                names.append(tc.name)
    return names


# ── Agent entry point ────────────────────────────────────────────────────

@observe(name="tool-calling-mcp")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-calling-mcp", "framework": FRAMEWORK},
    )

    t0 = time.perf_counter()
    result = agent.run(query)
    elapsed = time.perf_counter() - t0

    tools_used = _get_tools_used(agent)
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

    # Score: answer-quality
    score_trace("answer-quality", 1.0 if used_tools else 0.5,
                comment="Tools used for answer" if used_tools else "No tools used")

    langfuse.update_current_span(
        output=str(result),
        metadata={
            "tools_called": tools_used,
            "tool_count": len(tools_used),
            "tool_time_s": round(elapsed, 2),
        },
    )
    return str(result)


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
