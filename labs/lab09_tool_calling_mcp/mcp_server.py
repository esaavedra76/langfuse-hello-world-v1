"""
Lab 09 - MCP Tool Server (FastMCP)

Standalone FastMCP server exposing 8 tools for the Tool Calling + MCP lab.
Tools span math, text analysis, knowledge lookup, date/time, unit conversion,
data formatting, text generation, and string manipulation.

Run directly:  python mcp_server.py
"""

from fastmcp import FastMCP
import json
import math
import datetime
from pathlib import Path

mcp = FastMCP("lab09-tools")

# ── Knowledge base (loaded from synthetic data) ──────────────────────────

_DATA_FILE = Path(__file__).resolve().parent.parent.parent / "synthetic_data" / "user_inputs" / "lab09_tool_calling_mcp.json"

def _load_knowledge_base() -> dict:
    """Load the knowledge base from the lab09 JSON data file."""
    try:
        data = json.loads(_DATA_FILE.read_text(encoding="utf-8"))
        return data.get("knowledge_base", {})
    except Exception:
        return {
            "python": "Python is a high-level programming language created by Guido van Rossum in 1991.",
            "docker": "Docker is a platform for containerizing applications using OS-level virtualization.",
        }

KNOWLEDGE_BASE = _load_knowledge_base()


# ── Tool 1: calculate ────────────────────────────────────────────────────

@mcp.tool()
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression. Supports +, -, *, /, **, sqrt, abs, round, pow, pi."""
    try:
        allowed = {
            "__builtins__": {},
            "sqrt": math.sqrt,
            "abs": abs,
            "round": round,
            "pow": pow,
            "pi": math.pi,
            "min": min,
            "max": max,
        }
        result = eval(expression, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"


# ── Tool 2: lookup_knowledge ─────────────────────────────────────────────

@mcp.tool()
def lookup_knowledge(topic: str) -> str:
    """Look up a topic in the knowledge base. Available: python, docker, kubernetes, rest_api, git, machine_learning, langfuse, rag."""
    topic = topic.lower().strip()
    if topic in KNOWLEDGE_BASE:
        return KNOWLEDGE_BASE[topic]
    return f"Not found. Available topics: {', '.join(KNOWLEDGE_BASE.keys())}"


# ── Tool 3: analyze_text ─────────────────────────────────────────────────

@mcp.tool()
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

@mcp.tool()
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

@mcp.tool()
def get_current_date() -> str:
    """Get the current date and time."""
    now = datetime.datetime.now()
    return f"Current date/time: {now.strftime('%Y-%m-%d %H:%M:%S')} ({now.strftime('%A')})"


# ── Tool 6: format_data ──────────────────────────────────────────────────

@mcp.tool()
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
            return "Error: No valid key=value pairs found. Use format: key1=value1;key2=value2"

        if fmt == "json":
            return json.dumps(pairs, indent=2)
        elif fmt == "csv":
            header = ",".join(pairs.keys())
            values = ",".join(pairs.values())
            return f"{header}\n{values}"
        elif fmt in ("markdown", "md", "table"):
            header = "| " + " | ".join(pairs.keys()) + " |"
            sep = "| " + " | ".join("---" for _ in pairs) + " |"
            row = "| " + " | ".join(pairs.values()) + " |"
            return f"{header}\n{sep}\n{row}"
        else:
            return f"Unknown format '{fmt}'. Use: json, csv, markdown"
    except Exception as e:
        return f"Error formatting data: {e}"


# ── Tool 7: generate_summary ─────────────────────────────────────────────

@mcp.tool()
def generate_summary(text: str, max_sentences: int) -> str:
    """Generate a summary by extracting the first N sentences from the text."""
    sentences = []
    current = ""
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

@mcp.tool()
def reverse_text(text: str) -> str:
    """Reverse the given text string. Useful for puzzles and text manipulation tasks."""
    return f"Reversed: {text[::-1]}"


if __name__ == "__main__":
    mcp.run()
