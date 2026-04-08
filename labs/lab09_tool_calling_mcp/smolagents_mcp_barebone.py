"""
Lab 09 - Tool Calling + MCP (smolagents) [BAREBONE]

Advanced tool-calling agent with 8 tools spanning math, text analysis,
knowledge lookup, date/time, unit conversion, data formatting, summarization,
and string manipulation.

Self-contained script -- no imports from shared project modules.
Uses smolagents ToolCallingAgent with Langfuse tracing.
"""

import os, sys, time, json, math, datetime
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

from smolagents import ToolCallingAgent, OpenAIServerModel, tool

# -- Provider-aware model setup -----------------------------------------------

def _get_smolagents_model():
    if _PROVIDER == "ollama":
        return OpenAIServerModel(model_id=MODEL, api_base=f"{OLLAMA_BASE}/v1", api_key="ollama")
    elif _PROVIDER == "gcp":
        return OpenAIServerModel(
            model_id=MODEL,
            api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=os.environ["GEMINI_API_KEY"],
        )
    return OpenAIServerModel(model_id=MODEL)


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

# -- Framework setup ----------------------------------------------------------

FRAMEWORK = "smolagents"
sm_model = _get_smolagents_model()

# -- Scoring ------------------------------------------------------------------

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# -- Tools --------------------------------------------------------------------

@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression. Supports +, -, *, /, **, sqrt, abs, round, pow, pi.

    Args:
        expression: A Python math expression to evaluate.

    Returns:
        The result of the calculation or an error message.
    """
    try:
        allowed = {"__builtins__": {}, "sqrt": math.sqrt, "abs": abs, "round": round,
                    "pow": pow, "pi": math.pi, "min": min, "max": max}
        result = eval(expression, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"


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
        "usd_to_eur": lambda v: v * 0.92, "eur_to_usd": lambda v: v / 0.92,
        "km_to_miles": lambda v: v * 0.621371, "miles_to_km": lambda v: v / 0.621371,
        "kg_to_lbs": lambda v: v * 2.20462, "lbs_to_kg": lambda v: v / 2.20462,
        "celsius_to_fahrenheit": lambda v: v * 9 / 5 + 32, "fahrenheit_to_celsius": lambda v: (v - 32) * 5 / 9,
    }
    if key in conversions:
        result = conversions[key](value)
        return f"{value} {from_unit} = {round(result, 4)} {to_unit}"
    return f"Unsupported: {from_unit} -> {to_unit}. Supported: USD/EUR, km/miles, kg/lbs, celsius/fahrenheit"


@tool
def get_current_date() -> str:
    """Get the current date and time. No arguments needed.

    Returns:
        The current date, time, and day of the week.
    """
    now = datetime.datetime.now()
    return f"Current date/time: {now.strftime('%Y-%m-%d %H:%M:%S')} ({now.strftime('%A')})"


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


@tool
def reverse_text(text: str) -> str:
    """Reverse the given text string. Useful for puzzles and text manipulation tasks.

    Args:
        text: The text to reverse.

    Returns:
        The reversed text.
    """
    return f"Reversed: {text[::-1]}"


# -- Agent --------------------------------------------------------------------

agent = ToolCallingAgent(
    tools=[calculate, lookup_knowledge, analyze_text, convert_units,
           get_current_date, format_data, generate_summary, reverse_text],
    model=sm_model,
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


# -- Agent entry point --------------------------------------------------------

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

    score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tools_used}")

    expected = EXPECTED_TOOLS.get(query, [])
    if expected:
        matched = sum(1 for t in expected if t in tools_used)
        accuracy = matched / len(expected)
    else:
        accuracy = 1.0 if used_tools else 0.0
    score_trace("tool-selection-accuracy", round(accuracy, 2),
                comment=f"Expected: {expected}, Used: {tools_used}")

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
