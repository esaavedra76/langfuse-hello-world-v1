"""
Lab 05 - Tool-Use Agent (Pydantic AI) [BAREBONE]

Research assistant with three tools: calculator, knowledge_lookup, and
text_analyzer.  The agent decides which tools to call to answer each query.

Self-contained script -- no imports from shared project modules.
Uses Pydantic AI's @agent.tool_plain decorator with Langfuse tracing.
"""

import os, sys, time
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

from pydantic_ai import Agent, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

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

# -- Framework setup ----------------------------------------------------------

FRAMEWORK = "pydantic-ai"

model = OpenAIChatModel(MODEL, provider=OllamaProvider())
settings = ModelSettings(max_tokens=2048, temperature=0.7)

SYSTEM_PROMPT = _load_prompt("lab05_research_assistant_tools", (
    "You are a research assistant. Use the available tools to answer "
    "questions accurately. Always use tools when a calculation or lookup "
    "is needed - never guess."
))

agent = Agent(
    model,
    system_prompt=SYSTEM_PROMPT,
)

# -- Tools --------------------------------------------------------------------

@agent.tool_plain
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Input should be a Python math expression like '15/100 * 2500' or '42 * 17'."""
    try:
        allowed = {"abs": abs, "round": round, "min": min, "max": max, "pow": pow}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"


@agent.tool_plain
def knowledge_lookup(topic: str) -> str:
    """Look up information about a technology topic. Available topics: python, rust, docker, kubernetes, langfuse."""
    topic = topic.lower().strip()
    if topic in KNOWLEDGE_BASE:
        return KNOWLEDGE_BASE[topic]
    return f"No information found for '{topic}'. Available: {', '.join(KNOWLEDGE_BASE.keys())}"


@agent.tool_plain
def text_analyzer(text: str, metric: str) -> str:
    """Analyze text. metric can be: 'words' (word count), 'chars' (character count), 'sentences' (sentence count)."""
    m = metric.lower()
    if m == "words":
        return f"Word count: {len(text.split())}"
    if m == "chars":
        return f"Character count: {len(text)}"
    if m == "sentences":
        return f"Sentence count: {text.count('.') + text.count('!') + text.count('?')}"
    return f"Unknown metric '{m}'. Use: words, chars, sentences"


# -- Scoring ------------------------------------------------------------------

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# -- Tool-call counter --------------------------------------------------------

def _count_tool_calls(result) -> list[str]:
    """Extract tool names from the agent's message history."""
    names = []
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                names.append(part.tool_name)
    return names


# -- Agent entry point --------------------------------------------------------

@observe(name="tool-use-agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-use", "framework": FRAMEWORK},
    )

    t0 = time.perf_counter()
    result = agent.run_sync(query, model_settings=settings)
    elapsed = time.perf_counter() - t0

    tools_used = _count_tool_calls(result)
    used_tools = len(tools_used) > 0

    score_trace(
        "tool-usage", 1.0 if used_tools else 0.0,
        comment="Agent used tools" if used_tools else "No tools used",
    )
    score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tools_used}")

    langfuse.update_current_span(
        output=result.output,
        metadata={
            "tools_called": tools_used,
            "tool_count": len(tools_used),
            "tool_time_s": round(elapsed, 2),
        },
    )
    return result.output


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
