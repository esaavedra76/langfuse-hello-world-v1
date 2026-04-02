"""
Lab 05 - Tool-Use Agent (Pydantic AI)

Research assistant with three tools: calculator, knowledge_lookup, and
text_analyzer.  The agent decides which tools to call to answer each query.

Uses Pydantic AI's @agent.tool_plain decorator with Langfuse tracing.
"""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_pydantic_model, pydantic_model_settings,
    score_trace, print_header, print_result, print_footer, Timer,
)
from pydantic_ai import Agent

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

FRAMEWORK = "pydantic-ai"

model = get_pydantic_model()
agent = Agent(
    model,
    system_prompt=(
        "You are a research assistant. Use the available tools to answer "
        "questions accurately. Always use tools when a calculation or "
        "lookup is needed - never guess."
    ),
)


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
    """Analyze text. metric can be: 'words' (word count), 'chars' (character count), 'sentences' (sentence count), 'keywords' (extract key terms)."""
    metric = metric.lower()
    if metric == "words":
        return f"Word count: {len(text.split())}"
    elif metric == "chars":
        return f"Character count: {len(text)}"
    elif metric == "sentences":
        return f"Sentence count: {text.count('.') + text.count('!') + text.count('?')}"
    elif metric == "keywords":
        words = text.lower().split()
        keywords = [w for w in set(words) if len(w) > 4 and words.count(w) <= 2]
        return f"Keywords: {', '.join(sorted(keywords)[:10])}"
    return f"Unknown metric '{metric}'. Use: words, chars, sentences, keywords"


def _count_tool_calls(result) -> list[str]:
    """Extract tool names from the agent's message history."""
    names = []
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                names.append(part.tool_name)
    return names


@observe(name="tool-use-agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-use", "framework": FRAMEWORK},
    )

    t0 = time.perf_counter()
    result = agent.run_sync(query, model_settings=pydantic_model_settings())
    tool_time = time.perf_counter() - t0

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
            "tool_time_s": round(tool_time, 2),
        },
    )
    return result.output


if __name__ == "__main__":
    print_header(5, "Tool-Use Agent", FRAMEWORK)

    for i, query in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)}")
        print(f"  Input: {query}")

        with propagate_attributes(
            tags=["lab-05", "tool-use", FRAMEWORK],
            metadata={"pattern": "tool-use"},
        ):
            with Timer("answer"):
                answer = answer_query(query)

        print_result("Answer", answer)

    print_footer()
