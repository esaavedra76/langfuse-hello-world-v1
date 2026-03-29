#!/usr/bin/env python3
"""
01_tracing_basics.py — Demonstrates basic Langfuse tracing.

Shows:
  - @observe decorator for automatic span creation
  - Nested spans (parent → child)
  - Manual span updates (metadata, tags)
  - OpenAI-compatible calls via Ollama traced as "generations"
  - Viewing traces in the Langfuse UI
"""

import os, sys
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Initialize Langfuse + OpenAI client pointing at Ollama
# ---------------------------------------------------------------------------
from langfuse import get_client, observe
from ollama_client import OllamaClient
from prompt_loader import load_prompt

langfuse = get_client()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

openai_client = OllamaClient()


# ---------------------------------------------------------------------------
# A simple two-step pipeline: retrieve context → generate answer
# ---------------------------------------------------------------------------
@observe(name="retrieve-context")
def retrieve_context(query: str) -> str:
    """Simulate a retrieval step (RAG-style)."""
    # In a real app, this would hit a vector DB
    knowledge_base = {
        "langfuse": "Langfuse is an open-source LLM engineering platform for tracing, evals, and prompt management.",
        "ollama": "Ollama lets you run open-source LLMs locally. It exposes an OpenAI-compatible API.",
        "clickhouse": "ClickHouse is an open-source column-oriented OLAP database for real-time analytics.",
    }
    # Simple keyword match
    for key, value in knowledge_base.items():
        if key in query.lower():
            langfuse.update_current_span(output=value, metadata={"source": "knowledge_base", "key": key})
            return value

    fallback = "No specific context found."
    langfuse.update_current_span(output=fallback, metadata={"source": "none"})
    return fallback


@observe(as_type="generation", name="generate-answer")
def generate_answer(query: str, context: str) -> str:
    """Call the LLM via OpenAI-compatible API (Ollama)."""
    system_prompt = load_prompt("01_rag_system.txt").format(context=context)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]

    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
        metadata={"provider": "ollama"},
    )

    response = openai_client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=200,
        temperature=0.7,
    )

    answer = response.choices[0].message.content
    langfuse.update_current_generation(
        output=answer,
        usage_details={
            "input": response.usage.prompt_tokens if response.usage else 0,
            "output": response.usage.completion_tokens if response.usage else 0,
        },
    )
    return answer


@observe(name="qa-pipeline")
def qa_pipeline(query: str) -> str:
    """Main pipeline: retrieve → generate. Automatically creates a trace."""
    langfuse.update_current_span(
        metadata={"pipeline_version": "1.0", "tags": ["demo", "hello-world"]},
    )

    context = retrieve_context(query)
    answer = generate_answer(query, context)

    langfuse.update_current_span(output=answer)
    return answer


# ---------------------------------------------------------------------------
# Run demos
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  Demo 01: Tracing Basics")
    print("=" * 60)

    queries = [
        "What is Langfuse?",
        "Tell me about Ollama.",
        "What is the meaning of life?",
    ]

    for q in queries:
        print(f"\n❓ {q}")
        answer = qa_pipeline(q)
        print(f"💬 {answer[:200]}...")

    # Flush to ensure all traces are sent
    langfuse.flush()

    print("\n" + "=" * 60)
    print("  ✅ Done! Open http://localhost:3000 → Traces")
    print("  You should see 3 traces with nested spans.")
    print("=" * 60)
