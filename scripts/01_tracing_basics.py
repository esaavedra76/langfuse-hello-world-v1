#!/usr/bin/env python3
"""
01_tracing_basics.py — Demonstrates basic Langfuse tracing (SDK v4).

This is the most important demo. Tracing is the foundation of LLM observability
— every other Langfuse feature (scores, evals, cost tracking) attaches to traces.

Shows:
  - @observe decorator for automatic span creation
  - Nested spans (parent → child) forming a trace tree
  - Manual span updates (metadata, output)
  - LLM calls traced as "generations" (with model, tokens, I/O)

UI: After running, go to Tracing (sidebar) to see 3 traces with nested spans.
"""

import os, sys
# Fix Windows console encoding (see docs/known-issues-and-fixes.md, issue #4).
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Initialize Langfuse SDK + Ollama client
# ---------------------------------------------------------------------------
from langfuse import get_client, observe
from ollama_client import OllamaClient      # Native Ollama API with think:false
from prompt_loader import load_prompt, load_json  # Load prompts/data from files

langfuse = get_client()  # Reads LANGFUSE_PUBLIC_KEY, SECRET_KEY, HOST from .env
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

# OllamaClient wraps the native /api/chat endpoint with think:false.
# We do NOT use the OpenAI SDK because Qwen 3.5's thinking mode causes empty
# responses via the /v1 endpoint (see docs/known-issues-and-fixes.md, issue #1).
openai_client = OllamaClient()


# ---------------------------------------------------------------------------
# A simple two-step pipeline: retrieve context → generate answer
# ---------------------------------------------------------------------------

@observe(name="retrieve-context")
def retrieve_context(query: str) -> str:
    """Simulate a RAG retrieval step.

    In a real app this would query a vector database. Here we do a simple
    keyword match against a static knowledge base loaded from JSON.

    @observe creates a child span named "retrieve-context" in the current trace.
    We manually set the span output via update_current_span() so it's visible
    in the Langfuse UI when you click the span.
    """
    knowledge_base = load_json("01_knowledge_base.json")

    # Simple keyword match
    for key, value in knowledge_base.items():
        if key in query.lower():
            # Record what we retrieved as the span output + metadata
            langfuse.update_current_span(output=value, metadata={"source": "knowledge_base", "key": key})
            return value

    fallback = "No specific context found."
    langfuse.update_current_span(output=fallback, metadata={"source": "none"})
    return fallback


@observe(as_type="generation", name="generate-answer")
def generate_answer(query: str, context: str) -> str:
    """Call the LLM and trace it as a "generation".

    as_type="generation" tells Langfuse this span represents an LLM call,
    which enables generation-specific fields: model, usage_details, prompt.
    These show up with special formatting in the Langfuse UI.

    We call update_current_generation() twice:
      1. Before the LLM call — to record input messages and model name
      2. After the LLM call  — to record the output and token usage
    """
    system_prompt = load_prompt("01_rag_system.txt").format(context=context)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]

    # Record input before the LLM call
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

    # Record output and token usage after the LLM call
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
    """Main pipeline: retrieve → generate. Creates the root trace.

    The outermost @observe call creates a new trace. Nested @observe calls
    (retrieve_context, generate_answer) become child spans of this trace.
    This gives you a full execution tree in the Langfuse UI.
    """
    langfuse.update_current_span(
        metadata={"pipeline_version": "1.0", "tags": ["demo", "hello-world"]},
    )

    context = retrieve_context(query)
    answer = generate_answer(query, context)

    # Set the pipeline-level output (visible in trace summary)
    langfuse.update_current_span(output=answer)
    return answer


# ---------------------------------------------------------------------------
# Run demos
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  Demo 01: Tracing Basics")
    print("=" * 60)

    # Load test queries from external file (prompts/01_test_queries.json)
    queries = load_json("01_test_queries.json")

    for q in queries:
        print(f"\n❓ {q}")
        answer = qa_pipeline(q)
        print(f"💬 {answer[:200]}...")

    # flush() sends all buffered events to Langfuse. Without this, events
    # may be lost if the script exits before the background sender runs.
    langfuse.flush()

    print("\n" + "=" * 60)
    print("  ✅ Done! Open http://localhost:3000 → Tracing (sidebar)")
    print("  You should see 3 traces with nested spans.")
    print("=" * 60)
