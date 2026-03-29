#!/usr/bin/env python3
"""
02_prompt_management.py — Demonstrates Langfuse Prompt Management.

Shows:
  - Creating prompts via the SDK
  - Versioning prompts (v1 → v2)
  - Fetching and compiling prompts at runtime
  - Linking prompts to generations in traces
"""

import os, sys
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from langfuse.api.prompts.types import CreateTextPromptRequest, CreateChatPromptRequest
from ollama_client import OllamaClient
from prompt_loader import load_prompt

langfuse = get_client()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

openai_client = OllamaClient()


# ---------------------------------------------------------------------------
# Step 1: Create prompts programmatically
# ---------------------------------------------------------------------------
def create_prompts():
    """Create two versions of a summarization prompt."""
    print("📝 Creating prompt 'summarizer' v1 ...")
    langfuse.api.prompts.create(request=CreateTextPromptRequest(
        name="summarizer",
        prompt=load_prompt("02_summarizer_v1.txt"),
        labels=["production"],
        config={"model": MODEL, "temperature": 0.3, "max_tokens": 150},
    ))

    print("📝 Creating prompt 'summarizer' v2 (improved) ...")
    langfuse.api.prompts.create(request=CreateTextPromptRequest(
        name="summarizer",
        prompt=load_prompt("02_summarizer_v2.txt"),
        labels=["staging"],
        config={"model": MODEL, "temperature": 0.2, "max_tokens": 100},
    ))

    qa_system = load_prompt("02_qa_assistant_system.txt")
    print("📝 Creating chat prompt 'qa-assistant' ...")
    langfuse.api.prompts.create(request=CreateChatPromptRequest(
        name="qa-assistant",
        type="chat",
        prompt=[
            {"role": "system", "content": qa_system},
            {"role": "user", "content": "{{question}}"},
        ],
        labels=["production"],
        config={"model": MODEL, "temperature": 0.5},
    ))

    print("✅ Prompts created!\n")


# ---------------------------------------------------------------------------
# Step 2: Use prompts at runtime
# ---------------------------------------------------------------------------
@observe(name="summarize-with-prompt", as_type="generation")
def summarize(text: str, style: str = "bullet-point") -> str:
    """Fetch the 'summarizer' prompt and use it."""
    # Fetch the production-labeled version
    prompt = langfuse.get_prompt("summarizer", label="production")

    # Compile with variables
    compiled = prompt.compile(text=text, style=style)

    # Get config stored with the prompt
    config = prompt.config

    langfuse.update_current_generation(
        model=config.get("model", MODEL),
        input=compiled,
        prompt=prompt,
        metadata={"prompt_name": "summarizer", "prompt_version": prompt.version},
    )

    response = openai_client.chat.completions.create(
        model=config.get("model", MODEL),
        messages=[{"role": "user", "content": compiled}],
        max_tokens=config.get("max_tokens", 150),
        temperature=config.get("temperature", 0.3),
    )

    answer = response.choices[0].message.content
    langfuse.update_current_generation(output=answer)
    return answer


@observe(name="qa-with-chat-prompt", as_type="generation")
def ask_question(question: str, domain: str = "technology") -> str:
    """Fetch the chat prompt and use it."""
    prompt = langfuse.get_prompt("qa-assistant", type="chat", label="production")
    messages = prompt.compile(question=question, domain=domain)
    config = prompt.config

    langfuse.update_current_generation(
        model=config.get("model", MODEL),
        input=messages,
        prompt=prompt,
    )

    response = openai_client.chat.completions.create(
        model=config.get("model", MODEL),
        messages=messages,
        max_tokens=200,
        temperature=config.get("temperature", 0.5),
    )

    answer = response.choices[0].message.content
    langfuse.update_current_generation(output=answer)
    return answer


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  Demo 02: Prompt Management")
    print("=" * 60)

    create_prompts()

    sample_text = (
        "Langfuse is an open-source LLM engineering platform that helps teams "
        "trace, evaluate, and manage prompts for their AI applications. It was "
        "founded in Berlin, graduated from YC W23, and was acquired by ClickHouse "
        "in January 2026. The platform supports OpenTelemetry-native tracing and "
        "can be self-hosted with Docker Compose or Kubernetes."
    )

    print("📄 Summarizing with 'summarizer' prompt (production label) ...")
    summary = summarize(sample_text, style="bullet-point")
    print(f"   Result: {summary[:300]}\n")

    print("❓ Asking with 'qa-assistant' chat prompt ...")
    answer = ask_question("What is Docker Compose used for?", domain="DevOps")
    print(f"   Result: {answer[:300]}\n")

    langfuse.flush()

    print("=" * 60)
    print("  ✅ Done! Open http://localhost:3000 → Prompts")
    print("  You'll see 'summarizer' (2 versions) and 'qa-assistant'.")
    print("=" * 60)
