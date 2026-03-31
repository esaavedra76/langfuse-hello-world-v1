#!/usr/bin/env python3
"""
02_prompt_management.py — Demonstrates Langfuse Prompt Management.

Prompts change far more often than code. Langfuse lets you version, label,
and deploy prompts independently from your application code.

Shows:
  - Creating text and chat prompts via the SDK
  - Versioning prompts (v1=production, v2=staging)
  - Fetching and compiling prompts at runtime with variable substitution
  - Linking prompts to generations so you can track which version produced what

UI: After running, go to Prompts (sidebar) to see 'summarizer' (2 versions)
    and 'qa-assistant'. Click a version → Linked Generations to see traces.
"""

import os, sys
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
# SDK v3 requires request wrapper objects for prompt creation.
# See docs/known-issues-and-fixes.md, issue #5d.
from langfuse.api.resources.prompts.types import CreateTextPromptRequest, CreateChatPromptRequest
from ollama_client import OllamaClient
from prompt_loader import load_prompt

langfuse = get_client()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

openai_client = OllamaClient()


# ---------------------------------------------------------------------------
# Step 1: Create prompts programmatically
# ---------------------------------------------------------------------------
def create_prompts():
    """Create two versions of a summarization prompt and one chat prompt.

    Each call to prompts.create() creates a new version. Labels like
    "production" and "staging" let you control which version your code uses
    without changing code — just move the label.

    Note: SDK v3 requires wrapping args in CreateTextPromptRequest /
    CreateChatPromptRequest. Direct kwargs (name=..., prompt=...) won't work.
    """
    # v1: simple template, labeled "production"
    print("���� Creating prompt 'summarizer' v1 ...")
    langfuse.api.prompts.create(request=CreateTextPromptRequest(
        name="summarizer",
        prompt=load_prompt("02_summarizer_v1.txt"),       # "Summarize ... {{style}} ... {{text}}"
        labels=["production"],
        config={"model": MODEL, "temperature": 0.3, "max_tokens": 150},
    ))

    # v2: improved template with rules, labeled "staging"
    print("📝 Creating prompt 'summarizer' v2 (improved) ...")
    langfuse.api.prompts.create(request=CreateTextPromptRequest(
        name="summarizer",
        prompt=load_prompt("02_summarizer_v2.txt"),       # More detailed with rules
        labels=["staging"],
        config={"model": MODEL, "temperature": 0.2, "max_tokens": 100},
    ))

    # Chat prompt: multi-message template with {{domain}} and {{question}}
    qa_system = load_prompt("02_qa_assistant_system.txt")
    print("📝 Creating chat prompt 'qa-assistant' ...")
    langfuse.api.prompts.create(request=CreateChatPromptRequest(
        name="qa-assistant",
        type="chat",
        prompt=[
            {"role": "system", "content": qa_system},     # "You are a helpful assistant specializing in {{domain}}..."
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
    """Fetch the 'summarizer' prompt by label and use it.

    Key points:
    - get_prompt() fetches by name + label (not version number).
    - prompt.compile() substitutes {{variables}} in the template.
    - prompt.config stores model params alongside the prompt.
    - prompt=prompt in update_current_generation() creates the link visible
      in Prompts → Linked Generations. Without it, the link is missing.
    - as_type="generation" on @observe is required for update_current_generation()
      to work. Without it, a span is created and the update is silently ignored.
    """
    prompt = langfuse.get_prompt("summarizer", label="production")
    compiled = prompt.compile(text=text, style=style)
    config = prompt.config

    langfuse.update_current_generation(
        model=config.get("model", MODEL),
        input=compiled,
        prompt=prompt,  # Links this generation to the prompt version in the UI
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
    """Fetch the chat prompt and use it.

    Chat prompts return a list of messages when compiled, which can be passed
    directly to the LLM. The prompt= parameter links this generation to the
    prompt version.
    """
    prompt = langfuse.get_prompt("qa-assistant", type="chat", label="production")
    messages = prompt.compile(question=question, domain=domain)
    config = prompt.config

    langfuse.update_current_generation(
        model=config.get("model", MODEL),
        input=messages,
        prompt=prompt,  # Links this generation to the chat prompt version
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

    sample_text = load_prompt("02_sample_text.txt")

    print("📄 Summarizing with 'summarizer' prompt (production label) ...")
    summary = summarize(sample_text, style="bullet-point")
    print(f"   Result: {summary[:300]}\n")

    print("❓ Asking with 'qa-assistant' chat prompt ...")
    answer = ask_question("What is Docker Compose used for?", domain="DevOps")
    print(f"   Result: {answer[:300]}\n")

    langfuse.flush()

    print("=" * 60)
    print("  ✅ Done! Open http://localhost:3000 → Prompts (sidebar)")
    print("  You'll see 'summarizer' (2 versions) and 'qa-assistant'.")
    print("  Click a version → Linked Generations to see which traces used it.")
    print("=" * 60)
