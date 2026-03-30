#!/usr/bin/env python3
"""
07_cost_tracking.py — Demonstrates cost and token tracking.

Shows:
  - Manually reporting token usage on generations
  - Creating a custom model definition with pricing
  - Viewing cost breakdowns in the dashboard
  - Aggregating costs by user, session, and tags
"""

import os, sys, uuid
from datetime import datetime, timezone
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from langfuse.api.ingestion.types import IngestionEvent_TraceCreate, TraceBody
from ollama_client import OllamaClient
from prompt_loader import load_prompt

langfuse = get_client()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

openai_client = OllamaClient()


# ---------------------------------------------------------------------------
# Step 1: Create a custom model definition with pricing
# ---------------------------------------------------------------------------
def setup_model_pricing():
    """Register the Ollama model with hypothetical pricing in Langfuse."""
    print("💰 Creating custom model definition with pricing ...")
    try:
        langfuse.api.models.create(
            model_name=MODEL,
            match_pattern=MODEL.replace(".", r"\."),  # Regex pattern
            unit="TOKENS",
            input_price=0.0001,   # $0.0001 per input token (hypothetical)
            output_price=0.0002,  # $0.0002 per output token (hypothetical)
            total_price=None,
            tokenizer_id="openai",
            tokenizer_config={"tokenizerModel": "gpt-3.5-turbo"},
        )
        print(f"✅ Model '{MODEL}' registered with pricing.\n")
    except Exception as e:
        if "already exists" in str(e).lower() or "409" in str(e):
            print(f"   Model '{MODEL}' already exists, skipping.\n")
        else:
            print(f"   Note: {e}\n")


# ---------------------------------------------------------------------------
# Step 2: Generate with detailed usage tracking
# ---------------------------------------------------------------------------
@observe(name="cost-tracked-pipeline")
def tracked_generation(prompt: str, user_id: str, tag: str) -> str:
    """Generate with explicit cost tracking."""
    trace_id = langfuse.get_current_trace_id()
    langfuse.api.ingestion.batch(batch=[
        IngestionEvent_TraceCreate(
            id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            body=TraceBody(
                id=trace_id,
                user_id=user_id,
                tags=["demo-cost", tag],
            ),
        ),
    ])

    with langfuse.start_as_current_observation(name="llm-call", as_type="generation", model=MODEL) as gen:
        messages = [
            {"role": "system", "content": load_prompt("07_cost_tracking_system.txt")},
            {"role": "user", "content": prompt},
        ]
        gen.update(input=messages)

        response = openai_client.chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=200,
            temperature=0.5,
        )

        answer = response.choices[0].message.content
        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0

        # Report detailed usage — Langfuse will calculate cost from the model definition
        gen.update(
            output=answer,
            usage_details={
                "input": input_tokens,
                "output": output_tokens,
            },
            # You can also report cost directly:
            cost_details={
                "input": input_tokens * 0.0001,
                "output": output_tokens * 0.0002,
            },
        )

        print(f"   Tokens: {input_tokens} in / {output_tokens} out")
        est_cost = input_tokens * 0.0001 + output_tokens * 0.0002
        print(f"   Est. cost: ${est_cost:.6f}")

    return answer


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  Demo 07: Cost & Usage Tracking")
    print("=" * 60)

    setup_model_pricing()

    # Simulate usage from different users and features
    scenarios = [
        {"prompt": "What is Docker?", "user": "alice", "tag": "feature-search"},
        {"prompt": "Write a short poem about code.", "user": "alice", "tag": "feature-creative"},
        {"prompt": "Explain REST APIs.", "user": "bob", "tag": "feature-search"},
        {"prompt": "How do I deploy to Kubernetes?", "user": "bob", "tag": "feature-search"},
        {"prompt": "Tell me a joke.", "user": "charlie", "tag": "feature-creative"},
        {"prompt": "What is ClickHouse?", "user": "charlie", "tag": "feature-search"},
        {"prompt": "Summarize the benefits of open source.", "user": "alice", "tag": "feature-summary"},
        {"prompt": "What is the meaning of DevOps?", "user": "bob", "tag": "feature-search"},
    ]

    for s in scenarios:
        print(f"\n👤 {s['user']} | 🏷️ {s['tag']}")
        print(f"❓ {s['prompt']}")
        answer = tracked_generation(s["prompt"], s["user"], s["tag"])
        print(f"💬 {answer[:120]}...")

    langfuse.flush()

    print("\n" + "=" * 60)
    print("  ✅ Done! Open http://localhost:3000 →")
    print("     • Dashboard: see cost and token usage charts")
    print("     • Traces: each trace shows token counts and cost")
    print("     • Users: compare cost per user (alice, bob, charlie)")
    print("     • Filter by tags to see cost per feature")
    print("=" * 60)
