#!/usr/bin/env python3
"""
07_cost_tracking.py — Demonstrates cost and token tracking (SDK v4).

LLM API calls cost money. Without tracking, you don't know where your budget
goes until the bill arrives. Cost tracking turns "we spent $X" into
"feature A costs $Y per request for user Z."

Shows:
  - Registering a custom model with pricing in Langfuse (via REST API)
  - Manually reporting token usage (input/output) on generations
  - Reporting cost details alongside usage
  - Tracking costs per user and per feature tag via propagate_attributes()

UI: After running, go to Dashboards (sidebar) for cost/token charts.
    Go to Tracing (sidebar) to see per-trace token counts and cost.
    Go to Users (sidebar) to compare cost per user (alice, bob, charlie).
"""

import os, sys
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

import requests as http_requests  # Renamed to avoid conflict with other imports
from langfuse import get_client, observe, propagate_attributes
from ollama_client import OllamaClient
from prompt_loader import load_prompt, load_json

langfuse = get_client()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

openai_client = OllamaClient()


# ---------------------------------------------------------------------------
# Step 1: Create a custom model definition with pricing
# ---------------------------------------------------------------------------

def setup_model_pricing():
    """Register the Ollama model with hypothetical pricing in Langfuse.

    In production, you'd set real pricing (e.g., OpenAI's per-token rates).
    Here we use fictional prices to demonstrate the cost tracking UI.

    SDK v4 doesn't expose a top-level method for model definitions,
    so we use the Langfuse REST API directly.
    """
    print("💰 Creating custom model definition with pricing ...")

    host = os.getenv("LANGFUSE_HOST", "http://localhost:3000")
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "")

    try:
        resp = http_requests.post(
            f"{host}/api/public/models",
            auth=(public_key, secret_key),
            json={
                "modelName": MODEL,
                "matchPattern": MODEL.replace(".", r"\."),
                "unit": "TOKENS",
                "inputPrice": 0.0001,
                "outputPrice": 0.0002,
                "totalPrice": None,
                "tokenizerId": "openai",
                "tokenizerConfig": {"tokenizerModel": "gpt-3.5-turbo"},
            },
            timeout=10,
        )
        if resp.status_code in (200, 201):
            print(f"✅ Model '{MODEL}' registered with pricing.\n")
        elif resp.status_code == 409:
            print(f"   Model '{MODEL}' already exists, skipping.\n")
        else:
            print(f"   Note: Model creation returned {resp.status_code}: {resp.text[:100]}\n")
    except Exception as e:
        print(f"   Note: Could not create model definition: {e}\n")


# ---------------------------------------------------------------------------
# Step 2: Generate with detailed usage tracking
# ---------------------------------------------------------------------------

@observe(name="cost-tracked-pipeline")
def tracked_generation(prompt: str, user_id: str, tag: str) -> str:
    """Generate a response with explicit cost and usage tracking.

    Uses propagate_attributes() to set user_id and tags on all spans,
    so Langfuse can aggregate costs in the Users and Dashboards views.

    The generation span reports both:
      - usage_details: raw token counts (input/output)
      - cost_details: dollar amounts calculated from the model pricing
    """
    # Create a generation span with explicit cost tracking
    with propagate_attributes(user_id=user_id, tags=["demo-cost", tag]):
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

            # Report token usage AND cost. Langfuse can also calculate cost
            # automatically from the model definition, but explicit cost_details
            # gives you more control.
            gen.update(
                output=answer,
                usage_details={
                    "input": input_tokens,
                    "output": output_tokens,
                },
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

    # Load scenarios from external file — each has a prompt, user, and feature tag
    scenarios = load_json("07_scenarios.json")

    for s in scenarios:
        print(f"\n👤 {s['user']} | 🏷️ {s['tag']}")
        print(f"❓ {s['prompt']}")
        answer = tracked_generation(s["prompt"], s["user"], s["tag"])
        print(f"💬 {answer[:120]}...")

    langfuse.flush()

    print("\n" + "=" * 60)
    print("  ✅ Done! Open http://localhost:3000 →")
    print("     • Dashboards (sidebar): cost and token usage charts")
    print("     • Tracing (sidebar): each trace shows token counts and cost")
    print("     • Users (sidebar): compare cost per user (alice, bob, charlie)")
    print("     • Filter by tags in Tracing to see cost per feature")
    print("=" * 60)
