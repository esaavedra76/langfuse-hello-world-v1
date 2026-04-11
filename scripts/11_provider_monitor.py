#!/usr/bin/env python3
"""
11_provider_monitor.py — Multi-provider LLM health monitor.

Tests each configured LLM provider (Ollama, Azure, GCP, AWS) and reports
latency, availability, and basic response quality. Results are posted
as Langfuse scores for tracking over time.

Usage:
  python scripts/11_provider_monitor.py

The script automatically detects which providers have credentials
configured and skips the rest.

UI: After running, check Langfuse -> Tracing for traces tagged
    "provider-monitor" with latency/availability scores per provider.
"""

import os, sys, time

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from llm_client import (
    get_llm_client, get_model, get_provider,
    _FACTORIES, _DEFAULT_MODELS, _PROVIDER_MODEL_VARS,
)

langfuse = get_client()

TEST_PROMPT = "What is 2 + 2? Reply with just the number."
MAX_TOKENS = 50
TIMEOUT = 120  # seconds


# ── Provider detection ────────────────────────────────────────────────

def detect_available_providers() -> list[dict]:
    """Detect which LLM providers have credentials configured."""
    providers = []

    # Ollama — always available if OLLAMA_BASE_URL is set (default localhost)
    providers.append({
        "name": "ollama",
        "model": os.getenv("OLLAMA_MODEL", _DEFAULT_MODELS.get("ollama", "gemma4:e2b")),
        "available": True,
    })

    # Azure
    if os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("AZURE_OPENAI_API_KEY"):
        providers.append({
            "name": "azure",
            "model": os.getenv("AZURE_MODEL", _DEFAULT_MODELS.get("azure", "gpt-4o")),
            "available": True,
        })

    # GCP / Gemini
    if os.getenv("GEMINI_API_KEY"):
        providers.append({
            "name": "gcp",
            "model": os.getenv("GEMINI_MODEL", _DEFAULT_MODELS.get("gcp", "gemini-2.5-flash")),
            "available": True,
        })

    # AWS Bedrock
    if os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("AWS_PROFILE"):
        providers.append({
            "name": "aws",
            "model": os.getenv("BEDROCK_MODEL", _DEFAULT_MODELS.get("aws", "")),
            "available": True,
        })

    return providers


# ── Test a provider ──────────────────────────────────────────────────

@observe(name="provider-test", as_type="generation")
def test_provider(provider_name: str, model: str) -> dict:
    """Send a simple test prompt to a provider and measure response."""
    langfuse.update_current_generation(
        model=model,
        input=[{"role": "user", "content": TEST_PROMPT}],
        metadata={"provider": provider_name, "test_type": "availability"},
    )

    # Temporarily override the provider env var
    original_provider = os.environ.get("LLM_PROVIDER")
    original_model_var = _PROVIDER_MODEL_VARS.get(provider_name)
    original_model = os.environ.get(original_model_var) if original_model_var else None

    try:
        os.environ["LLM_PROVIDER"] = provider_name
        if original_model_var:
            os.environ[original_model_var] = model

        client = get_llm_client()
        t0 = time.perf_counter()
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": TEST_PROMPT}],
            max_tokens=MAX_TOKENS,
            temperature=0.0,
        )
        elapsed = time.perf_counter() - t0

        content = response.choices[0].message.content or ""
        usage = {}
        if response.usage:
            usage = {
                "input": response.usage.prompt_tokens,
                "output": response.usage.completion_tokens,
            }

        langfuse.update_current_generation(output=content, usage_details=usage or None)

        # Check if response contains "4" (basic sanity)
        correct = "4" in content

        return {
            "provider": provider_name,
            "model": model,
            "status": "success",
            "latency_s": round(elapsed, 2),
            "response": content[:100],
            "correct": correct,
            "tokens": usage,
        }
    except Exception as e:
        elapsed = time.perf_counter() - t0 if 't0' in dir() else 0
        return {
            "provider": provider_name,
            "model": model,
            "status": "error",
            "latency_s": round(elapsed, 2),
            "error": str(e),
            "correct": False,
        }
    finally:
        # Restore original env
        if original_provider:
            os.environ["LLM_PROVIDER"] = original_provider
        elif "LLM_PROVIDER" in os.environ:
            del os.environ["LLM_PROVIDER"]
        if original_model_var and original_model:
            os.environ[original_model_var] = original_model


# ── Main ─────────────────────────────────────────────────────────────

@observe(name="provider-monitor", as_type="chain")
def run_monitor() -> list[dict]:
    """Test all available providers and report results."""
    langfuse.update_current_span(metadata={"tags": ["provider-monitor"]})

    providers = detect_available_providers()
    results = []

    for p in providers:
        if not p["available"]:
            continue

        print(f"\n  Testing {p['name']} ({p['model']})...")
        result = test_provider(p["name"], p["model"])
        results.append(result)

        # Post scores
        trace_id = langfuse.get_current_trace_id()
        if trace_id:
            langfuse.create_score(
                trace_id=trace_id,
                name=f"provider-{p['name']}-available",
                value=1.0 if result["status"] == "success" else 0.0,
                data_type="NUMERIC",
                comment=f"{p['name']}: {result['status']}",
            )
            if result["status"] == "success":
                langfuse.create_score(
                    trace_id=trace_id,
                    name=f"provider-{p['name']}-latency",
                    value=result["latency_s"],
                    data_type="NUMERIC",
                    comment=f"{p['name']} response time: {result['latency_s']}s",
                )

        status = result["status"].upper()
        latency = result.get("latency_s", "?")
        print(f"  Result: {status} ({latency}s)")
        if result.get("error"):
            print(f"  Error:  {result['error'][:80]}")
        elif result.get("response"):
            print(f"  Reply:  {result['response'][:60]}")

    langfuse.update_current_span(output=results)
    return results


def main():
    print("=" * 60)
    print("  Demo 11: Multi-Provider LLM Monitor")
    print(f"  Current default: {get_provider()} / {get_model()}")
    print("=" * 60)

    results = run_monitor()
    langfuse.flush()

    # Summary table
    print("\n" + "=" * 60)
    print("  Provider Monitor Summary")
    print("=" * 60)
    print(f"  {'Provider':<12} {'Model':<25} {'Status':<10} {'Latency':<10} {'Correct'}")
    print(f"  {'-'*12} {'-'*25} {'-'*10} {'-'*10} {'-'*7}")
    for r in results:
        status = r["status"].upper()
        latency = f"{r.get('latency_s', '?')}s"
        correct = "yes" if r.get("correct") else "no"
        print(f"  {r['provider']:<12} {r['model']:<25} {status:<10} {latency:<10} {correct}")

    available = sum(1 for r in results if r["status"] == "success")
    print(f"\n  Providers available: {available}/{len(results)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
