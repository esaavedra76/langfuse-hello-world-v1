#!/usr/bin/env python3
"""
11_provider_monitor.py — Multi-provider LLM health monitor.

Tests the selected LLM provider and reports
latency, availability, and basic response quality. Results are posted
as Langfuse scores for tracking over time.

Usage:
  python scripts/11_provider_monitor.py

Set LLM_MONITOR_PROVIDERS explicitly to compare a comma-separated list.

UI: After running, check Langfuse -> Tracing for traces tagged
    "provider-monitor" with latency/availability scores per provider.
"""

import os, sys, time

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from llm_client import get_llm_client, get_model, get_provider

langfuse = get_client()

TEST_PROMPT = "What is 2 + 2? Reply with just the number."
MAX_TOKENS = int(os.getenv("MONITOR_MAX_TOKENS", "50"))


# ── Provider detection ────────────────────────────────────────────────

def detect_available_providers() -> list[dict]:
    """Credentials alone do not authorize a paid provider probe."""
    names = os.getenv("LLM_MONITOR_PROVIDERS", "").strip() or get_provider()
    selected = dict.fromkeys(get_provider(name.strip()) for name in names.split(",") if name.strip())
    return [{"name": name, "model": get_model(name), "available": True} for name in selected]


# ── Test a provider ──────────────────────────────────────────────────

@observe(name="provider-test", as_type="generation")
def test_provider(provider_name: str, model: str) -> dict:
    """Send a simple test prompt to a provider and measure response."""
    langfuse.update_current_generation(
        model=model,
        input=[{"role": "user", "content": TEST_PROMPT}],
        metadata={"provider": provider_name, "test_type": "availability"},
    )

    try:
        client = get_llm_client(provider_name)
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
        correct = content.strip().rstrip(".") == "4"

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
