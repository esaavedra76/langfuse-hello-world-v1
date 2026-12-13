#!/usr/bin/env python3
"""
00_setup.py — Pull the Ollama model and verify connectivity.

Run this ONCE after ``docker compose up -d`` and waiting ~2-3 minutes.
It performs three checks:
  1. Waits for Ollama and Langfuse to become reachable.
  2. Pulls the configured model into Ollama (streaming progress).
  3. Runs a quick smoke test to confirm the model generates output.

After this script succeeds you can run the demo scripts (01–07) in order.
"""

import os, sys, time, requests

# Fix Windows console encoding so emoji characters don't crash the script.
# See docs/known-issues-and-fixes.md, issue #4.
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
from prompt_loader import load_prompt
from llm_client import get_provider, get_model, get_llm_client

load_dotenv()

# Read connection details from .env (set in docker-compose.yml).
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LANGFUSE_HOST = (os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST", "http://localhost:3000")).rstrip("/")
MODEL = get_model()
PROVIDER = get_provider()


def wait_for_service(name: str, url: str, max_retries: int = 30):
    """Require a successful response from the actual endpoint."""
    print(f"⏳ Waiting for {name} at {url} ...")
    for i in range(max_retries):
        try:
            r = requests.get(url, timeout=3, allow_redirects=False)
            if r.status_code == 200:
                print(f"✅ {name} is ready!")
                return True
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(2)
    raise SystemExit(f"{name} did not become ready at {url}")


def pull_model(model: str):
    """Download an Ollama model, printing streaming progress."""
    print(f"\n📦 Pulling model '{model}' (this may take a few minutes) ...")
    resp = requests.post(
        f"{OLLAMA_BASE}/api/pull",
        json={"name": model},
        stream=True,
        timeout=600,
    )
    resp.raise_for_status()
    for line in resp.iter_lines():
        if line:
            import json
            data = json.loads(line)
            if "error" in data:
                raise SystemExit(data["error"])
            status = data.get("status", "")
            if "pulling" in status or "downloading" in status:
                total = data.get("total", 0)
                completed = data.get("completed", 0)
                if total:
                    pct = completed / total * 100
                    print(f"   {status}: {pct:.0f}%", end="\r")
                else:
                    print(f"   {status}", end="\r")
            else:
                print(f"   {status}")
    print(f"✅ Model '{model}' is ready!\n")


def verify_langfuse():
    """The public readiness endpoint alone cannot validate project credentials."""
    from langfuse import get_client

    if not get_client().auth_check():
        raise SystemExit("Langfuse rejected the project keys. Check your .env.")
    print("   Langfuse project authentication succeeded.")


if __name__ == "__main__":
    print("=" * 60)
    print("  Langfuse Hello World — Setup")
    print(f"  Provider: {PROVIDER} | Model: {MODEL}")
    print("=" * 60)

    # 1. Wait for Langfuse (always needed).
    wait_for_service("Langfuse", f"{LANGFUSE_HOST}/api/public/ready")
    verify_langfuse()

    if PROVIDER == "ollama":
        # Ollama-specific setup: wait for server, pull model, smoke test.
        wait_for_service("Ollama", f"{OLLAMA_BASE}/api/tags")
        pull_model(MODEL)

        print("🧪 Smoke test: generating a response from Ollama ...")
        r = requests.post(
            f"{OLLAMA_BASE}/api/generate",
            json={"model": MODEL, "prompt": load_prompt("00_smoke_test.txt"), "stream": False},
            timeout=300,
        )
        r.raise_for_status()
        answer = r.json().get("response", "").strip()
        if not answer:
            raise SystemExit("Ollama returned an empty smoke-test response.")
        print(f"   Ollama says: {answer}\n")
    else:
        # Cloud provider smoke test — use the unified client.
        print(f"🧪 Smoke test: generating a response via {PROVIDER} ...")
        client = get_llm_client()
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": load_prompt("00_smoke_test.txt")}],
            max_tokens=100,
        )
        print(f"   LLM says: {response.choices[0].message.content}\n")

    print("=" * 60)
    print("  Setup complete! Run the demos in order:")
    print("    python scripts/01_tracing_basics.py")
    print("    python scripts/02_prompt_management.py")
    print("    python scripts/03_sessions_and_users.py")
    print("    python scripts/04_datasets_and_experiments.py")
    print("    python scripts/05_scores_and_feedback.py")
    print("    python scripts/06_llm_as_judge_evals.py")
    print("    python scripts/07_cost_tracking.py")
    print(f"  Then open {LANGFUSE_HOST} to explore!")
    print("=" * 60)
