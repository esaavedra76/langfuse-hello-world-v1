#!/usr/bin/env python3
"""
00_setup.py — Pull the Ollama model and verify connectivity.
Run this ONCE after `docker compose up -d` and waiting ~2-3 minutes.
"""

import os, sys, time, requests

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
from prompt_loader import load_prompt

load_dotenv()

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "http://localhost:3000")
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")


def wait_for_service(name: str, url: str, max_retries: int = 30):
    """Poll a URL until it responds."""
    print(f"⏳ Waiting for {name} at {url} ...")
    for i in range(max_retries):
        try:
            r = requests.get(url, timeout=3)
            if r.status_code < 500:
                print(f"✅ {name} is ready!")
                return True
        except requests.ConnectionError:
            pass
        time.sleep(2)
    print(f"❌ {name} not reachable after {max_retries * 2}s")
    return False


def pull_model(model: str):
    """Pull an Ollama model (streaming)."""
    print(f"\n📦 Pulling model '{model}' (this may take a few minutes) ...")
    resp = requests.post(
        f"{OLLAMA_BASE}/api/pull",
        json={"name": model},
        stream=True,
        timeout=600,
    )
    for line in resp.iter_lines():
        if line:
            import json
            data = json.loads(line)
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
    """Check Langfuse API health."""
    pk = os.getenv("LANGFUSE_PUBLIC_KEY")
    sk = os.getenv("LANGFUSE_SECRET_KEY")
    r = requests.get(
        f"{LANGFUSE_HOST}/api/public/health",
        auth=(pk, sk),
        timeout=5,
    )
    print(f"   Langfuse health: {r.json()}")


if __name__ == "__main__":
    print("=" * 60)
    print("  Langfuse Hello World — Setup")
    print("=" * 60)

    # 1. Wait for services
    wait_for_service("Ollama", f"{OLLAMA_BASE}/api/tags")
    wait_for_service("Langfuse", f"{LANGFUSE_HOST}/api/public/health")
    verify_langfuse()

    # 2. Pull the model
    pull_model(MODEL)

    # 3. Quick smoke test
    print("🧪 Smoke test: generating a response from Ollama ...")
    r = requests.post(
        f"{OLLAMA_BASE}/api/generate",
        json={"model": MODEL, "prompt": load_prompt("00_smoke_test.txt"), "stream": False},
        timeout=300,
    )
    print(f"   Ollama says: {r.json().get('response', '(no response)')}\n")

    print("=" * 60)
    print("  Setup complete! Run the demos in order:")
    print("    python scripts/01_tracing_basics.py")
    print("    python scripts/02_prompt_management.py")
    print("    python scripts/03_sessions_and_users.py")
    print("    python scripts/04_datasets_and_experiments.py")
    print("    python scripts/05_scores_and_feedback.py")
    print("    python scripts/06_llm_as_judge_evals.py")
    print("    python scripts/07_cost_tracking.py")
    print("  Then open http://localhost:3000 to explore!")
    print("=" * 60)
