#!/usr/bin/env python3
"""
10_synthetic_probes.py — End-to-end synthetic probes for service health.

Runs real user journeys against the stack to verify functionality beyond
simple health checks:
  1. A2A full journey: register agent -> send task -> verify response -> cleanup
  2. MCP Tools: call calculator + knowledge_lookup
  3. MCP IoT: query sensor data

Results are posted as Langfuse scores and logged for Prometheus/Loki.

Usage:
  python scripts/10_synthetic_probes.py
"""

import os, sys, json, time
import asyncio
import uuid
from fastmcp import Client

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

import requests
from langfuse import get_client, observe

langfuse = get_client()

# ── Configuration ─────────────────────────────────────────────────────
A2A_URL = os.getenv("A2A_SERVER_URL", "http://localhost:8003")
MCP_TOOLS_URL = os.getenv("MCP_TOOLS_SERVER_URL", "http://localhost:8002/mcp")
MCP_IOT_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8001/mcp")
TIMEOUT = float(os.getenv("PROBE_TIMEOUT", os.getenv("LLM_TIMEOUT", "300")))


async def call_tool(url, name, args):
    async with asyncio.timeout(TIMEOUT), Client(url) as client:
        result = await client.call_tool(name, args)
        return "\n".join(part.text for part in result.content if hasattr(part, "text"))


# ── Probe 1: A2A Full Journey ────────────────────────────────────────

@observe(name="probe-a2a-journey", as_type="chain")
def probe_a2a_full_journey() -> dict:
    """Test the complete A2A workflow: register, task, verify, cleanup."""
    langfuse.update_current_span(metadata={"probe": "a2a-journey"})
    steps = {}
    t0 = time.perf_counter()

    agent_id = None
    name = f"probe-{uuid.uuid4().hex}"
    try:
        # Step 1: Check health
        resp = requests.get(f"{A2A_URL}/health", timeout=TIMEOUT)
        resp.raise_for_status()
        steps["health"] = "ok"

        # Step 2: Register a test agent
        agent_data = {
            "name": name,
            "description": "Test agent for synthetic probes",
            "capabilities": ["testing", "probing"],
            "system_prompt": "You are a helpful test agent. Answer briefly.",
        }
        resp = requests.post(f"{A2A_URL}/agents", json=agent_data, timeout=TIMEOUT)
        resp.raise_for_status()
        agent = resp.json()
        agent_id = agent["agent_id"]
        steps["register"] = agent_id

        # Step 3: Send a task
        task_data = {
            "agent_name": name,
            "input_text": "What is Docker Compose?",
            "sender": "synthetic-probe",
        }
        resp = requests.post(f"{A2A_URL}/tasks/send", json=task_data, timeout=TIMEOUT)
        resp.raise_for_status()
        task_result = resp.json()
        steps["task_state"] = task_result.get("state", "unknown")
        steps["task_has_artifacts"] = len(task_result.get("artifacts", [])) > 0

        # Step 4: Verify response quality
        success = (
            task_result.get("state") == "completed"
            and steps["task_has_artifacts"]
            and len(task_result["artifacts"][0].get("content", "")) > 10
        )
        steps["success"] = success

    except Exception as e:
        steps["error"] = str(e)
        success = False
    finally:
        if agent_id:
            try:
                requests.delete(f"{A2A_URL}/agents/{agent_id}", timeout=TIMEOUT).raise_for_status()
                steps["cleanup"] = "ok"
            except requests.RequestException as exc:
                steps["cleanup"] = str(exc)
                success = False
        steps["success"] = success

    elapsed = time.perf_counter() - t0
    steps["elapsed_s"] = round(elapsed, 2)

    score = 1.0 if success else 0.0
    langfuse.score_current_trace(
        name="probe-a2a-journey",
        value=score,
        data_type="NUMERIC",
        comment=f"{'PASS' if success else 'FAIL'} in {elapsed:.1f}s",
    )
    langfuse.update_current_span(output=steps)
    return steps


# ── Probe 2: MCP Tools ──────────────────────────────────────────────

@observe(name="probe-mcp-tools", as_type="chain")
def probe_mcp_tools() -> dict:
    """Test MCP research tools: calculator and knowledge_lookup."""
    langfuse.update_current_span(metadata={"probe": "mcp-tools"})
    steps = {}
    t0 = time.perf_counter()
    success = True

    try:
        steps["sum"] = asyncio.run(call_tool(MCP_TOOLS_URL, "calculator", {"expression": "2 + 2"}))
        info = asyncio.run(call_tool(MCP_TOOLS_URL, "knowledge_lookup", {"topic": "python"}))
        steps["lookup"] = "python" in info.lower()
        success = steps["sum"].strip() == "Result: 4" and steps["lookup"]
    except Exception as e:
        steps["error"] = str(e)
        success = False

    elapsed = time.perf_counter() - t0
    steps["elapsed_s"] = round(elapsed, 2)
    steps["success"] = success

    langfuse.score_current_trace(
        name="probe-mcp-tools",
        value=1.0 if success else 0.0,
        data_type="NUMERIC",
        comment=f"{'PASS' if success else 'FAIL'} in {elapsed:.1f}s",
    )
    langfuse.update_current_span(output=steps)
    return steps


# ── Probe 3: MCP IoT ────────────────────────────────────────────────

@observe(name="probe-mcp-iot", as_type="chain")
def probe_mcp_iot() -> dict:
    """Test MCP IoT sensor server reachability."""
    langfuse.update_current_span(metadata={"probe": "mcp-iot"})
    steps = {}
    t0 = time.perf_counter()
    success = True

    try:
        sensors = json.loads(asyncio.run(call_tool(MCP_IOT_URL, "list_sensors", {})))
        steps["count"] = len(sensors)
        success = isinstance(sensors, list) and len(sensors) > 0
    except Exception as e:
        steps["error"] = str(e)
        success = False

    elapsed = time.perf_counter() - t0
    steps["elapsed_s"] = round(elapsed, 2)
    steps["success"] = success

    langfuse.score_current_trace(
        name="probe-mcp-iot",
        value=1.0 if success else 0.0,
        data_type="NUMERIC",
        comment=f"{'PASS' if success else 'FAIL'} in {elapsed:.1f}s",
    )
    langfuse.update_current_span(output=steps)
    return steps


# ── Main ─────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Demo 10: Synthetic Probes")
    print("=" * 60)

    probes = [
        ("A2A Full Journey", probe_a2a_full_journey),
        ("MCP Research Tools", probe_mcp_tools),
        ("MCP IoT Sensors", probe_mcp_iot),
    ]

    results = {}
    for name, probe_fn in probes:
        print(f"\n  Running: {name}...")
        try:
            result = probe_fn()
            status = "PASS" if result.get("success") else "FAIL"
            elapsed = result.get("elapsed_s", 0)
            print(f"  Result: {status} ({elapsed}s)")
            if result.get("error"):
                print(f"  Error:  {result['error']}")
            results[name] = result
        except Exception as e:
            print(f"  Error:  {e}")
            results[name] = {"success": False, "error": str(e)}

    langfuse.flush()

    # Summary
    print("\n" + "=" * 60)
    print("  Probe Summary")
    print("=" * 60)
    for name, result in results.items():
        status = "PASS" if result.get("success") else "FAIL"
        elapsed = result.get("elapsed_s", "?")
        print(f"  {name}: {status} ({elapsed}s)")

    passed = sum(1 for r in results.values() if r.get("success"))
    print(f"\n  Total: {passed}/{len(results)} passed")
    if passed != len(results):
        raise SystemExit(1)
    print("=" * 60)


if __name__ == "__main__":
    main()
