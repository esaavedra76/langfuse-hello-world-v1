"""
Lab 13 - A2A Orchestrator-Worker (Google ADK) [BAREBONE]

Orchestrator-worker pattern with remote A2A workers, driven by an ADK LlmAgent.
Self-contained — no imports from shared project modules.
"""

import asyncio
import json
import os
import re
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()

from labs._a2a_protocol import A2AClient


def _load_prompt(name: str, default: str) -> str:
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            return langfuse.get_prompt(name).prompt
        except Exception:
            pass
    return default


_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

import requests
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab13_a2a_orchestrator.json")
with open(_data_path, encoding="utf-8") as f:
    _data = json.load(f)
COMPLEX_TASKS = _data["complex_tasks"]

FRAMEWORK = "google-adk"

ORCH_PROMPT = _load_prompt("lab13_orchestrator", "Decompose the complex task into 2-5 independent subtasks. Return a JSON array of {subtask_id, description, worker_type} where worker_type is one of: research, design, security, testing, deployment.")
WORKER_PROMPT = _load_prompt("lab13_worker", "You are a {worker_type} specialist worker. Complete the assigned subtask concisely.")
COORD_PROMPT = _load_prompt("lab13_orchestrator_system", "You are an orchestrator. Call decompose_task, then execute_subtask for each, then synthesize into final answer.")

a2a_client = A2AClient()
_run_state = {"subtasks": [], "worker_results": [], "workers_spawned": 0}


def call_llm(messages, max_tokens=2048, temperature=0.7):
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": messages, "think": False, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }, timeout=300)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    langfuse.update_current_generation(input=messages, model=MODEL, metadata={"provider": _PROVIDER})
    c = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=c)
    return c


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


def decompose_task(task_description: str) -> str:
    """Decompose a complex task.

    Args:
        task_description: The task to decompose.
    """
    c = traced_llm_call(
        [{"role": "system", "content": ORCH_PROMPT},
         {"role": "user", "content": f"Complex task: {task_description}"}],
        temperature=0.1,
    )
    subtasks = []
    m = re.search(r'\[[\s\S]*\]', c)
    if m:
        try:
            subtasks = json.loads(m.group())
        except (json.JSONDecodeError, TypeError):
            pass
    if not subtasks:
        subtasks = [{"subtask_id": 1, "description": task_description, "worker_type": "research"}]
    _run_state["subtasks"] = subtasks
    return json.dumps(subtasks, indent=2)


def execute_subtask(subtask_description: str, worker_type: str) -> str:
    """Dispatch a subtask to an A2A worker.

    Args:
        subtask_description: The subtask.
        worker_type: research/design/security/testing/deployment.
    """
    a2a_client.register_agent(
        name=f"{worker_type}-worker",
        description=f"Worker specializing in {worker_type}",
        capabilities=[worker_type],
        system_prompt=WORKER_PROMPT.replace("{worker_type}", worker_type),
    )
    try:
        r = a2a_client.send_task(f"{worker_type}-worker", subtask_description, sender="orchestrator")
        _run_state["worker_results"].append(r)
        _run_state["workers_spawned"] += 1
        if r.get("state") == "completed" and r.get("artifacts"):
            return r["artifacts"][0]["content"]
        return f"Worker failed: {r.get('error', 'unknown')}"
    except Exception as e:
        _run_state["workers_spawned"] += 1
        return f"Worker failed: {e}"


model = LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA_BASE)
agent = LlmAgent(
    name="a2a_orchestrator",
    model=model,
    instruction=COORD_PROMPT,
    tools=[decompose_task, execute_subtask],
)


def run_agent(agent, text, *, app):
    runner = InMemoryRunner(agent=agent, app_name=app)

    async def _run():
        session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
        content = types.Content(role="user", parts=[types.Part(text=text)])
        out = ""
        async for ev in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
            if ev.is_final_response() and ev.content and ev.content.parts:
                out = "".join(p.text for p in ev.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


@observe(name="a2a-orchestrator-worker", as_type="agent")
def run_orchestrator(td: dict) -> dict:
    task = td["task"]
    expected_subtasks = td.get("expected_subtasks", [])
    expected_terms = td.get("expected_terms", [])

    _run_state["subtasks"] = []
    _run_state["worker_results"] = []
    _run_state["workers_spawned"] = 0
    a2a_client.clear_agents()

    langfuse.update_current_span(input=task, metadata={"pattern": "a2a-orchestrator-worker", "framework": FRAMEWORK})

    t0 = time.perf_counter()
    prompt = (f"Call decompose_task, then execute_subtask for each, then synthesize.\n\nTask: {task}")
    answer = run_agent(agent, prompt, app="lab13-barebone")
    elapsed = time.perf_counter() - t0

    subtasks = _run_state["subtasks"]
    wr = _run_state["worker_results"]
    ws = _run_state["workers_spawned"]

    gen_types = {st.get("worker_type", "").lower() for st in subtasks}
    dq = (sum(1 for es in expected_subtasks if any(es.lower() in gt for gt in gen_types)) /
          len(expected_subtasks)) if expected_subtasks else 1.0
    score_trace("decomposition-quality", dq)

    completed = sum(1 for r in wr if r.get("state") == "completed")
    total = len(wr) or 1
    score_trace("worker-completion", completed / total)
    score_trace("worker-count", float(ws))

    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN")

    langfuse.update_current_span(output=answer, metadata={"workers_spawned": ws, "elapsed_s": round(elapsed, 2)})
    return {"answer": answer, "decomposition_quality": dq, "workers_spawned": ws,
            "worker_completion": completed / total, "grounded": grounded}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 13: A2A Orchestrator-Worker (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, td in enumerate(COMPLEX_TASKS, 1):
        print(f"\n{'=' * 60}  Task {i}: {td['task']}")
        with propagate_attributes(tags=["lab-13", "a2a-orchestrator", FRAMEWORK, "barebone"]):
            r = run_orchestrator(td)
        print(f"  Workers: {r['workers_spawned']} | Completion: {r['worker_completion']:.2f}")
        print(f"  [Answer] {r['answer'][:300]}")

    langfuse.flush()
    print("=" * 70)
