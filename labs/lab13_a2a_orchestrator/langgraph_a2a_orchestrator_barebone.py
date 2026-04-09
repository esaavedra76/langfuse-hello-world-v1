"""
Lab 13 - A2A Orchestrator-Worker (LangGraph) [BAREBONE]

Orchestrator dynamically decomposes complex tasks into sub-tasks and
dispatches them to worker agents:
  1. Decompose: LLM breaks the task into 2-5 independent sub-tasks
  2. Dispatch Workers: Register A2A workers on the remote server for each sub-task type
  3. Execute: Workers run sub-tasks via A2A server (Ollama LLM inference)
  4. Synthesize: Orchestrator combines worker outputs into a final answer

Self-contained script -- no imports from shared project modules.
Uses LangGraph StateGraph with raw Ollama HTTP calls and Langfuse tracing.
Worker agents run on the remote A2A server (Docker container).
"""

import os, sys, json, re, time
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()

# -- Prompt loading (supports PROMPT_SOURCE=langfuse) ───────────────────

def _load_prompt(name: str, default: str) -> str:
    """Load prompt from Langfuse if PROMPT_SOURCE=langfuse, else use default."""
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            prompt = langfuse.get_prompt(name)
            return prompt.prompt
        except Exception:
            pass
    return default

_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

import requests
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# -- Test data ──────────────────────────────────────────────────────────

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab13_a2a_orchestrator.json")
with open(_data_path, encoding="utf-8") as f:
    _lab13_data = json.load(f)
COMPLEX_TASKS = _lab13_data["complex_tasks"]

FRAMEWORK = "langgraph"

# -- Inline prompts ─────────────────────────────────────────────────────

ORCHESTRATOR_PROMPT = _load_prompt("lab13_orchestrator", """You are an orchestrator agent. Your job is to decompose complex tasks into independent sub-tasks that can be executed by worker agents in parallel.

For each complex task:
1. Analyze what needs to be done
2. Break it into 2-5 independent sub-tasks that workers can handle
3. Each sub-task should be self-contained and specific
4. After workers complete, synthesize their results into a comprehensive answer

Output your decomposition as a JSON array:
[{"subtask_id": 1, "description": "specific task description", "worker_type": "research|design|security|testing|deployment"}]""")

WORKER_PROMPT = _load_prompt("lab13_worker", """You are a worker agent executing a specific sub-task assigned by an orchestrator. You specialize in: {worker_type}

Complete your assigned sub-task thoroughly. If relevant knowledge base documents are provided, ground your answer in them.

Rules:
- Focus only on your assigned sub-task
- Be specific and actionable
- Include concrete examples or steps where appropriate
- If the sub-task is unclear, do your best with reasonable assumptions""")

SYNTHESIZE_PROMPT = _load_prompt("lab13_synthesize", """You are an orchestrator synthesizing results from multiple parallel worker agents into a comprehensive final deliverable.

Rules:
- Organize worker outputs into a coherent structure
- Ensure all aspects of the original task are covered
- Resolve any contradictions between worker outputs
- Add transitions and context to connect the sections
- The result should read as a single cohesive document, not a list of fragments""")

# -- LLM helpers ────────────────────────────────────────────────────────


def call_llm(messages, max_tokens=2048, temperature=0.7):
    """Call the LLM -- auto-detects provider from LLM_PROVIDER."""
    if _PROVIDER == "gcp":
        api_key = os.environ["GEMINI_API_KEY"]
        contents, sys_parts = [], []
        for msg in messages:
            if msg["role"] == "system":
                sys_parts.append({"text": msg["content"] if isinstance(msg["content"], str) else str(msg["content"])})
                continue
            parts = []
            c = msg.get("content", "")
            if isinstance(c, str):
                parts.append({"text": c})
            if parts:
                contents.append({"role": "model" if msg["role"] == "assistant" else "user", "parts": parts})
        body = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}}
        if sys_parts:
            body["systemInstruction"] = {"parts": sys_parts}
        resp = requests.post(
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/{MODEL}:generateContent?key={api_key}",
            json=body, headers={"Content-Type": "application/json"}, timeout=300,
        )
        resp.raise_for_status()
        return "".join(p.get("text", "") for p in resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", []))
    # Default: Ollama native API
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": messages, "think": False, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }, timeout=300)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    """Langfuse-traced LLM call."""
    langfuse.update_current_generation(
        input=messages, model=MODEL, metadata={"provider": _PROVIDER},
    )
    content = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content)
    return content


# -- Scoring ────────────────────────────────────────────────────────────

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# -- Remote A2A client ─────────────────────────────────────────────────

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from labs._a2a_protocol import A2AClient

a2a_client = A2AClient()


def register_workers(subtasks):
    """Register worker agents on the remote A2A server for the given subtasks."""
    a2a_client.clear_agents()
    for st in subtasks:
        worker_type = st.get("worker_type", "research")
        a2a_client.register_agent(
            name=f"{worker_type}-worker",
            description=f"Worker agent specializing in {worker_type}",
            capabilities=[worker_type],
            system_prompt=WORKER_PROMPT.replace("{worker_type}", worker_type),
        )


# -- Graph state ────────────────────────────────────────────────────────

class OrchestratorState(TypedDict):
    task: str
    subtasks: list
    worker_results: list
    answer: str
    workers_spawned: int


# -- Graph nodes ────────────────────────────────────────────────────────

@observe(name="decompose")
def decompose_node(state: OrchestratorState) -> dict:
    task = state["task"]
    messages = [
        {"role": "system", "content": ORCHESTRATOR_PROMPT},
        {"role": "user", "content": f"Complex task: {task}"},
    ]
    content = traced_llm_call(messages, temperature=0.1)

    subtasks = []
    try:
        json_match = re.search(r'\[[\s\S]*\]', content)
        if json_match:
            subtasks = json.loads(json_match.group())
    except (json.JSONDecodeError, TypeError):
        subtasks = [{"subtask_id": 1, "description": task, "worker_type": "research"}]

    if not subtasks:
        subtasks = [{"subtask_id": 1, "description": task, "worker_type": "research"}]

    langfuse.update_current_span(
        input=task,
        output={"subtask_count": len(subtasks), "subtasks": subtasks},
    )
    return {"subtasks": subtasks}


@observe(name="dispatch-workers")
def dispatch_workers_node(state: OrchestratorState) -> dict:
    subtasks = state["subtasks"]
    register_workers(subtasks)
    results = []
    workers_spawned = 0

    for st in subtasks:
        worker_type = st.get("worker_type", "research")
        description = st.get("description", "")

        try:
            task_result = a2a_client.send_task(
                f"{worker_type}-worker", description, sender="orchestrator",
            )
            results.append(task_result)
            workers_spawned += 1
        except Exception as e:
            results.append({
                "worker_type": worker_type,
                "error": str(e),
                "state": "failed",
            })

    langfuse.update_current_span(
        output={
            "workers_spawned": workers_spawned,
            "completed": sum(1 for r in results if r.get("state") == "completed"),
            "failed": sum(1 for r in results if r.get("state") == "failed"),
        },
    )
    return {"worker_results": results, "workers_spawned": workers_spawned}


@observe(name="synthesize")
def synthesize_node(state: OrchestratorState) -> dict:
    task = state["task"]
    results = state["worker_results"]

    worker_outputs = []
    for r in results:
        if r.get("state") == "completed" and r.get("artifacts"):
            content = r["artifacts"][0]["content"] if r["artifacts"] else "(no output)"
            worker_outputs.append(f"[Worker]: {content}")

    if not worker_outputs:
        return {"answer": "No worker agents produced results."}

    messages = [
        {"role": "system", "content": SYNTHESIZE_PROMPT},
        {"role": "user", "content": (
            f"Original task: {task}\n\n"
            f"Worker results:\n" + "\n\n".join(worker_outputs)
        )},
    ]
    answer = traced_llm_call(messages)
    langfuse.update_current_span(output=answer[:500])
    return {"answer": answer}


# -- Build graph ────────────────────────────────────────────────────────

graph = StateGraph(OrchestratorState)
graph.add_node("decompose", decompose_node)
graph.add_node("dispatch_workers", dispatch_workers_node)
graph.add_node("synthesize", synthesize_node)

graph.add_edge(START, "decompose")
graph.add_edge("decompose", "dispatch_workers")
graph.add_edge("dispatch_workers", "synthesize")
graph.add_edge("synthesize", END)

orchestrator_agent = graph.compile()


# -- Agent entry point ──────────────────────────────────────────────────

@observe(name="a2a-orchestrator-worker", as_type="agent")
def run_orchestrator(task_data: dict) -> dict:
    task = task_data["task"]
    expected_subtasks = task_data.get("expected_subtasks", [])
    expected_terms = task_data.get("expected_terms", [])

    langfuse.update_current_span(
        input=task,
        metadata={
            "pattern": "a2a-orchestrator-worker",
            "framework": FRAMEWORK,
            "difficulty": task_data.get("difficulty"),
        },
    )

    t0 = time.perf_counter()
    result = orchestrator_agent.invoke({
        "task": task,
        "subtasks": [],
        "worker_results": [],
        "answer": "",
        "workers_spawned": 0,
    })
    elapsed = time.perf_counter() - t0

    answer = result.get("answer", "(no answer)")
    subtasks = result.get("subtasks", [])
    worker_results = result.get("worker_results", [])
    workers_spawned = result.get("workers_spawned", 0)

    # Score: decomposition-quality (NUMERIC 0.0-1.0)
    generated_types = {st.get("worker_type", "").lower() for st in subtasks}
    if expected_subtasks:
        decomp_quality = sum(
            1 for es in expected_subtasks if any(es.lower() in gt for gt in generated_types)
        ) / len(expected_subtasks)
    else:
        decomp_quality = 1.0
    score_trace(
        "decomposition-quality", decomp_quality,
        comment=f"Expected: {expected_subtasks}, Generated: {list(generated_types)}",
    )

    # Score: worker-completion (NUMERIC 0.0-1.0)
    completed = sum(1 for r in worker_results if r.get("state") == "completed")
    total = len(worker_results) or 1
    score_trace(
        "worker-completion", float(completed) / total,
        comment=f"Completed {completed}/{total} workers",
    )

    # Score: answer-grounded (BOOLEAN)
    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace(
        "answer-grounded", grounded,
        data_type="BOOLEAN",
        comment=f"Expected terms: {expected_terms}" if expected_terms else "No expected terms",
    )

    # Score: worker-count (NUMERIC)
    score_trace(
        "worker-count", float(workers_spawned),
        comment=f"Spawned {workers_spawned} worker agents",
    )

    langfuse.update_current_span(
        output=answer,
        metadata={
            "decomposition_quality": decomp_quality,
            "workers_spawned": workers_spawned,
            "worker_completion": completed / total,
            "elapsed_s": round(elapsed, 2),
        },
    )

    return {
        "answer": answer,
        "decomposition_quality": decomp_quality,
        "workers_spawned": workers_spawned,
        "worker_completion": completed / total,
        "grounded": grounded,
    }


# -- Main ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 13: A2A Orchestrator-Worker (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, task_data in enumerate(COMPLEX_TASKS, 1):
        task = task_data["task"]
        print(f"\n{'=' * 60}")
        print(f"  Task {i}/{len(COMPLEX_TASKS)} [{task_data.get('difficulty', '?')}]")
        print(f"  Input: {task}")

        with propagate_attributes(
            tags=["lab-13", "a2a-orchestrator", FRAMEWORK, "barebone"],
            metadata={"pattern": "a2a-orchestrator-worker"},
        ):
            t0 = time.perf_counter()
            result = run_orchestrator(task_data)
            elapsed = time.perf_counter() - t0

        print(f"  Workers: {result['workers_spawned']} | Completion: {result['worker_completion']:.2f}")
        print(f"  Decomposition quality: {result['decomposition_quality']:.2f}")
        answer_display = result["answer"][:300] + ("..." if len(result["answer"]) > 300 else "")
        print(f"  [Answer] {answer_display}")
        print(f"  Grounded: {result['grounded']}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
