"""
Lab 13 - A2A Orchestrator-Worker (smolagents) [BAREBONE]

Orchestrator dynamically decomposes complex tasks into sub-tasks and
dispatches them to worker agents:
  1. Decompose: @tool function breaks the task into independent sub-tasks
  2. Execute: @tool function dispatches each sub-task to a worker
  3. Workers search knowledge base and produce results
  4. Agent synthesizes worker outputs into a final answer

Self-contained script -- no imports from shared project modules.
Uses smolagents ToolCallingAgent with raw Ollama HTTP calls and Langfuse tracing.
"""

import os, sys, json, re, time, uuid
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()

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
from smolagents import ToolCallingAgent, tool, OpenAIServerModel

if _PROVIDER == "ollama":
    sm_model = OpenAIServerModel(model_id=MODEL, api_base=f"{OLLAMA_BASE}/v1", api_key="ollama")
elif _PROVIDER == "gcp":
    sm_model = OpenAIServerModel(model_id=MODEL, api_base="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=os.environ["GEMINI_API_KEY"])
else:
    sm_model = OpenAIServerModel(model_id=MODEL)

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab13_a2a_orchestrator.json")
with open(_data_path, encoding="utf-8") as f:
    _lab13_data = json.load(f)
KNOWLEDGE_BASE = _lab13_data["knowledge_base"]
COMPLEX_TASKS = _lab13_data["complex_tasks"]

FRAMEWORK = "smolagents"

ORCHESTRATOR_PROMPT = _load_prompt("lab13_orchestrator", """You are an orchestrator agent. Decompose complex tasks into 2-5 independent sub-tasks.

Output your decomposition as a JSON array:
[{"subtask_id": 1, "description": "specific task description", "worker_type": "research|design|security|testing|deployment"}]""")

WORKER_PROMPT = _load_prompt("lab13_worker", """You are a worker agent executing a specific sub-task assigned by an orchestrator. You specialize in: {worker_type}

Complete your assigned sub-task thoroughly. If relevant knowledge base documents are provided, ground your answer in them.

Rules:
- Focus only on your assigned sub-task
- Be specific and actionable
- Include concrete examples or steps where appropriate""")


def call_llm(messages, max_tokens=2048, temperature=0.7):
    if _PROVIDER == "gcp":
        api_key = os.environ["GEMINI_API_KEY"]
        contents, sys_parts = [], []
        for msg in messages:
            if msg["role"] == "system":
                sys_parts.append({"text": msg["content"]})
                continue
            contents.append({"role": "model" if msg["role"] == "assistant" else "user", "parts": [{"text": msg.get("content", "")}]})
        body = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}}
        if sys_parts:
            body["systemInstruction"] = {"parts": sys_parts}
        resp = requests.post(
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/{MODEL}:generateContent?key={api_key}",
            json=body, headers={"Content-Type": "application/json"}, timeout=300,
        )
        resp.raise_for_status()
        return "".join(p.get("text", "") for p in resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", []))
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": messages, "think": False, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }, timeout=300)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    langfuse.update_current_generation(input=messages, model=MODEL, metadata={"provider": _PROVIDER})
    content = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content)
    return content


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


def search_kb(query, top_k=3):
    query_terms = set(query.lower().split())
    scores = []
    for doc in KNOWLEDGE_BASE:
        text = doc["content"].lower()
        score = sum(min(text.count(t), 3) for t in query_terms if len(t) > 2)
        if score > 0:
            scores.append((score, doc))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scores[:top_k]]


_run_state = {"subtasks": [], "worker_results": [], "workers_spawned": 0}


@tool
def decompose_task(task_description: str) -> str:
    """Decompose a complex task into 2-5 independent sub-tasks. Returns JSON array with subtask_id, description, and worker_type.

    Args:
        task_description: The complex task to decompose into sub-tasks.

    Returns:
        JSON array of sub-tasks with subtask_id, description, and worker_type.
    """
    messages = [
        {"role": "system", "content": ORCHESTRATOR_PROMPT},
        {"role": "user", "content": f"Complex task: {task_description}"},
    ]
    content = traced_llm_call(messages, temperature=0.1)
    subtasks = []
    try:
        m = re.search(r'\[[\s\S]*\]', content)
        if m:
            subtasks = json.loads(m.group())
    except (json.JSONDecodeError, TypeError):
        subtasks = [{"subtask_id": 1, "description": task_description, "worker_type": "research"}]
    if not subtasks:
        subtasks = [{"subtask_id": 1, "description": task_description, "worker_type": "research"}]
    _run_state["subtasks"] = subtasks
    return json.dumps(subtasks, indent=2)


@tool
def execute_subtask(subtask_description: str, worker_type: str) -> str:
    """Execute a single sub-task by dispatching it to a worker agent with knowledge base access.

    Args:
        subtask_description: The specific sub-task description to execute.
        worker_type: Type of worker (research, design, security, testing, deployment).

    Returns:
        The worker's output for this sub-task.
    """
    prompt = WORKER_PROMPT.replace("{worker_type}", worker_type)
    docs = search_kb(subtask_description)
    context = ""
    if docs:
        context = "\n\nRelevant knowledge:\n" + "\n".join(
            f"[{d['id']}] {d['title']}: {d['content']}" for d in docs
        )
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Sub-task: {subtask_description}{context}"},
    ]
    result = traced_llm_call(messages)
    _run_state["worker_results"].append({"state": "completed", "worker_type": worker_type, "output": result[:200]})
    _run_state["workers_spawned"] += 1
    return result


@tool
def search_knowledge(query: str) -> str:
    """Search the knowledge base for relevant documents.

    Args:
        query: The search query to find relevant documents.

    Returns:
        Matching document chunks with IDs, titles, and content.
    """
    docs = search_kb(query)
    if not docs:
        return "No documents matched the query."
    return "\n\n".join(f"[{d['id']}] {d['title']}: {d['content']}" for d in docs)


agent = ToolCallingAgent(tools=[decompose_task, execute_subtask, search_knowledge], model=sm_model, max_steps=12)


@observe(name="a2a-orchestrator-worker", as_type="agent")
def run_orchestrator(task_data: dict) -> dict:
    task = task_data["task"]
    expected_subtasks = task_data.get("expected_subtasks", [])
    expected_terms = task_data.get("expected_terms", [])

    _run_state["subtasks"] = []
    _run_state["worker_results"] = []
    _run_state["workers_spawned"] = 0

    langfuse.update_current_span(input=task, metadata={"pattern": "a2a-orchestrator-worker", "framework": FRAMEWORK, "difficulty": task_data.get("difficulty")})

    t0 = time.perf_counter()
    result = agent.run(
        f"You are an orchestrator. For this complex task:\n"
        f"1. First call decompose_task to break it into sub-tasks\n"
        f"2. Then call execute_subtask for each sub-task\n"
        f"3. Finally synthesize all worker results into a comprehensive answer\n\n"
        f"Task: {task}"
    )
    elapsed = time.perf_counter() - t0

    answer = str(result) if result else "(no answer)"
    subtasks = _run_state["subtasks"]
    worker_results = _run_state["worker_results"]
    workers_spawned = _run_state["workers_spawned"]

    generated_types = {st.get("worker_type", "").lower() for st in subtasks}
    decomp_quality = sum(1 for es in expected_subtasks if any(es.lower() in gt for gt in generated_types)) / len(expected_subtasks) if expected_subtasks else 1.0
    score_trace("decomposition-quality", decomp_quality, comment=f"Expected: {expected_subtasks}, Generated: {list(generated_types)}")

    completed = sum(1 for r in worker_results if r.get("state") == "completed")
    total = len(worker_results) or 1
    score_trace("worker-completion", float(completed) / total, comment=f"Completed {completed}/{total} workers")

    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN", comment=f"Expected terms: {expected_terms}" if expected_terms else "No expected terms")
    score_trace("worker-count", float(workers_spawned), comment=f"Spawned {workers_spawned} workers")

    langfuse.update_current_span(output=answer, metadata={"decomp_quality": decomp_quality, "workers": workers_spawned, "elapsed_s": round(elapsed, 2)})
    return {"answer": answer, "decomposition_quality": decomp_quality, "workers_spawned": workers_spawned, "worker_completion": completed / total, "grounded": grounded}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 13: A2A Orchestrator-Worker (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, td in enumerate(COMPLEX_TASKS, 1):
        print(f"\n{'─' * 60}")
        print(f"  Task {i}/{len(COMPLEX_TASKS)} [{td.get('difficulty', '?')}]")
        print(f"  Input: {td['task']}")
        with propagate_attributes(tags=["lab-13", "a2a-orchestrator", FRAMEWORK, "barebone"], metadata={"pattern": "a2a-orchestrator-worker"}):
            t0 = time.perf_counter()
            result = run_orchestrator(td)
            print(f"  [orchestrator] {time.perf_counter() - t0:.2f}s")
        print(f"  Workers: {result['workers_spawned']} | Completion: {result['worker_completion']:.2f}")
        print(f"  Decomposition quality: {result['decomposition_quality']:.2f}")
        answer_display = result["answer"][:300] + ("..." if len(result["answer"]) > 300 else "")
        print(f"  [Answer] {answer_display}")
        print(f"  Grounded: {result['grounded']}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
