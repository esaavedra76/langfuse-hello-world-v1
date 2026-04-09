"""
Lab 13 - A2A Orchestrator-Worker (Pydantic AI) [BAREBONE]

Orchestrator dynamically decomposes complex tasks into sub-tasks and
dispatches them to worker agents:
  1. Decompose: Agent tool breaks the task into independent sub-tasks
  2. Execute: Agent tool dispatches each sub-task to an A2A worker
  3. Workers search knowledge base and produce results
  4. Agent synthesizes worker outputs into a final answer

Self-contained script -- no imports from shared project modules.
Uses Pydantic AI Agent with Langfuse tracing.
"""

import os, sys, json, re, time, uuid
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
from pydantic_ai import Agent, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

# -- Test data ──────────────────────────────────────────────────────────

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab13_a2a_orchestrator.json")
with open(_data_path, encoding="utf-8") as f:
    _lab13_data = json.load(f)
KNOWLEDGE_BASE = _lab13_data["knowledge_base"]
COMPLEX_TASKS = _lab13_data["complex_tasks"]

FRAMEWORK = "pydantic-ai"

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


# -- Knowledge base search ──────────────────────────────────────────────

def search_kb(query, top_k=3):
    """Simple keyword search over knowledge base."""
    query_terms = set(query.lower().split())
    scores = []
    for doc in KNOWLEDGE_BASE:
        text = doc["content"].lower()
        score = sum(min(text.count(t), 3) for t in query_terms if len(t) > 2)
        if score > 0:
            scores.append((score, doc))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scores[:top_k]]


# -- Inline A2A worker execution ───────────────────────────────────────

@observe(name="worker-execute")
def execute_worker(description: str, worker_type: str) -> dict:
    """Execute a worker task through inline A2A lifecycle."""
    task_id = str(uuid.uuid4())[:8]
    prompt = WORKER_PROMPT.replace("{worker_type}", worker_type)
    docs = search_kb(description)
    context = ""
    if docs:
        context = "\n\nRelevant knowledge:\n" + "\n".join(
            f"[{d['id']}] {d['title']}: {d['content']}" for d in docs
        )

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Sub-task: {description}{context}"},
    ]

    try:
        result = traced_llm_call(messages)
        langfuse.update_current_span(
            input=description,
            output=result[:500],
            metadata={"worker_type": worker_type, "kb_docs": [d["id"] for d in docs]},
        )
        return {"task_id": task_id, "state": "completed", "output": result, "worker_type": worker_type}
    except Exception as e:
        return {"task_id": task_id, "state": "failed", "output": "", "error": str(e), "worker_type": worker_type}


# -- Run state ──────────────────────────────────────────────────────────

_run_state = {"subtasks": [], "worker_results": [], "workers_spawned": 0}

# -- Framework setup ────────────────────────────────────────────────────

model = OpenAIChatModel(MODEL, provider=OllamaProvider())
settings = ModelSettings(max_tokens=2048, temperature=0.7)

agent = Agent(
    model,
    system_prompt=ORCHESTRATOR_PROMPT,
)


@agent.tool_plain
def decompose_task(task_description: str) -> str:
    """Decompose a complex task into 2-5 independent sub-tasks. Returns JSON array with subtask_id, description, and worker_type (research, design, security, testing, deployment). Call this first to break down the task."""
    messages = [
        {"role": "system", "content": ORCHESTRATOR_PROMPT},
        {"role": "user", "content": f"Complex task: {task_description}"},
    ]
    content = traced_llm_call(messages, temperature=0.1)

    subtasks = []
    try:
        json_match = re.search(r'\[[\s\S]*\]', content)
        if json_match:
            subtasks = json.loads(json_match.group())
    except (json.JSONDecodeError, TypeError):
        subtasks = [{"subtask_id": 1, "description": task_description, "worker_type": "research"}]

    if not subtasks:
        subtasks = [{"subtask_id": 1, "description": task_description, "worker_type": "research"}]

    _run_state["subtasks"] = subtasks
    return json.dumps(subtasks, indent=2)


@agent.tool_plain
def execute_subtask(subtask_description: str, worker_type: str) -> str:
    """Execute a single sub-task by dispatching it to an A2A worker agent. Provide the subtask description and worker_type (research, design, security, testing, deployment). Call this for each sub-task from decompose_task."""
    result = execute_worker(subtask_description, worker_type)
    _run_state["worker_results"].append(result)
    _run_state["workers_spawned"] += 1

    if result["state"] == "completed":
        return result["output"]
    return f"Worker failed: {result.get('error', 'unknown error')}"


@agent.tool_plain
def search_knowledge(query: str) -> str:
    """Search the knowledge base for relevant documents. Use this to find context for any sub-task. Returns matching document chunks with IDs and content."""
    docs = search_kb(query)
    if not docs:
        return "No documents matched the query."
    return "\n\n".join(f"[{d['id']}] {d['title']}: {d['content']}" for d in docs)


# -- Tool-call counter ──────────────────────────────────────────────────

def _count_tool_calls(result) -> dict:
    counts = {"decompose": 0, "execute": 0, "search": 0}
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                if part.tool_name == "decompose_task":
                    counts["decompose"] += 1
                elif part.tool_name == "execute_subtask":
                    counts["execute"] += 1
                elif part.tool_name == "search_knowledge":
                    counts["search"] += 1
    return counts


# -- Agent entry point ──────────────────────────────────────────────────

@observe(name="a2a-orchestrator-worker", as_type="agent")
def run_orchestrator(task_data: dict) -> dict:
    task = task_data["task"]
    expected_subtasks = task_data.get("expected_subtasks", [])
    expected_terms = task_data.get("expected_terms", [])

    # Reset run state
    _run_state["subtasks"] = []
    _run_state["worker_results"] = []
    _run_state["workers_spawned"] = 0

    langfuse.update_current_span(
        input=task,
        metadata={
            "pattern": "a2a-orchestrator-worker",
            "framework": FRAMEWORK,
            "difficulty": task_data.get("difficulty"),
        },
    )

    t0 = time.perf_counter()
    result = agent.run_sync(
        f"You are an orchestrator. For this complex task:\n"
        f"1. First call decompose_task to break it into sub-tasks\n"
        f"2. Then call execute_subtask for each sub-task\n"
        f"3. Finally synthesize all worker results into a comprehensive answer\n\n"
        f"Task: {task}",
        model_settings=settings,
    )
    elapsed = time.perf_counter() - t0

    answer = result.output or "(no answer)"
    tool_info = _count_tool_calls(result)
    subtasks = _run_state["subtasks"]
    worker_results = _run_state["worker_results"]
    workers_spawned = _run_state["workers_spawned"]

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
            "tool_calls": tool_info,
            "elapsed_s": round(elapsed, 2),
        },
    )

    return {
        "answer": answer,
        "decomposition_quality": decomp_quality,
        "workers_spawned": workers_spawned,
        "worker_completion": completed / total,
        "grounded": grounded,
        "tool_calls": tool_info,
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
        print(f"  Tool calls: {result['tool_calls']}")
        answer_display = result["answer"][:300] + ("..." if len(result["answer"]) > 300 else "")
        print(f"  [Answer] {answer_display}")
        print(f"  Grounded: {result['grounded']}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
