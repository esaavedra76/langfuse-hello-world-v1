"""
Lab 13 - A2A Orchestrator-Worker (smolagents)

Orchestrator dynamically decomposes complex tasks into sub-tasks and
dispatches them to worker agents:
  1. Decompose: @tool function breaks the task into independent sub-tasks
  2. Execute: @tool function dispatches each sub-task to an A2A worker
  3. Workers search knowledge base and produce results
  4. Agent synthesizes worker outputs into a final answer

Uses smolagents ToolCallingAgent with Langfuse tracing.
"""

import sys, os, json, time, re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    get_smolagents_model,
    score_trace, print_header, print_result, print_footer, Timer,
)
from labs._a2a_protocol import (
    AgentCard, A2AAgent, AgentRegistry, Task, Artifact, TaskState,
    create_task, route_task,
)
from smolagents import ToolCallingAgent, tool
from prompt_loader import load_prompt, load_user_inputs

_lab13_data = load_user_inputs("lab13_a2a_orchestrator.json")
KNOWLEDGE_BASE = _lab13_data["knowledge_base"]
COMPLEX_TASKS = _lab13_data["complex_tasks"]
FRAMEWORK = "smolagents"

ORCHESTRATOR_PROMPT = load_prompt("lab13_orchestrator.txt")
WORKER_PROMPT = load_prompt("lab13_worker.txt")
SYNTHESIZE_PROMPT = load_prompt("lab13_synthesize.txt")

sm_model = get_smolagents_model()

# Track worker state across tool calls within a single run
_run_state = {"subtasks": [], "worker_results": [], "workers_spawned": 0}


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


# -- Worker creation ────────────────────────────────────────────────────

def _make_worker_handler(worker_type):
    """Create a handler function for a worker agent of the given type."""
    prompt = WORKER_PROMPT.replace("{worker_type}", worker_type)

    @observe(name=f"worker-{worker_type}")
    def handler(task: Task) -> Artifact:
        docs = search_kb(task.input_text)
        context = ""
        if docs:
            context = "\n\nRelevant knowledge:\n" + "\n".join(
                f"[{d['id']}] {d['title']}: {d['content']}" for d in docs
            )

        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Sub-task: {task.input_text}{context}"},
        ]
        result = traced_llm_call(messages)

        langfuse.update_current_span(
            input=task.input_text,
            output=result[:500],
            metadata={"worker_type": worker_type, "kb_docs": [d["id"] for d in docs]},
        )
        return Artifact(content=result, metadata={"worker_type": worker_type})

    return handler


# -- Tools ──────────────────────────────────────────────────────────────

@tool
def decompose_task(task_description: str) -> str:
    """Decompose a complex task into 2-5 independent sub-tasks. Returns JSON array with subtask_id, description, and worker_type. Call this first to break down the task.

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
        json_match = re.search(r'\[[\s\S]*\]', content)
        if json_match:
            subtasks = json.loads(json_match.group())
    except (json.JSONDecodeError, TypeError):
        subtasks = [{"subtask_id": 1, "description": task_description, "worker_type": "research"}]

    if not subtasks:
        subtasks = [{"subtask_id": 1, "description": task_description, "worker_type": "research"}]

    _run_state["subtasks"] = subtasks
    return json.dumps(subtasks, indent=2)


@tool
def execute_subtask(subtask_description: str, worker_type: str) -> str:
    """Execute a single sub-task by dispatching it to an A2A worker agent. Call this for each sub-task from decompose_task.

    Args:
        subtask_description: The specific sub-task description to execute.
        worker_type: Type of worker to use (research, design, security, testing, deployment).

    Returns:
        The worker's output for this sub-task.
    """
    registry = AgentRegistry()
    card = AgentCard(
        name=f"{worker_type}-worker",
        description=f"Worker agent specializing in {worker_type}",
        capabilities=[worker_type],
    )
    worker = A2AAgent(card, _make_worker_handler(worker_type))
    registry.register(worker)

    task = create_task(subtask_description, sender="orchestrator", receiver=worker.card.agent_id)
    completed = route_task(registry, task)

    _run_state["worker_results"].append(completed.to_dict())
    _run_state["workers_spawned"] += 1

    if completed.state == TaskState.COMPLETED and completed.artifacts:
        return completed.artifacts[0].content
    return f"Worker failed: {completed.error or 'unknown error'}"


@tool
def search_knowledge(query: str) -> str:
    """Search the knowledge base for relevant documents. Returns matching document chunks with IDs and content.

    Args:
        query: The search query to find relevant documents.

    Returns:
        Matching document chunks with IDs, titles, and content.
    """
    docs = search_kb(query)
    if not docs:
        return "No documents matched the query."
    return "\n\n".join(f"[{d['id']}] {d['title']}: {d['content']}" for d in docs)


# -- Agent ──────────────────────────────────────────────────────────────

agent = ToolCallingAgent(
    tools=[decompose_task, execute_subtask, search_knowledge],
    model=sm_model,
    max_steps=12,
)


# -- Tool-call extractor ────────────────────────────────────────────────

def _get_tools_used(agent_obj) -> dict:
    """Inspect the agent's step log to find which tools were called."""
    counts = {"decompose": 0, "execute": 0, "search": 0}
    for step in agent_obj.memory.steps:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                if tc.name == "decompose_task":
                    counts["decompose"] += 1
                elif tc.name == "execute_subtask":
                    counts["execute"] += 1
                elif tc.name == "search_knowledge":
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
    result = agent.run(
        f"You are an orchestrator. For this complex task:\n"
        f"1. First call decompose_task to break it into sub-tasks\n"
        f"2. Then call execute_subtask for each sub-task\n"
        f"3. Finally synthesize all worker results into a comprehensive answer\n\n"
        f"Task: {task}"
    )
    elapsed = time.perf_counter() - t0

    answer = str(result) if result else "(no answer)"
    tool_info = _get_tools_used(agent)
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
    print_header(13, "A2A Orchestrator-Worker", FRAMEWORK)

    for i, task_data in enumerate(COMPLEX_TASKS, 1):
        task = task_data["task"]
        print(f"\n{'=' * 60}")
        print(f"  Task {i}/{len(COMPLEX_TASKS)} [{task_data.get('difficulty', '?')}]")
        print(f"  Input: {task}")

        with propagate_attributes(
            tags=["lab-13", "a2a-orchestrator", FRAMEWORK],
            metadata={"pattern": "a2a-orchestrator-worker"},
        ):
            with Timer("orchestrator"):
                result = run_orchestrator(task_data)

        print(f"  Workers: {result['workers_spawned']} | Completion: {result['worker_completion']:.2f}")
        print(f"  Decomposition quality: {result['decomposition_quality']:.2f}")
        print(f"  Tool calls: {result['tool_calls']}")
        print_result("Answer", result["answer"])
        print(f"  Grounded: {result['grounded']}")

    print_footer()
