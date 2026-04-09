"""
Lab 13 - A2A Orchestrator-Worker (LangGraph)

Orchestrator dynamically decomposes complex tasks into sub-tasks and
dispatches them to worker agents:
  1. Decompose: LLM breaks the task into 2-5 independent sub-tasks
  2. Dispatch Workers: Create A2A workers on-the-fly for each sub-task type
  3. Execute: Workers run sub-tasks via A2A task lifecycle
  4. Synthesize: Orchestrator combines worker outputs into a final answer

Uses LangGraph StateGraph with Langfuse tracing.
"""

import sys, os, json, time, re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from labs._a2a_protocol import (
    AgentCard, A2AAgent, AgentRegistry, Task, Artifact, TaskState,
    create_task, route_task,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from prompt_loader import load_prompt, load_user_inputs

_lab13_data = load_user_inputs("lab13_a2a_orchestrator.json")
KNOWLEDGE_BASE = _lab13_data["knowledge_base"]
COMPLEX_TASKS = _lab13_data["complex_tasks"]
FRAMEWORK = "langgraph"

ORCHESTRATOR_PROMPT = load_prompt("lab13_orchestrator.txt")
WORKER_PROMPT = load_prompt("lab13_worker.txt")
SYNTHESIZE_PROMPT = load_prompt("lab13_synthesize.txt")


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


# -- Dynamic worker creation ───────────────────────────────────────────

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


def create_worker_registry(subtasks):
    """Create a fresh A2A registry with workers for the given subtasks."""
    registry = AgentRegistry()
    for st in subtasks:
        worker_type = st.get("worker_type", "research")
        card = AgentCard(
            name=f"{worker_type}-worker",
            description=f"Worker agent specializing in {worker_type}",
            capabilities=[worker_type],
        )
        agent = A2AAgent(card, _make_worker_handler(worker_type))
        registry.register(agent)
    return registry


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
    registry = create_worker_registry(subtasks)
    results = []
    workers_spawned = 0

    for st in subtasks:
        worker_type = st.get("worker_type", "research")
        description = st.get("description", "")

        matching = registry.discover(worker_type)
        if matching:
            agent = matching[0]
            task = create_task(
                description,
                sender="orchestrator",
                receiver=agent.card.agent_id,
            )
            completed = route_task(registry, task)
            results.append(completed.to_dict())
            workers_spawned += 1
        else:
            results.append({
                "worker_type": worker_type,
                "error": "No worker available",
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
        print_result("Answer", result["answer"])
        print(f"  Grounded: {result['grounded']}")

    print_footer()
