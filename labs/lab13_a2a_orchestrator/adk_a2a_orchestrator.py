"""
Lab 13 - A2A Orchestrator-Worker (Google ADK)

An ADK LlmAgent orchestrator decomposes complex tasks and dispatches sub-tasks
to remote A2A worker agents, then synthesizes results.
"""

import sys, os, json, re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    get_adk_model, run_adk_agent_sync,
    score_trace, print_header, print_result, print_footer, Timer,
)
from labs._a2a_protocol import A2AClient
from google.adk.agents import LlmAgent
from prompt_loader import load_prompt, load_user_inputs

_lab13_data = load_user_inputs("lab13_a2a_orchestrator.json")
COMPLEX_TASKS = _lab13_data["complex_tasks"]
FRAMEWORK = "google-adk"

ORCHESTRATOR_PROMPT = load_prompt("lab13_orchestrator.txt")
WORKER_PROMPT = load_prompt("lab13_worker.txt")

a2a_client = A2AClient()

_run_state = {"subtasks": [], "worker_results": [], "workers_spawned": 0}


def decompose_task(task_description: str) -> str:
    """Decompose a complex task into 2-5 independent sub-tasks.

    Args:
        task_description: The complex task to decompose.

    Returns:
        JSON array of sub-tasks with subtask_id, description, worker_type.
    """
    content = traced_llm_call([
        {"role": "system", "content": ORCHESTRATOR_PROMPT},
        {"role": "user", "content": f"Complex task: {task_description}"},
    ], temperature=0.1)

    subtasks = []
    try:
        m = re.search(r'\[[\s\S]*\]', content)
        if m:
            subtasks = json.loads(m.group())
    except (json.JSONDecodeError, TypeError):
        pass
    if not subtasks:
        subtasks = [{"subtask_id": 1, "description": task_description, "worker_type": "research"}]

    _run_state["subtasks"] = subtasks
    return json.dumps(subtasks, indent=2)


def execute_subtask(subtask_description: str, worker_type: str) -> str:
    """Dispatch a sub-task to a remote A2A worker agent.

    Args:
        subtask_description: The sub-task to execute.
        worker_type: Worker specialization (research, design, security, testing, deployment).
    """
    a2a_client.register_agent(
        name=f"{worker_type}-worker",
        description=f"Worker agent specializing in {worker_type}",
        capabilities=[worker_type],
        system_prompt=WORKER_PROMPT.replace("{worker_type}", worker_type),
    )
    try:
        result = a2a_client.send_task(f"{worker_type}-worker", subtask_description, sender="orchestrator")
        _run_state["worker_results"].append(result)
        _run_state["workers_spawned"] += 1
        if result.get("state") == "completed" and result.get("artifacts"):
            return result["artifacts"][0]["content"]
        return f"Worker failed: {result.get('error', 'unknown error')}"
    except Exception as e:
        _run_state["workers_spawned"] += 1
        return f"Worker failed: {e}"


model = get_adk_model()
agent = LlmAgent(
    name="a2a_orchestrator",
    model=model,
    instruction=load_prompt("lab13_orchestrator.txt"),
    tools=[decompose_task, execute_subtask],
)


@observe(name="a2a-orchestrator-worker", as_type="agent")
def run_orchestrator(task_data: dict) -> dict:
    task = task_data["task"]
    expected_subtasks = task_data.get("expected_subtasks", [])
    expected_terms = task_data.get("expected_terms", [])

    _run_state["subtasks"] = []
    _run_state["worker_results"] = []
    _run_state["workers_spawned"] = 0
    a2a_client.clear_agents()

    langfuse.update_current_span(
        input=task,
        metadata={"pattern": "a2a-orchestrator-worker", "framework": FRAMEWORK,
                  "difficulty": task_data.get("difficulty")},
    )

    prompt = (f"You are an orchestrator. For this complex task:\n"
              f"1. Call decompose_task to break it into sub-tasks\n"
              f"2. Call execute_subtask for each sub-task\n"
              f"3. Synthesize worker outputs into a final answer.\n\n"
              f"Task: {task}")
    answer = run_adk_agent_sync(agent, prompt, app_name="lab13-orchestrator")

    subtasks = _run_state["subtasks"]
    worker_results = _run_state["worker_results"]
    workers_spawned = _run_state["workers_spawned"]

    generated_types = {st.get("worker_type", "").lower() for st in subtasks}
    decomp_quality = (sum(1 for es in expected_subtasks if any(es.lower() in gt for gt in generated_types)) /
                      len(expected_subtasks)) if expected_subtasks else 1.0
    score_trace("decomposition-quality", decomp_quality)

    completed = sum(1 for r in worker_results if r.get("state") == "completed")
    total = len(worker_results) or 1
    score_trace("worker-completion", float(completed) / total)

    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN")
    score_trace("worker-count", float(workers_spawned))

    langfuse.update_current_span(output=answer, metadata={
        "decomposition_quality": decomp_quality, "workers_spawned": workers_spawned,
        "worker_completion": completed / total,
    })

    return {"answer": answer, "decomposition_quality": decomp_quality,
            "workers_spawned": workers_spawned, "worker_completion": completed / total,
            "grounded": grounded}


if __name__ == "__main__":
    print_header(13, "A2A Orchestrator-Worker", FRAMEWORK)

    for i, td in enumerate(COMPLEX_TASKS, 1):
        print(f"\n{'=' * 60}\n  Task {i}/{len(COMPLEX_TASKS)} [{td.get('difficulty', '?')}]")
        print(f"  Input: {td['task']}")
        with propagate_attributes(tags=["lab-13", "a2a-orchestrator", FRAMEWORK], metadata={"pattern": "a2a-orchestrator-worker"}):
            with Timer("orchestrator"):
                r = run_orchestrator(td)
        print(f"  Workers: {r['workers_spawned']} | Completion: {r['worker_completion']:.2f}")
        print(f"  Decomposition: {r['decomposition_quality']:.2f}")
        print_result("Answer", r["answer"])
        print(f"  Grounded: {r['grounded']}")

    print_footer()
