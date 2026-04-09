"""
Lab 12 - A2A Agent Communication (LangGraph)

Agent-to-Agent protocol with specialist routing:
  1. Register specialist agents with Agent Cards (capability discovery)
  2. Coordinator analyzes query and routes sub-tasks to specialists
  3. Specialists execute sub-tasks via A2A task lifecycle
  4. Coordinator synthesizes specialist results into final answer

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

_lab12_data = load_user_inputs("lab12_a2a_communication.json")
AGENT_DEFS = _lab12_data["agents"]
KNOWLEDGE_BASE = _lab12_data["knowledge_base"]
QUERIES = _lab12_data["queries"]
FRAMEWORK = "langgraph"

COORDINATOR_PROMPT = load_prompt("lab12_coordinator.txt")
ROUTE_PROMPT = load_prompt("lab12_route_task.txt")
SPECIALIST_PROMPT = load_prompt("lab12_specialist.txt")
SYNTHESIZE_PROMPT = load_prompt("lab12_synthesize.txt")


# ── Knowledge base search ────────────────────────────────────────────────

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


# ── Build A2A agent registry ────────────────────────────────────────────

def _make_specialist_handler(agent_def):
    """Create a handler function for a specialist agent."""
    capabilities = ", ".join(agent_def["capabilities"])
    prompt = SPECIALIST_PROMPT.replace("{capabilities}", capabilities)

    @observe(name=f"specialist-{agent_def['name']}")
    def handler(task: Task) -> Artifact:
        # Search KB for relevant context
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
            metadata={"agent": agent_def["name"], "kb_docs": [d["id"] for d in docs]},
        )
        return Artifact(content=result, metadata={"agent": agent_def["name"]})

    return handler


REGISTRY = AgentRegistry()
for agent_def in AGENT_DEFS:
    card = AgentCard(
        name=agent_def["name"],
        description=agent_def["description"],
        capabilities=agent_def["capabilities"],
    )
    agent = A2AAgent(card, _make_specialist_handler(agent_def))
    REGISTRY.register(agent)


# ── Graph state ──────────────────────────────────────────────────────────

class A2AState(TypedDict):
    query: str
    agent_cards: list
    routing_decisions: list
    task_results: list
    answer: str
    agents_used: list


# ── Graph nodes ──────────────────────────────────────────────────────────

@observe(name="discover-agents")
def discover_node(state: A2AState) -> dict:
    cards = REGISTRY.list_cards()
    langfuse.update_current_span(
        output={"agent_count": len(cards), "agents": [c["name"] for c in cards]},
    )
    return {"agent_cards": cards}


@observe(name="route-tasks")
def route_node(state: A2AState) -> dict:
    query = state["query"]
    cards = state["agent_cards"]

    cards_desc = "\n".join(
        f"- {c['name']}: {c['description']} (capabilities: {', '.join(c['capabilities'])})"
        for c in cards
    )
    messages = [
        {"role": "system", "content": ROUTE_PROMPT},
        {"role": "user", "content": f"Query: {query}\n\nAvailable agents:\n{cards_desc}"},
    ]
    content = traced_llm_call(messages, temperature=0.1)

    # Parse routing decisions
    decisions = []
    try:
        json_match = re.search(r'\[[\s\S]*\]', content)
        if json_match:
            decisions = json.loads(json_match.group())
    except (json.JSONDecodeError, TypeError):
        decisions = [{"agent": cards[0]["name"], "subtask": query}]

    langfuse.update_current_span(
        input=query,
        output={"routing": decisions, "agent_count": len(decisions)},
    )
    return {"routing_decisions": decisions}


@observe(name="execute-tasks")
def execute_node(state: A2AState) -> dict:
    decisions = state["routing_decisions"]
    query = state["query"]
    results = []
    agents_used = []

    for decision in decisions:
        agent_name = decision.get("agent", "")
        subtask = decision.get("subtask", query)

        # Find agent by name
        matching = [a for a in REGISTRY.discover_all() if a.card.name == agent_name]
        if not matching:
            # Fallback: find by capability
            matching = REGISTRY.discover(agent_name)

        if matching:
            agent = matching[0]
            task = create_task(subtask, sender="coordinator", receiver=agent.card.agent_id)
            completed = route_task(REGISTRY, task)
            results.append(completed.to_dict())
            agents_used.append(agent_name)
        else:
            results.append({"agent": agent_name, "error": "Agent not found", "state": "failed"})

    langfuse.update_current_span(
        output={
            "tasks_completed": sum(1 for r in results if r.get("state") == "completed"),
            "tasks_failed": sum(1 for r in results if r.get("state") == "failed"),
            "agents_used": agents_used,
        },
    )
    return {"task_results": results, "agents_used": agents_used}


@observe(name="synthesize-answer")
def synthesize_node(state: A2AState) -> dict:
    query = state["query"]
    results = state["task_results"]

    # Build specialist outputs summary
    specialist_outputs = []
    for r in results:
        if r.get("state") == "completed" and r.get("artifacts"):
            agent = r.get("receiver", "unknown")
            content = r["artifacts"][0]["content"] if r["artifacts"] else "(no output)"
            specialist_outputs.append(f"[{agent}]: {content}")

    if not specialist_outputs:
        return {"answer": "No specialist agents produced results."}

    messages = [
        {"role": "system", "content": SYNTHESIZE_PROMPT},
        {"role": "user", "content": (
            f"Original question: {query}\n\n"
            f"Specialist results:\n" + "\n\n".join(specialist_outputs)
        )},
    ]
    answer = traced_llm_call(messages)
    langfuse.update_current_span(output=answer[:500])
    return {"answer": answer}


# ── Build graph ──────────────────────────────────────────────────────────

graph = StateGraph(A2AState)
graph.add_node("discover", discover_node)
graph.add_node("route", route_node)
graph.add_node("execute", execute_node)
graph.add_node("synthesize", synthesize_node)

graph.add_edge(START, "discover")
graph.add_edge("discover", "route")
graph.add_edge("route", "execute")
graph.add_edge("execute", "synthesize")
graph.add_edge("synthesize", END)

a2a_agent = graph.compile()


# ── Agent entry point ────────────────────────────────────────────────────

@observe(name="a2a-coordinator", as_type="agent")
def run_a2a(query_data: dict) -> dict:
    query = query_data["query"]
    expected_agents = query_data.get("expected_agents", [])
    expected_terms = query_data.get("expected_answer_contains", [])

    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "a2a-communication", "framework": FRAMEWORK, "difficulty": query_data.get("difficulty")},
    )

    t0 = time.perf_counter()
    result = a2a_agent.invoke({
        "query": query,
        "agent_cards": [],
        "routing_decisions": [],
        "task_results": [],
        "answer": "",
        "agents_used": [],
    })
    elapsed = time.perf_counter() - t0

    answer = result.get("answer", "(no answer)")
    agents_used = result.get("agents_used", [])
    task_results = result.get("task_results", [])

    # Score: routing-accuracy (NUMERIC) — did we use expected agents?
    if expected_agents:
        routing_acc = sum(1 for ea in expected_agents if ea in agents_used) / len(expected_agents)
    else:
        routing_acc = 1.0
    score_trace(
        "routing-accuracy", routing_acc,
        comment=f"Expected: {expected_agents}, Used: {agents_used}",
    )

    # Score: task-completion (NUMERIC) — fraction of tasks completed
    completed = sum(1 for r in task_results if r.get("state") == "completed")
    total = len(task_results) or 1
    score_trace(
        "task-completion", float(completed) / total,
        comment=f"Completed {completed}/{total} tasks",
    )

    # Score: answer-grounded (BOOLEAN)
    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace(
        "answer-grounded", grounded,
        data_type="BOOLEAN",
        comment=f"Expected terms: {expected_terms}" if expected_terms else "No expected terms",
    )

    # Score: agent-count (NUMERIC)
    score_trace(
        "agent-count", float(len(agents_used)),
        comment=f"Used {len(agents_used)} specialist agents",
    )

    langfuse.update_current_span(
        output=answer,
        metadata={
            "routing_accuracy": routing_acc,
            "agents_used": agents_used,
            "task_completion": completed / total,
            "elapsed_s": round(elapsed, 2),
        },
    )

    return {
        "answer": answer,
        "routing_accuracy": routing_acc,
        "agents_used": agents_used,
        "task_completion": completed / total,
        "grounded": grounded,
    }


# ── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print_header(12, "A2A Agent Communication", FRAMEWORK)

    print(f"\n  Registered agents: {[c['name'] for c in REGISTRY.list_cards()]}")

    for i, query_data in enumerate(QUERIES, 1):
        query = query_data["query"]
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)} [{query_data.get('difficulty', '?')}]")
        print(f"  Input: {query}")

        with propagate_attributes(
            tags=["lab-12", "a2a", FRAMEWORK],
            metadata={"pattern": "a2a-communication"},
        ):
            with Timer("a2a"):
                result = run_a2a(query_data)

        print(f"  Agents used: {result['agents_used']}")
        print(f"  Routing accuracy: {result['routing_accuracy']:.2f} | Task completion: {result['task_completion']:.2f}")
        print_result("Answer", result["answer"])
        print(f"  Grounded: {result['grounded']}")

    print_footer()
