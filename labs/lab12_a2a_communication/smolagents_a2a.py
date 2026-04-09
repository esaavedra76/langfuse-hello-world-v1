"""
Lab 12 - A2A Agent Communication (smolagents)

Agent-to-Agent protocol with specialist routing:
  1. Register specialist agents with Agent Cards (capability discovery)
  2. Coordinator analyzes query and routes sub-tasks to specialists
  3. Specialists execute sub-tasks via A2A task lifecycle
  4. Coordinator synthesizes specialist results into final answer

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

_lab12_data = load_user_inputs("lab12_a2a_communication.json")
AGENT_DEFS = _lab12_data["agents"]
KNOWLEDGE_BASE = _lab12_data["knowledge_base"]
QUERIES = _lab12_data["queries"]
FRAMEWORK = "smolagents"

COORDINATOR_PROMPT = load_prompt("lab12_coordinator.txt")
ROUTE_PROMPT = load_prompt("lab12_route_task.txt")
SPECIALIST_PROMPT = load_prompt("lab12_specialist.txt")
SYNTHESIZE_PROMPT = load_prompt("lab12_synthesize.txt")

sm_model = get_smolagents_model()


# -- Knowledge base search ----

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


# -- Build A2A agent registry ----

def _make_specialist_handler(agent_def):
    """Create a handler function for a specialist agent."""
    capabilities = ", ".join(agent_def["capabilities"])
    prompt = SPECIALIST_PROMPT.replace("{capabilities}", capabilities)

    @observe(name=f"specialist-{agent_def['name']}")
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
    agent_obj = A2AAgent(card, _make_specialist_handler(agent_def))
    REGISTRY.register(agent_obj)


# -- Tools ----

@tool
def discover_agents() -> str:
    """Discover all available specialist agents in the A2A registry. Returns a list of agent cards with their names, descriptions, and capabilities. Call this first to understand what specialists are available before routing tasks.

    Returns:
        A formatted list of available agent cards with capabilities.
    """
    cards = REGISTRY.list_cards()
    lines = []
    for c in cards:
        lines.append(f"- {c['name']}: {c['description']} (capabilities: {', '.join(c['capabilities'])})")
    return f"Available agents ({len(cards)}):\n" + "\n".join(lines)


@tool
def route_to_specialist(agent_name: str, subtask: str) -> str:
    """Route a subtask to a specific specialist agent by name. The agent will process the subtask using its capabilities and the knowledge base. Returns the specialist's response.

    Args:
        agent_name: The name of the specialist agent to route the task to.
        subtask: A focused description of what the specialist should do.

    Returns:
        The specialist agent's response to the subtask.
    """
    matching = [a for a in REGISTRY.discover_all() if a.card.name == agent_name]
    if not matching:
        matching = REGISTRY.discover(agent_name)

    if not matching:
        return f"Error: Agent '{agent_name}' not found in registry."

    agent_a2a = matching[0]
    task = create_task(subtask, sender="coordinator", receiver=agent_a2a.card.agent_id)
    completed = route_task(REGISTRY, task)

    if completed.state == TaskState.COMPLETED and completed.artifacts:
        return f"[{agent_name}]: {completed.artifacts[0].content}"
    elif completed.error:
        return f"[{agent_name}] Error: {completed.error}"
    return f"[{agent_name}]: No output produced."


@tool
def synthesize_results(original_query: str, specialist_outputs: str) -> str:
    """Synthesize results from multiple specialist agents into a coherent final answer. Call this after collecting all specialist responses.

    Args:
        original_query: The original user question.
        specialist_outputs: Combined outputs from all specialist agents.

    Returns:
        A synthesized answer combining all specialist insights.
    """
    messages = [
        {"role": "system", "content": SYNTHESIZE_PROMPT},
        {"role": "user", "content": (
            f"Original question: {original_query}\n\n"
            f"Specialist results:\n{specialist_outputs}"
        )},
    ]
    return traced_llm_call(messages)


# -- Agent ----

agent = ToolCallingAgent(
    tools=[discover_agents, route_to_specialist, synthesize_results],
    model=sm_model,
    max_steps=10,
)


# -- Tool-call extractor ----

def _get_tools_used(agent_obj) -> dict:
    """Inspect the agent's step log to find which tools were called."""
    discover_count = 0
    route_count = 0
    synthesize_count = 0
    agents_used = []
    for step in agent_obj.memory.steps:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                if tc.name == "discover_agents":
                    discover_count += 1
                elif tc.name == "route_to_specialist":
                    route_count += 1
                    if hasattr(tc, "arguments") and isinstance(tc.arguments, dict):
                        name = tc.arguments.get("agent_name", "")
                        if name:
                            agents_used.append(name)
                elif tc.name == "synthesize_results":
                    synthesize_count += 1
    return {
        "discover_count": discover_count,
        "route_count": route_count,
        "synthesize_count": synthesize_count,
        "agents_used": agents_used,
    }


# -- Agent entry point ----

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
    result = agent.run(
        f"Answer this question by discovering available specialist agents, "
        f"routing sub-tasks to the appropriate specialists, and then synthesizing "
        f"their results into a final answer.\n\n"
        f"Question: {query}"
    )
    elapsed = time.perf_counter() - t0

    answer = str(result) if result else "(no answer)"
    tool_info = _get_tools_used(agent)
    agents_used = tool_info["agents_used"]

    # Score: routing-accuracy (NUMERIC)
    if expected_agents:
        routing_acc = sum(1 for ea in expected_agents if ea in agents_used) / len(expected_agents)
    else:
        routing_acc = 1.0
    score_trace(
        "routing-accuracy", routing_acc,
        comment=f"Expected: {expected_agents}, Used: {agents_used}",
    )

    # Score: task-completion (NUMERIC)
    score_trace(
        "task-completion", 1.0,
        comment=f"Routed {tool_info['route_count']} tasks",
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
            "tool_calls": tool_info,
            "elapsed_s": round(elapsed, 2),
        },
    )

    return {
        "answer": answer,
        "routing_accuracy": routing_acc,
        "agents_used": agents_used,
        "task_completion": 1.0,
        "grounded": grounded,
    }


# -- Main ----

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
