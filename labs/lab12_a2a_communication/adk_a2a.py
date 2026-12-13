"""
Lab 12 - A2A Agent Communication (Google ADK)

Agent-to-Agent protocol with specialist routing:
  1. Register specialist agents on the remote A2A server (Agent Cards).
  2. A Google ADK LlmAgent coordinator discovers agents and routes sub-tasks.
  3. Specialists run remotely and return results via the A2A task lifecycle.
  4. Coordinator synthesizes specialist outputs into a final grounded answer.
"""

import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    get_adk_model, run_adk_agent_sync,
    score_trace, print_header, print_result, print_footer, Timer,
)
from labs._a2a_protocol import A2AClient
from google.adk.agents import LlmAgent
from prompt_loader import load_prompt, load_user_inputs

_lab12_data = load_user_inputs("lab12_a2a_communication.json")
AGENT_DEFS = _lab12_data["agents"]
QUERIES = _lab12_data["queries"]
FRAMEWORK = "google-adk"

SPECIALIST_PROMPT = load_prompt("lab12_specialist.txt")
SYNTHESIZE_PROMPT = load_prompt("lab12_synthesize.txt")

a2a_client = A2AClient()
def register_specialists():
    a2a_client.clear_agents()
    for agent_def in AGENT_DEFS:
        capabilities = ", ".join(agent_def["capabilities"])
        a2a_client.register_agent(
            name=agent_def["name"],
            description=agent_def["description"],
            capabilities=agent_def["capabilities"],
            system_prompt=SPECIALIST_PROMPT.replace("{capabilities}", capabilities),
        )


def discover_agents() -> str:
    """Discover all available specialist agents in the A2A registry.

    Returns:
        Formatted list of agent cards with names, descriptions, capabilities.
    """
    cards = a2a_client.list_agents()
    return f"Available agents ({len(cards)}):\n" + "\n".join(
        f"- {c['name']}: {c['description']} (capabilities: {', '.join(c['capabilities'])})" for c in cards
    )


def route_to_specialist(agent_name: str, subtask: str) -> str:
    """Route a subtask to a specific specialist agent.

    Args:
        agent_name: The specialist agent name.
        subtask: Focused description of what the specialist should do.
    """
    try:
        result = a2a_client.send_task(agent_name, subtask, sender="coordinator")
        if result.get("state") == "completed" and result.get("artifacts"):
            return f"[{agent_name}]: {result['artifacts'][0]['content']}"
        if result.get("error"):
            return f"[{agent_name}] Error: {result['error']}"
        return f"[{agent_name}]: No output produced."
    except Exception as e:
        return f"Error: Agent '{agent_name}' — {e}"


def synthesize_results(original_query: str, specialist_outputs: str) -> str:
    """Synthesize results from multiple specialists into a final answer.

    Args:
        original_query: The original user question.
        specialist_outputs: Combined specialist outputs.
    """
    return traced_llm_call([
        {"role": "system", "content": SYNTHESIZE_PROMPT},
        {"role": "user", "content": f"Original question: {original_query}\n\nSpecialist results:\n{specialist_outputs}"},
    ])


model = get_adk_model()
agent = LlmAgent(
    name="a2a_coordinator",
    model=model,
    instruction=load_prompt("lab12_coordinator.txt"),
    tools=[discover_agents, route_to_specialist, synthesize_results],
)


@observe(name="a2a-coordinator", as_type="agent")
def run_a2a(query_data: dict) -> dict:
    query = query_data["query"]
    expected_agents = query_data.get("expected_agents", [])
    expected_terms = query_data.get("expected_answer_contains", [])

    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "a2a-communication", "framework": FRAMEWORK, "difficulty": query_data.get("difficulty")},
    )

    prompt = (f"Answer this question by discovering specialist agents, routing sub-tasks to them, "
              f"and synthesizing their results.\n\nQuestion: {query}")
    answer = run_adk_agent_sync(agent, prompt, app_name="lab12-a2a")

    agents_used = [ea for ea in expected_agents if ea.lower() in answer.lower()]
    routing_acc = (len(agents_used) / len(expected_agents)) if expected_agents else 1.0
    score_trace("routing-accuracy", routing_acc, comment=f"Expected: {expected_agents}")
    score_trace("task-completion", 1.0)

    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN")

    langfuse.update_current_span(output=answer, metadata={"routing_accuracy": routing_acc, "agents_used": agents_used})
    return {"answer": answer, "routing_accuracy": routing_acc, "agents_used": agents_used,
            "task_completion": 1.0, "grounded": grounded}


if __name__ == "__main__":
    register_specialists()
    print_header(12, "A2A Agent Communication", FRAMEWORK)
    print(f"\n  Registered agents: {[c['name'] for c in a2a_client.list_agents()]}")

    for i, qd in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}\n  Query {i}/{len(QUERIES)} [{qd.get('difficulty', '?')}]\n  Input: {qd['query']}")
        with propagate_attributes(tags=["lab-12", "a2a", FRAMEWORK], metadata={"pattern": "a2a-communication"}):
            with Timer("a2a"):
                r = run_a2a(qd)
        print(f"  Agents used: {r['agents_used']} | Routing: {r['routing_accuracy']:.2f}")
        print_result("Answer", r["answer"])
        print(f"  Grounded: {r['grounded']}")

    print_footer()
