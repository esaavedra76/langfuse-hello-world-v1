"""
Lab 12 - A2A Agent Communication (LangGraph) [BAREBONE]

Agent-to-Agent protocol with specialist routing:
  1. Register specialist agents with Agent Cards (capability discovery)
  2. Coordinator analyzes query and routes sub-tasks to specialists
  3. Specialists execute sub-tasks via A2A task lifecycle
  4. Coordinator synthesizes specialist results into final answer

Self-contained script -- uses A2AClient to call the remote A2A server
for all specialist agent work (KB search + LLM inference).
Uses LangGraph StateGraph with raw Ollama HTTP calls and Langfuse tracing.
"""

import os, sys, json, re, time
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()

from labs._a2a_protocol import A2AClient

# -- Prompt loading (supports PROMPT_SOURCE=langfuse) ----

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

# -- Test data ----

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab12_a2a_communication.json")
with open(_data_path, encoding="utf-8") as f:
    _lab12_data = json.load(f)
AGENT_DEFS = _lab12_data["agents"]
QUERIES = _lab12_data["queries"]

FRAMEWORK = "langgraph"

# -- Inline prompts ----

COORDINATOR_PROMPT = _load_prompt("lab12_coordinator", """You are a coordinator agent in an A2A (Agent-to-Agent) multi-agent system. Your job is to analyze user requests and determine which specialist agents should handle them.

Available specialist agents are described by their Agent Cards (capability descriptions). For each request:
1. Analyze what skills are needed to answer comprehensively
2. Route sub-tasks to the appropriate specialist agents based on their capabilities
3. Collect results from specialists and synthesize a final answer

Rules:
- Only delegate to agents whose capabilities match the task requirements
- If multiple agents are needed, delegate to each with a focused sub-task
- Always synthesize specialist outputs into a coherent final answer
- Cite which agent contributed which part of the answer""")

ROUTE_PROMPT = _load_prompt("lab12_route_task", """You are a task router. Given a user query and a list of available agent capabilities, determine which agents should handle parts of the query.

Output ONLY a JSON array of routing decisions:
[{"agent": "agent_name", "subtask": "focused description of what this agent should do"}]

Rules:
- Each agent should get a focused, specific subtask
- Use only agents whose capabilities match the subtask
- A query may need 1-3 agents depending on complexity
- If a query is simple, route to just one agent""")

SPECIALIST_PROMPT = _load_prompt("lab12_specialist", """You are a specialist agent. You have been assigned a specific sub-task by a coordinator agent.

Your capabilities: {capabilities}

Answer the sub-task thoroughly using your expertise. If you have access to a knowledge base, ground your answer in the provided context.

Rules:
- Stay focused on your assigned sub-task
- Be thorough but concise
- If the task is outside your capabilities, say so explicitly
- Provide actionable, specific information""")

SYNTHESIZE_PROMPT = _load_prompt("lab12_synthesize", """You are a coordinator synthesizing results from multiple specialist agents into a final answer.

Rules:
- Combine all specialist outputs into a coherent, unified response
- Attribute insights to the contributing specialists (e.g., "The researcher found...", "The coder suggests...")
- Resolve any contradictions between specialist outputs
- Ensure the final answer fully addresses the original question
- Be concise but thorough""")

# -- LLM helpers (used only for coordinator logic: routing + synthesis) ----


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
            for img in msg.get("images", []):
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": img}})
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
        input=messages,
        model=MODEL,
        metadata={"provider": _PROVIDER},
    )
    content = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content)
    return content


# -- Scoring ----

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# -- Register specialists on remote A2A server ----

a2a_client = A2AClient()
a2a_client.clear_agents()
for _adef in AGENT_DEFS:
    _capabilities = ", ".join(_adef["capabilities"])
    a2a_client.register_agent(
        name=_adef["name"],
        description=_adef["description"],
        capabilities=_adef["capabilities"],
        system_prompt=SPECIALIST_PROMPT.replace("{capabilities}", _capabilities),
    )


# -- Graph state ----

class A2AGraphState(TypedDict):
    query: str
    agent_cards: list
    routing_decisions: list
    task_results: list
    answer: str
    agents_used: list


# -- Graph nodes ----

@observe(name="discover-agents")
def discover_node(state: A2AGraphState) -> dict:
    cards = a2a_client.list_agents()
    langfuse.update_current_span(
        output={"agent_count": len(cards), "agents": [c["name"] for c in cards]},
    )
    return {"agent_cards": cards}


@observe(name="route-tasks")
def route_node(state: A2AGraphState) -> dict:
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
def execute_node(state: A2AGraphState) -> dict:
    decisions = state["routing_decisions"]
    query = state["query"]
    results = []
    agents_used = []

    for decision in decisions:
        agent_name = decision.get("agent", "")
        subtask = decision.get("subtask", query)

        try:
            task_result = a2a_client.send_task(agent_name, subtask, sender="coordinator")
            results.append(task_result)
            agents_used.append(agent_name)
        except Exception as e:
            results.append({"agent": agent_name, "error": str(e), "state": "failed"})

    langfuse.update_current_span(
        output={
            "tasks_completed": sum(1 for r in results if r.get("state") == "completed"),
            "tasks_failed": sum(1 for r in results if r.get("state") == "failed"),
            "agents_used": agents_used,
        },
    )
    return {"task_results": results, "agents_used": agents_used}


@observe(name="synthesize-answer")
def synthesize_node(state: A2AGraphState) -> dict:
    query = state["query"]
    results = state["task_results"]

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


# -- Build graph ----

graph = StateGraph(A2AGraphState)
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


# -- Main ----

if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 12: A2A Agent Communication (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    print(f"\n  Registered agents: {[c['name'] for c in a2a_client.list_agents()]}")

    for i, query_data in enumerate(QUERIES, 1):
        query = query_data["query"]
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)} [{query_data.get('difficulty', '?')}]")
        print(f"  Input: {query}")

        with propagate_attributes(
            tags=["lab-12", "a2a", FRAMEWORK, "barebone"],
            metadata={"pattern": "a2a-communication"},
        ):
            t0 = time.perf_counter()
            result = run_a2a(query_data)
            elapsed = time.perf_counter() - t0

        print(f"  Agents used: {result['agents_used']}")
        print(f"  Routing accuracy: {result['routing_accuracy']:.2f} | Task completion: {result['task_completion']:.2f}")
        answer_display = result["answer"][:300] + ("..." if len(result["answer"]) > 300 else "")
        print(f"  [Answer] {answer_display}")
        print(f"  Grounded: {result['grounded']}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
