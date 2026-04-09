"""
Lab 12 - A2A Agent Communication (LangGraph) [BAREBONE]

Agent-to-Agent protocol with specialist routing:
  1. Register specialist agents with Agent Cards (capability discovery)
  2. Coordinator analyzes query and routes sub-tasks to specialists
  3. Specialists execute sub-tasks via A2A task lifecycle
  4. Coordinator synthesizes specialist results into final answer

Self-contained script -- no imports from shared project modules.
Uses LangGraph StateGraph with raw Ollama HTTP calls and Langfuse tracing.
"""

import os, sys, json, re, time, uuid
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()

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
from enum import Enum
from dataclasses import dataclass, field

# -- Test data ----

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab12_a2a_communication.json")
with open(_data_path, encoding="utf-8") as f:
    _lab12_data = json.load(f)
AGENT_DEFS = _lab12_data["agents"]
KNOWLEDGE_BASE = _lab12_data["knowledge_base"]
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

# -- LLM helpers ----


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


# -- Inline A2A Protocol ----

class TaskState(Enum):
    SUBMITTED = "submitted"
    WORKING = "working"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Artifact:
    content: str
    artifact_type: str = "text"
    metadata: dict = field(default_factory=dict)


@dataclass
class A2ATask:
    task_id: str
    input_text: str
    sender: str
    receiver: str
    state: TaskState = TaskState.SUBMITTED
    artifacts: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    completed_at: float = None
    error: str = None

    def to_dict(self):
        return {
            "task_id": self.task_id,
            "input": self.input_text,
            "sender": self.sender,
            "receiver": self.receiver,
            "state": self.state.value,
            "artifacts": [{"content": a.content[:200], "type": a.artifact_type} for a in self.artifacts],
            "error": self.error,
            "elapsed_s": round(self.completed_at - self.created_at, 2) if self.completed_at else None,
        }


@dataclass
class AgentCard:
    name: str
    description: str
    capabilities: list
    agent_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def to_dict(self):
        return {"agent_id": self.agent_id, "name": self.name, "description": self.description, "capabilities": self.capabilities}

    def matches_capability(self, required):
        required_lower = required.lower()
        return any(required_lower in c.lower() or c.lower() in required_lower for c in self.capabilities)


class A2AAgent:
    def __init__(self, card, handler):
        self.card = card
        self._handler = handler

    def process_task(self, task):
        task.state = TaskState.WORKING
        try:
            artifact = self._handler(task)
            task.artifacts.append(artifact)
            task.state = TaskState.COMPLETED
        except Exception as e:
            task.state = TaskState.FAILED
            task.error = str(e)
        task.completed_at = time.time()
        return task


class AgentRegistry:
    def __init__(self):
        self._agents = {}

    def register(self, agent):
        self._agents[agent.card.agent_id] = agent

    def discover(self, capability):
        return [a for a in self._agents.values() if a.card.matches_capability(capability)]

    def discover_all(self):
        return list(self._agents.values())

    def get(self, agent_id):
        return self._agents.get(agent_id)

    def list_cards(self):
        return [a.card.to_dict() for a in self._agents.values()]


def create_task(input_text, sender, receiver, **metadata):
    return A2ATask(task_id=str(uuid.uuid4())[:8], input_text=input_text, sender=sender, receiver=receiver, metadata=metadata)


def route_task(registry, task):
    agent = registry.get(task.receiver)
    if agent is None:
        task.state = TaskState.FAILED
        task.error = f"Agent '{task.receiver}' not found"
        task.completed_at = time.time()
        return task
    return agent.process_task(task)


# -- Build A2A agent registry ----

def _make_specialist_handler(agent_def):
    capabilities = ", ".join(agent_def["capabilities"])
    prompt = SPECIALIST_PROMPT.replace("{capabilities}", capabilities)

    @observe(name=f"specialist-{agent_def['name']}")
    def handler(task):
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
for _adef in AGENT_DEFS:
    _card = AgentCard(name=_adef["name"], description=_adef["description"], capabilities=_adef["capabilities"])
    _agent = A2AAgent(_card, _make_specialist_handler(_adef))
    REGISTRY.register(_agent)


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
    cards = REGISTRY.list_cards()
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

        matching = [a for a in REGISTRY.discover_all() if a.card.name == agent_name]
        if not matching:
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

    print(f"\n  Registered agents: {[c['name'] for c in REGISTRY.list_cards()]}")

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
