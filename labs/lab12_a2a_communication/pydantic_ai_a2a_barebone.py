"""
Lab 12 - A2A Agent Communication (Pydantic AI) [BAREBONE]

Agent-to-Agent protocol with specialist routing:
  1. Register specialist agents with Agent Cards (capability discovery)
  2. Coordinator analyzes query and routes sub-tasks to specialists
  3. Specialists execute sub-tasks via A2A task lifecycle
  4. Coordinator synthesizes specialist results into final answer

Self-contained script -- uses A2AClient to call the remote A2A server
for all specialist agent work (KB search + LLM inference).
Uses Pydantic AI Agent with Langfuse tracing.
"""

import os, sys, json, time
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
from pydantic_ai import Agent, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

# -- Test data ----

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab12_a2a_communication.json")
with open(_data_path, encoding="utf-8") as f:
    _lab12_data = json.load(f)
AGENT_DEFS = _lab12_data["agents"]
QUERIES = _lab12_data["queries"]

FRAMEWORK = "pydantic-ai"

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

# -- LLM helpers (used only for coordinator logic: synthesis) ----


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


# -- Framework setup ----

pai_model = OpenAIChatModel(MODEL, provider=OllamaProvider(base_url=f"{OLLAMA_BASE.rstrip('/')}/v1"))
settings = ModelSettings(max_tokens=2048, temperature=0.7)

coordinator = Agent(
    pai_model,
    system_prompt=COORDINATOR_PROMPT,
)


@coordinator.tool_plain
def discover_agents() -> str:
    """Discover all available specialist agents in the A2A registry. Returns a list of agent cards with their names, descriptions, and capabilities. Call this first to understand what specialists are available before routing tasks."""
    cards = a2a_client.list_agents()
    lines = []
    for c in cards:
        lines.append(f"- {c['name']}: {c['description']} (capabilities: {', '.join(c['capabilities'])})")
    return f"Available agents ({len(cards)}):\n" + "\n".join(lines)


@coordinator.tool_plain
def route_to_specialist(agent_name: str, subtask: str) -> str:
    """Route a subtask to a specific specialist agent by name. The agent will process the subtask using its capabilities and the knowledge base. Returns the specialist's response.

    Args:
        agent_name: The name of the specialist agent to route the task to.
        subtask: A focused description of what the specialist should do.
    """
    try:
        result = a2a_client.send_task(agent_name, subtask, sender="coordinator")
        if result.get("state") == "completed" and result.get("artifacts"):
            return f"[{agent_name}]: {result['artifacts'][0]['content']}"
        elif result.get("error"):
            return f"[{agent_name}] Error: {result['error']}"
        return f"[{agent_name}]: No output produced."
    except Exception as e:
        return f"Error: Agent '{agent_name}' — {e}"


@coordinator.tool_plain
def synthesize_results(original_query: str, specialist_outputs: str) -> str:
    """Synthesize results from multiple specialist agents into a coherent final answer. Call this after collecting all specialist responses.

    Args:
        original_query: The original user question.
        specialist_outputs: Combined outputs from all specialist agents.
    """
    messages = [
        {"role": "system", "content": SYNTHESIZE_PROMPT},
        {"role": "user", "content": (
            f"Original question: {original_query}\n\n"
            f"Specialist results:\n{specialist_outputs}"
        )},
    ]
    return traced_llm_call(messages)


# -- Tool-call counter ----

def _count_tool_calls(result) -> dict:
    discover_count = 0
    route_count = 0
    synthesize_count = 0
    agents_used = []
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                if part.tool_name == "discover_agents":
                    discover_count += 1
                elif part.tool_name == "route_to_specialist":
                    route_count += 1
                    if hasattr(part, "args"):
                        args = part.args
                        if isinstance(args, dict) and "agent_name" in args:
                            agents_used.append(args["agent_name"])
                elif part.tool_name == "synthesize_results":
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
    result = coordinator.run_sync(
        f"Answer this question by discovering available specialist agents, "
        f"routing sub-tasks to the appropriate specialists, and then synthesizing "
        f"their results into a final answer.\n\n"
        f"Question: {query}",
        model_settings=settings,
    )
    elapsed = time.perf_counter() - t0

    answer = result.output or "(no answer)"
    tool_info = _count_tool_calls(result)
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
