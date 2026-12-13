# Agent-to-Agent (A2A) Protocol Deep Dive

Labs 12–14 use an A2A-inspired workshop API with its own agent cards and task endpoints. The examples below describe that API. For interoperable implementations, use the [A2A 1.0 specification](https://a2a-protocol.org/latest/specification/).

## What is A2A

- **Google's open protocol for agent interoperability** -- A2A defines a standard way for AI agents built on different frameworks, by different vendors, to work together over the network.
- **Enables agents to discover, communicate with, and delegate tasks to other agents** -- rather than hard-wiring integrations, agents publish what they can do and find collaborators at runtime.
- **Complements MCP: MCP connects agents to tools, A2A connects agents to agents** -- MCP (Model Context Protocol) lets an agent invoke deterministic tools (search, database, API calls). A2A lets an agent hand off *reasoning work* to another agent that has its own LLM, memory, and expertise.
- **Core philosophy: agents as first-class network citizens** -- every agent has an identity (Agent Card), accepts work (Tasks), and returns results (Artifacts), just like a microservice exposes endpoints and returns responses.

---

## Protocol Architecture

The A2A protocol is organized around four pillars:

| Pillar | Role |
|--------|------|
| **Agent Cards** | Capability discovery -- "what can you do?" |
| **Task Lifecycle** | Work management -- "here is a job; track it to completion" |
| **Artifacts** | Result delivery -- "here is what I produced" |
| **Messaging** | Communication channel -- request/response or streaming |

![A2A Communication Architecture](images/a2a-communication-architecture.svg)

---

## Core Concepts

### Agent Cards

An Agent Card is a JSON document describing an agent's identity and capabilities, analogous to an OpenAPI spec for a REST service.

**Workshop endpoint:** `/.well-known/agent.json`

**Key fields:**

| Field | Type | Purpose |
|-------|------|---------|
| `name` | string | Human-readable agent name |
| `description` | string | What the agent does |
| `capabilities` | list[string] | Tags for capability matching (e.g., `["research", "analysis"]`) |
| `input_schemas` | object | Expected input format |
| `output_schemas` | object | Expected output format |
| `version` | string | Agent version |

**Why it matters:**
- Enables dynamic discovery: "find me an agent that can do X"
- Decouples the caller from the callee -- the coordinator does not need to know agent internals
- Supports capability-based routing instead of hard-coded names

**In this project:** agents are registered via `POST /agents` on the A2A server. The server stores Agent Cards in memory and supports listing (`GET /agents`) and clearing (`DELETE /agents`).

---

### Task Lifecycle

A Task is the unit of work in A2A. It progresses through a defined state machine:

```
submitted --> working --> completed
                     \-> failed
```

| State | Meaning |
|-------|---------|
| **submitted** | Task created and assigned to an agent. The server has accepted it. |
| **working** | The agent is actively processing the task (LLM inference, KB search, etc.). |
| **completed** | The agent produced one or more Artifacts containing results. |
| **failed** | The agent encountered an error (bad input, LLM timeout, unknown agent, etc.). |

**In this project:** task execution is synchronous. `POST /tasks/send` blocks until the agent finishes and returns the final state plus artifacts in a single response. There is no polling or streaming.

---

### Artifacts

Artifacts are the results produced by an agent upon task completion.

**Key fields:**

| Field | Type | Purpose |
|-------|------|---------|
| `content` | string | The actual result (e.g., generated text) |
| `type` | string | Content type (e.g., `"text"`) |
| `metadata` | dict | Additional info (e.g., agent name, KB doc references) |

- Multiple artifacts per task are possible in the protocol.
- **In this project:** each task produces a single text artifact. The artifact content includes the agent's response text, and metadata carries the agent name and which knowledge base documents were referenced.

---

## Multi-Agent Topologies

A2A supports any topology. This project implements three:

### Supervisor / Coordinator

A central agent (the coordinator) receives a user query, discovers available specialist agents, routes sub-tasks to the right specialists, and synthesizes the results.

- **Used in Lab 12** (A2A Communication)
- **Flow:** Coordinator receives query --> discover agents via `GET /agents` --> route sub-tasks based on capabilities --> execute each via `POST /tasks/send` --> synthesize specialist responses into a final answer
- **Strengths:** simple control flow, clear accountability, easy to trace
- **Weaknesses:** single point of failure, coordinator bottleneck

![A2A Communication](images/a2a-communication-architecture.svg)

---

### Orchestrator-Worker

An orchestrator dynamically decomposes a complex task into sub-tasks, registers purpose-built workers for each sub-task, dispatches work, and merges results.

- **Used in Lab 13** (A2A Orchestrator)
- **Flow:** Receive complex task --> LLM decomposes into sub-tasks --> register a worker agent per sub-task type --> dispatch sub-tasks via A2A --> collect artifacts --> synthesize final answer
- **Key difference from Supervisor:** agents are created on-the-fly based on the decomposition, not pre-registered
- **Strengths:** adapts to arbitrary task complexity, workers are specialized per decomposition
- **Weaknesses:** overhead of dynamic registration, decomposition quality depends on LLM

![A2A Orchestrator](images/a2a-orchestrator-architecture.svg)

---

### Multi-Agent Debate

Multiple perspective agents argue different viewpoints on a topic. A judge agent evaluates all arguments and produces a synthesized verdict.

- **Used in Lab 14** (A2A Debate)
- **Flow:** Register perspective agents (one per viewpoint) --> each perspective argues its position via A2A --> judge evaluates all arguments locally (no A2A call) --> format verdict with scores and reasoning
- **Key difference:** the judge runs locally in the lab script, not on the A2A server, to keep evaluation independent of the debaters
- **Strengths:** surfaces multiple viewpoints, reduces single-model bias, judge provides quality scores
- **Weaknesses:** higher token cost (N perspectives + judge), latency scales with participant count

![A2A Debate](images/a2a-debate-architecture.svg)

---

## A2A in This Project

### Architecture

```
Lab Script (coordinator)          A2A Server (Docker)
┌──────────────────────┐         ┌──────────────────────┐
│  @observe(agent)     │  HTTP   │  FastAPI + model      │
│  A2AClient           │────────>│  POST /agents         │
│  - register_agent()  │         │  POST /tasks/send     │
│  - send_task()       │         │  GET  /agents         │
│  - list_agents()     │         │  DELETE /agents       │
│  Langfuse tracing    │         │  Langfuse tracing     │
└──────────────────────┘         └──────────────────────┘
     ↓ traces                          ↓ traces
    Langfuse (same project, separate traces)
```

Both sides trace to the same Langfuse project (same `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`), but they produce independent traces. This means you see two trace trees in the Langfuse UI for every A2A task: one from the lab script (coordinator logic) and one from the server (agent inference).

![A2A Server Tracing](images/a2a-server-tracing.svg)

---

### A2A Server (`a2a_server/server.py`)

| Property | Value |
|----------|-------|
| **Framework** | FastAPI |
| **Port** | 8003 |
| **Start command** | `docker compose up -d a2a-server` |
| **LLM backend** | [Configured chat endpoint](model-provider.md) |
| **Knowledge base** | 14 built-in documents covering Python, FastAPI, Docker, REST, LangGraph, Pydantic AI, A2A, multi-agent patterns, performance, databases, security, cloud, testing, CI/CD |
| **KB search** | Keyword-based search over document content for context injection |
| **Agent storage** | In-memory dictionary (cleared on restart or via `DELETE /agents`) |

---

### API Endpoints

| Method | Path | Purpose | Request Body | Response |
|--------|------|---------|-------------|----------|
| `POST` | `/agents` | Register a new agent | `{name, description, capabilities, system_prompt}` | Agent card |
| `GET` | `/agents` | List all registered agent cards (discovery) | -- | List of agent cards |
| `DELETE` | `/agents` | Clear all registered agents (between lab runs) | -- | Confirmation |
| `POST` | `/tasks/send` | Submit a task to a named agent, wait for result | `{agent_name, input_text, sender}` | `{task_id, state, artifacts}` |
| `GET` | `/health` | Health check | -- | `{agent_count, model, ollama_url}` |

---

### A2A Client (`labs/_a2a_protocol.py`)

The client is a thin HTTP wrapper used by all lab scripts:

```python
from labs._a2a_protocol import A2AClient

client = A2AClient()  # defaults to http://localhost:8003

# 1. Clear stale agents from previous runs
client.clear_agents()

# 2. Register specialist agents
client.register_agent(
    name="researcher",
    description="Research specialist",
    capabilities=["research", "analysis"],
    system_prompt="You are a research specialist...",
)

# 3. Discover registered agents
cards = client.list_agents()

# 4. Send a task and get the result
result = client.send_task("researcher", "Explain asyncio", sender="coordinator")
# result: {"task_id": "...", "state": "completed", "artifacts": [{"content": "..."}]}
```

---

### Task Execution Flow

The full lifecycle of a single A2A task, end to end:

1. **Registration** -- The lab script registers one or more agents on the A2A server, each with a name, description, capabilities list, and system prompt.
2. **Task submission** -- The lab script calls `client.send_task(agent_name, input_text, sender)`. This sends `POST /tasks/send` to the server.
3. **Agent lookup** -- The server finds the agent by exact name match. If no exact match, it falls back to fuzzy capability matching.
4. **Knowledge base search** -- The server searches its 14-document KB for keywords from the task input, retrieving relevant context snippets.
5. **Prompt construction** -- The server builds the LLM prompt by combining: the agent's `system_prompt` + the task `input_text` + retrieved KB context.
6. **LLM inference** -- The server calls the selected model with the constructed prompt and receives a response.
7. **Artifact creation** -- The server wraps the LLM response into an Artifact with content, type, and metadata (agent name, KB doc references).
8. **Response** -- The server returns `{task_id, state: "completed", artifacts: [...]}` to the lab script.
9. **Result extraction** -- The lab script reads `result["artifacts"][0]["content"]` and uses it for synthesis or further processing.

---

## Langfuse Observability

### Independent Tracing

The A2A server traces independently -- it creates its own traces in Langfuse, separate from the lab traces. Both use the same Langfuse project (same API keys), so all traces appear in the same Langfuse UI, but they are distinct trace trees.

**Filtering:**
- **Lab traces:** tagged with lab number + framework (e.g., `["lab-12", "a2a", "langgraph"]`)
- **Server traces:** tagged with `["a2a-server", "<agent-name>"]`
- **To see only server traces:** use the Tags dropdown in the Langfuse UI and filter by `a2a-server`

---

### Observation Types

**Lab side (coordinator):**

| Function | `as_type` | Name | Purpose |
|----------|-----------|------|---------|
| Agent entry point | `"agent"` | `a2a-coordinator`, `a2a-orchestrator-worker`, `a2a-debate` | Root span for the lab run |
| Sub-steps | span (default) | `discover-agents`, `route-tasks`, `execute-tasks`, `synthesize` | Phases within the coordinator |
| LLM calls | `"generation"` | via `traced_llm_call()` | Routing, decomposition, or judging LLM calls |
| Judge (Lab 14) | `"evaluator"` | `judge-debate` | Debate evaluation step |

**Server side:**

| Function | `as_type` | Name | Purpose |
|----------|-----------|------|---------|
| Task execution | `"agent"` | `a2a-task` | Root span for a single task |
| KB search | `"retriever"` | `search-kb` | Knowledge base keyword search |
| LLM inference | `"generation"` | `call-model` (with model + token usage) | Chat completion |

---

### Key Scores

| Score | Type | Lab | Meaning |
|-------|------|-----|---------|
| `routing-accuracy` | NUMERIC 0-1 | 12 | Did the coordinator route to the expected specialist agents? |
| `task-completion` | NUMERIC 0-1 | 12 | Fraction of tasks that completed successfully |
| `decomposition-quality` | NUMERIC 0-1 | 13 | Did the orchestrator identify the expected worker types? |
| `worker-completion` | NUMERIC 0-1 | 13 | Fraction of workers that completed successfully |
| `debate-coverage` | NUMERIC 0-1 | 14 | Fraction of perspective agents that produced arguments |
| `judge-quality` | NUMERIC 0-1 | 14 | Average reasoning score from judge evaluation |
| `answer-grounded` | BOOLEAN | 12-14 | Does the final answer contain expected key terms? |

---

## Labs Using A2A

| Lab | Pattern | Agents | What It Does |
|-----|---------|--------|--------------|
| **12** | A2A Communication | 3 specialists (research, development, architecture) | Query routing to domain experts |
| **13** | A2A Orchestrator | Dynamic workers (per subtask type) | Complex task decomposition + parallel execution |
| **14** | A2A Debate | Dynamic perspectives (per topic) | Multi-viewpoint argumentation + judging |

All labs run in **3 framework variants** (LangGraph, Pydantic AI, smolagents) **x 2 variants** (standard + barebone) = **18 scripts total**. All variants use the remote A2A server -- no framework-specific A2A implementation is needed because A2A communication is plain HTTP.

---

## MCP vs A2A: When to Use Which

| Aspect | MCP | A2A |
|--------|-----|-----|
| **Purpose** | Connect agents to tools | Connect agents to agents |
| **Communication** | Agent --> Tool (one-way invocation) | Agent <--> Agent (bidirectional tasks) |
| **Protocol** | JSON-RPC 2.0 | REST HTTP (task lifecycle) |
| **State** | Stateless tool calls | Stateful task lifecycle (submitted --> working --> completed/failed) |
| **Discovery** | Tool schemas via `tools/list` | Agent Cards with capabilities |
| **LLM calls** | Client-side (the agent calls its own LLM) | Server-side (each agent has its own LLM) |
| **Use when** | Agent needs external data or actions | Agent needs another agent's expertise |
| **This project** | Labs 05, 09 | Labs 12, 13, 14 |

**Rule of thumb:** if the callee needs to *reason* (use an LLM, apply judgment, produce creative output), use A2A. If the callee just needs to *execute* (fetch data, call an API, run a query), use MCP.

---

## Best Practices

1. **Register agents with clear system prompts** -- the A2A server uses these directly for LLM inference. A vague system prompt produces vague responses. Include the agent's role, domain expertise, and expected output format.

2. **Clear agents between runs** -- call `client.clear_agents()` at the start of every lab run to prevent stale registrations from previous executions from interfering.

3. **Use capability matching** -- register meaningful, specific capabilities (e.g., `["python", "async-programming"]` not just `["coding"]`) so that fuzzy discovery returns the right agent.

4. **Handle failures gracefully** -- always check `result["state"] == "completed"` before accessing `result["artifacts"]`. Log failed tasks with their `task_id` for debugging in Langfuse.

5. **Tag traces for filtering** -- use `propagate_attributes(tags=["a2a-server"])` on the server side and `tags=["lab-12", "a2a"]` on the lab side so you can filter in the Langfuse UI.

6. **Keep coordinator logic local** -- routing decisions, task decomposition, and judge evaluation should run in the lab script, not on the A2A server. Only specialist reasoning work should go through A2A.

7. **Monitor both sides** -- check lab traces for routing quality and coordination logic, and check server traces for LLM inference performance, token usage, and KB retrieval effectiveness.

---

## Further Reading

- [Google A2A Protocol](https://github.com/google/A2A) -- official repository
- [A2A Specification](https://google.github.io/A2A/) -- full protocol spec
- [Agentic Architectures Reference](agentic-architectures-reference.md) -- Section 6 on Multi-Agent Systems
- [Labs Guide](labs-guide.md) -- Labs 12-14 details
