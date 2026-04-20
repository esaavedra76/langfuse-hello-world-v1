"""
A2A Agent Server — Remote agent execution over HTTP.

Hosts A2A-protocol agents that process tasks via LLM inference (Ollama).
Lab scripts register agents dynamically and send tasks over HTTP, making
the specialist/worker/perspective agents true remote processes — not
in-process mocks.

Run locally:  python server.py
Docker:       Built and started via docker-compose (a2a-server service)
API:          http://localhost:8003
Docs:         http://localhost:8003/docs
"""

import json as json_module
import os
import time
import traceback as tb_module
import uuid
import logging

import requests as http_requests
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.responses import Response
import uvicorn
from langfuse import get_client, observe, propagate_attributes

# ── Prometheus Metrics ────────────────────────────────────────────────
from prometheus_client import (
    Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST,
)

REQUEST_COUNT = Counter(
    "a2a_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "a2a_request_duration_seconds",
    "HTTP request latency",
    ["method", "endpoint"],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0],
)
ACTIVE_AGENTS = Gauge(
    "a2a_active_agents",
    "Number of registered agents",
)
LLM_CALL_DURATION = Histogram(
    "a2a_llm_call_duration_seconds",
    "LLM inference latency",
    ["model"],
    buckets=[0.5, 1, 2, 5, 10, 30, 60, 120, 300],
)
LLM_CALL_COUNT = Counter(
    "a2a_llm_calls_total",
    "Total LLM calls",
    ["model", "status"],
)
ERROR_COUNT = Counter(
    "a2a_errors_total",
    "Total errors",
    ["error_type"],
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("a2a-server")

# ── Configuration ─────────────────────────────────────────────────────

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:e2b")
OLLAMA_THINK = os.getenv("OLLAMA_THINK", "false").lower() in ("true", "1", "yes")
A2A_PORT = int(os.getenv("A2A_PORT", "8003"))
MAX_TOKENS = int(os.getenv("A2A_MAX_TOKENS", "2048"))

langfuse = get_client()

app = FastAPI(
    title="A2A Agent Server",
    version="1.0.0",
    description=(
        "Agent-to-Agent protocol server hosting remote specialist agents.\n\n"
        "Lab scripts register agents via POST /agents and submit tasks via "
        "POST /tasks/send. Each task is processed by searching the built-in "
        "knowledge base and calling Ollama for LLM inference."
    ),
)


# ── OpenTelemetry Auto-Instrumentation ────────────────────────────────
# Adds automatic HTTP span instrumentation for every FastAPI request.
# Spans are exported to Langfuse via its OTEL endpoint.

try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanExporter
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    _otel_endpoint = os.getenv(
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "http://langfuse-web:3000/api/public/otel",
    )
    _lf_public = os.getenv("LANGFUSE_PUBLIC_KEY", "pk-lf-hello-world")
    _lf_secret = os.getenv("LANGFUSE_SECRET_KEY", "sk-lf-hello-world")

    # Only set up OTEL if no TracerProvider is already registered
    if not isinstance(trace.get_tracer_provider(), TracerProvider):
        _exporter = OTLPSpanExporter(
            endpoint=f"{_otel_endpoint}/v1/traces",
            headers={
                "Authorization": f"Basic {_lf_public}:{_lf_secret}",
            },
        )
        _provider = TracerProvider()
        _provider.add_span_processor(BatchSpanExporter(_exporter))
        trace.set_tracer_provider(_provider)

    FastAPIInstrumentor.instrument_app(app)
    log.info("OTEL FastAPI auto-instrumentation enabled")
except ImportError:
    log.warning("OpenTelemetry packages not installed — skipping auto-instrumentation")
except Exception as e:
    log.warning("OTEL setup failed (non-fatal): %s", e)


# ── HTTP Middleware: Metrics + Error Tracking ─────────────────────────

@app.middleware("http")
async def metrics_and_error_middleware(request: Request, call_next):
    """Record request metrics and structured error events."""
    # Skip metrics endpoint to avoid self-referential counting
    if request.url.path == "/metrics":
        return await call_next(request)

    t0 = time.perf_counter()
    try:
        response = await call_next(request)
        elapsed = time.perf_counter() - t0
        endpoint = request.url.path
        REQUEST_COUNT.labels(
            method=request.method, endpoint=endpoint, status=response.status_code,
        ).inc()
        REQUEST_LATENCY.labels(method=request.method, endpoint=endpoint).observe(elapsed)
        return response
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        error_type = type(exc).__name__
        ERROR_COUNT.labels(error_type=error_type).inc()
        REQUEST_COUNT.labels(
            method=request.method, endpoint=request.url.path, status=500,
        ).inc()
        REQUEST_LATENCY.labels(method=request.method, endpoint=request.url.path).observe(elapsed)
        # Structured error log for Loki error tracking dashboard
        error_event = {
            "error_type": error_type,
            "message": str(exc),
            "stack_trace": tb_module.format_exc(),
            "path": str(request.url.path),
            "method": request.method,
        }
        log.error("STRUCTURED_ERROR | %s", json_module.dumps(error_event))
        raise


# ── Knowledge Base (combined from labs 12 + 13) ──────────────────────

KNOWLEDGE_BASE = [
    # Lab 12: Agent frameworks & protocols
    {"id": "kb01", "title": "Python asyncio", "content": "Python asyncio provides infrastructure for writing single-threaded concurrent code using coroutines, multiplexing I/O access over sockets and other resources. Key components: event loop, coroutines (async def), tasks, futures. asyncio.gather() runs multiple coroutines concurrently. Use await to suspend until a result is ready."},
    {"id": "kb02", "title": "FastAPI Framework", "content": "FastAPI is a modern Python web framework for building APIs. It uses Pydantic for validation and type hints for auto-documentation. Key features: automatic OpenAPI docs, async support, dependency injection, middleware. Performance comparable to NodeJS and Go thanks to Starlette and uvicorn."},
    {"id": "kb03", "title": "Docker Compose", "content": "Docker Compose defines multi-container applications in a YAML file. Key directives: services, volumes, networks, ports, environment, depends_on. Use 'docker compose up -d' to start, 'docker compose down' to stop. Compose v2 is the current standard with improved networking and build features."},
    {"id": "kb04", "title": "REST API Design", "content": "REST APIs use HTTP methods (GET, POST, PUT, DELETE) on resource URLs. Best practices: use nouns not verbs in URLs, version APIs (v1/v2), return proper status codes (200, 201, 404, 500), paginate large collections, use HATEOAS for discoverability. Authentication: API keys, OAuth 2.0, JWT."},
    {"id": "kb05", "title": "LangGraph Patterns", "content": "LangGraph models workflows as directed graphs with nodes (Python functions) and edges (transitions). StateGraph is the main class. Key patterns: sequential chains, conditional routing, cyclic loops (evaluate-optimize), parallel fan-out/fan-in. Compile with graph.compile(), execute with graph.invoke()."},
    {"id": "kb06", "title": "Pydantic AI Agents", "content": "Pydantic AI builds LLM agents with type-safe structured output. Agent class takes a model and system prompt. Tools defined with @agent.tool_plain or @agent.tool. Supports retries, structured output via result_type, and dependency injection. Uses OTEL for auto-tracing with Langfuse."},
    {"id": "kb06b", "title": "Google ADK Agents", "content": "Google's Agent Development Kit (ADK) is a production-grade agent runner built around LlmAgent, LiteLlm (multi-provider wrapper routed by prefix: ollama_chat/, gemini/, azure/, bedrock/), and InMemoryRunner (async event-stream executor). Tools are plain Python functions with Google-style Args: docstrings — no decorator. ADK has no run_sync; wrap run_async() in asyncio.run(). Langfuse integration is layered via @observe(as_type='agent') wrappers with OTEL passthrough for LiteLLM generations. Multimodal uses types.Content with Part(text=...) + Part(inline_data=Blob(data=bytes, mime_type='image/jpeg'))."},
    {"id": "kb07", "title": "A2A Protocol", "content": "Google's Agent-to-Agent (A2A) protocol enables interoperability between AI agents. Core concepts: Agent Cards (capability discovery at /.well-known/agent.json), Tasks (units of work with lifecycle: submitted->working->completed), Artifacts (results), and Streaming (push notifications). A2A complements MCP -- MCP connects agents to tools, A2A connects agents to agents."},
    {"id": "kb08", "title": "Multi-Agent Architectures", "content": "Multi-agent systems organize multiple LLM agents for collaboration. Three topologies: Supervisor (central coordinator delegates to specialists), Peer-to-Peer/Swarm (agents hand off directly), Hierarchical (tiered management). Key challenges: 40% of pilots fail within 6 months, 3-5x debugging time, 200-500ms coordination delays compound across agents."},
    # Lab 13: Software engineering
    {"id": "kb09", "title": "Python Performance", "content": "Python performance optimization techniques include: profiling with cProfile and line_profiler, using list comprehensions over loops, leveraging built-in functions (map, filter), avoiding global variable lookups, using __slots__ in classes, employing generators for large datasets, and utilizing multiprocessing for CPU-bound tasks. PyPy can provide 5-10x speedup for compatible code."},
    {"id": "kb10", "title": "Database Design", "content": "Database design principles: normalize to 3NF to reduce redundancy, denormalize strategically for read-heavy workloads, use proper indexing (B-tree for equality, GIN for full-text, BRIN for sorted data), implement connection pooling, use EXPLAIN ANALYZE to optimize queries, partition large tables, and implement proper migration strategies. PostgreSQL and MySQL are the most common choices."},
    {"id": "kb11", "title": "API Security", "content": "API security best practices: use HTTPS everywhere, implement rate limiting (token bucket or sliding window), validate all inputs (Pydantic, JSON Schema), use OAuth 2.0 with PKCE for authentication, implement CORS properly, use API keys for service-to-service auth, log all access attempts, rotate secrets regularly, and scan for OWASP API Top 10 vulnerabilities."},
    {"id": "kb12", "title": "Cloud Architecture", "content": "Cloud architecture patterns: microservices for independent deployment, event-driven for loose coupling, CQRS for read/write separation, saga pattern for distributed transactions, circuit breaker for fault tolerance, sidecar for cross-cutting concerns. AWS, GCP, and Azure all support containerized deployments with Kubernetes or managed services."},
    {"id": "kb13", "title": "Testing Strategies", "content": "Testing pyramid: unit tests (fast, isolated, 70% of tests), integration tests (component boundaries, 20%), end-to-end tests (full workflows, 10%). Key practices: test behavior not implementation, use fixtures and factories, mock external dependencies, run tests in CI/CD, measure coverage but don't worship it. Tools: pytest, unittest, hypothesis for property-based testing."},
    {"id": "kb14", "title": "CI/CD Pipelines", "content": "CI/CD pipeline stages: lint -> test -> build -> deploy. Best practices: run fast checks first, parallelize test suites, use caching for dependencies, implement blue-green or canary deployments, automate rollbacks, use infrastructure as code (Terraform, Pulumi). GitHub Actions, GitLab CI, and Jenkins are popular CI/CD platforms. Deploy frequency correlates with team performance (DORA metrics)."},
]


@observe(name="search-kb", as_type="retriever")
def search_kb(query: str, top_k: int = 3) -> list[dict]:
    """Simple keyword search over the built-in knowledge base."""
    langfuse.update_current_span(input={"query": query, "top_k": top_k})
    query_terms = set(query.lower().split())
    scores = []
    for doc in KNOWLEDGE_BASE:
        text = doc["content"].lower()
        score = sum(min(text.count(t), 3) for t in query_terms if len(t) > 2)
        if score > 0:
            scores.append((score, doc))
    scores.sort(key=lambda x: x[0], reverse=True)
    results = [doc for _, doc in scores[:top_k]]
    log.info("search-kb | query=%s | terms=%d | hits=%d | docs=%s",
             query[:60], len(query_terms), len(results), [d["id"] for d in results])
    langfuse.update_current_span(output={"docs": [d["id"] for d in results], "count": len(results)})
    return results


# ── Agent Registry ────────────────────────────────────────────────────

# agent_id -> {"agent_id", "name", "description", "capabilities", "system_prompt"}
_agents: dict[str, dict] = {}


# ── Ollama LLM Call ───────────────────────────────────────────────────

@observe(name="call-ollama", as_type="generation")
def call_ollama(
    messages: list[dict],
    max_tokens: int = MAX_TOKENS,
    temperature: float = 0.7,
) -> str:
    """Call Ollama native API and return the response content."""
    langfuse.update_current_generation(
        input=messages,
        model=OLLAMA_MODEL,
        metadata={"provider": "ollama", "think": OLLAMA_THINK},
    )
    t0 = time.perf_counter()
    status = "success"
    try:
        resp = http_requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "think": OLLAMA_THINK,
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": temperature,
                },
            },
            timeout=300,
        )
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "")
        elapsed = time.perf_counter() - t0
        log.info("ollama | model=%s | %.0fms | %d chars", OLLAMA_MODEL, elapsed * 1000, len(content))
        # Extract token usage if available
        usage = {}
        if "prompt_eval_count" in data:
            usage["input"] = data["prompt_eval_count"]
        if "eval_count" in data:
            usage["output"] = data["eval_count"]
        langfuse.update_current_generation(output=content, usage_details=usage or None)
        # Prometheus metrics
        LLM_CALL_DURATION.labels(model=OLLAMA_MODEL).observe(elapsed)
        LLM_CALL_COUNT.labels(model=OLLAMA_MODEL, status="success").inc()
        return content
    except Exception:
        status = "error"
        LLM_CALL_COUNT.labels(model=OLLAMA_MODEL, status="error").inc()
        LLM_CALL_DURATION.labels(model=OLLAMA_MODEL).observe(time.perf_counter() - t0)
        raise


# ── Request / Response Models ─────────────────────────────────────────

class AgentRegistration(BaseModel):
    name: str = Field(description="Agent name (e.g. 'researcher', 'coder')")
    description: str = Field(description="What this agent does")
    capabilities: list[str] = Field(description="List of capability tags")
    system_prompt: str = Field(description="System prompt for the agent's LLM calls")


class AgentCard(BaseModel):
    agent_id: str
    name: str
    description: str
    capabilities: list[str]


class TaskRequest(BaseModel):
    agent_name: str = Field(description="Name of the target agent")
    input_text: str = Field(description="Task input / sub-task description")
    sender: str = Field(default="coordinator", description="Name of the sending agent")


class ArtifactResponse(BaseModel):
    content: str
    type: str = "text"
    metadata: dict = Field(default_factory=dict)


class TaskResponse(BaseModel):
    task_id: str
    input: str
    sender: str
    receiver: str
    state: str
    artifacts: list[ArtifactResponse] = Field(default_factory=list)
    error: str | None = None
    elapsed_s: float | None = None


# ── API Endpoints ─────────────────────────────────────────────────────

@app.post("/agents", response_model=AgentCard)
def register_agent(body: AgentRegistration):
    """Register a new A2A agent with the server."""
    agent_id = str(uuid.uuid4())[:8]
    _agents[agent_id] = {
        "agent_id": agent_id,
        "name": body.name,
        "description": body.description,
        "capabilities": body.capabilities,
        "system_prompt": body.system_prompt,
    }
    ACTIVE_AGENTS.inc()
    log.info("register | %s (%s) | capabilities=%s | prompt=%d chars", body.name, agent_id, body.capabilities, len(body.system_prompt))
    return AgentCard(
        agent_id=agent_id,
        name=body.name,
        description=body.description,
        capabilities=body.capabilities,
    )


@observe(name="a2a-task", as_type="agent")
def _execute_task(agent: dict, task_id: str, input_text: str, sender: str) -> TaskResponse:
    """Execute a task: search KB, call LLM, return result. Traced as a Langfuse agent."""
    langfuse.update_current_span(
        input={"task_id": task_id, "agent": agent["name"], "input": input_text, "sender": sender},
        metadata={"agent_id": agent["agent_id"], "capabilities": agent["capabilities"]},
    )
    t0 = time.perf_counter()
    try:
        # Search knowledge base for context
        docs = search_kb(input_text)
        context = ""
        if docs:
            context = "\n\nRelevant knowledge:\n" + "\n".join(
                f"[{d['id']}] {d['title']}: {d['content']}" for d in docs
            )

        # Build messages and call LLM
        messages = [
            {"role": "system", "content": agent["system_prompt"]},
            {"role": "user", "content": f"Sub-task: {input_text}{context}"},
        ]
        result = call_ollama(messages)
        elapsed = time.perf_counter() - t0

        log.info("task %s | completed | %.2fs | %d chars", task_id, elapsed, len(result))
        response = TaskResponse(
            task_id=task_id,
            input=input_text,
            sender=sender,
            receiver=agent["agent_id"],
            state="completed",
            artifacts=[ArtifactResponse(
                content=result,
                metadata={"agent": agent["name"], "kb_docs": [d["id"] for d in docs]},
            )],
            elapsed_s=round(elapsed, 2),
        )
        langfuse.update_current_span(output={"state": "completed", "chars": len(result)})
        return response
    except Exception as e:
        elapsed = time.perf_counter() - t0
        error_type = type(e).__name__
        ERROR_COUNT.labels(error_type=error_type).inc()
        log.error("task %s | failed | %.2fs | %s", task_id, elapsed, e)
        # Structured error for Loki
        error_event = {
            "error_type": error_type,
            "message": str(e),
            "stack_trace": tb_module.format_exc(),
            "path": "/tasks/send",
            "method": "POST",
            "task_id": task_id,
            "agent": agent["name"],
        }
        log.error("STRUCTURED_ERROR | %s", json_module.dumps(error_event))
        langfuse.update_current_span(
            output={"state": "failed", "error": str(e)},
            metadata={"elapsed_s": round(elapsed, 2)},
        )
        return TaskResponse(
            task_id=task_id,
            input=input_text,
            sender=sender,
            receiver=agent.get("agent_id", "unknown"),
            state="failed",
            error=str(e),
            elapsed_s=round(elapsed, 2),
        )


@app.post("/tasks/send", response_model=TaskResponse)
def send_task(body: TaskRequest):
    """Submit a task to a registered agent. The agent searches the knowledge
    base, calls Ollama, and returns the result synchronously."""
    # Find agent by name
    agent = None
    for a in _agents.values():
        if a["name"] == body.agent_name:
            agent = a
            break

    # Fallback: fuzzy capability match
    if agent is None:
        for a in _agents.values():
            if any(
                body.agent_name.lower() in cap.lower() or cap.lower() in body.agent_name.lower()
                for cap in a["capabilities"]
            ):
                agent = a
                break

    if agent is None:
        raise HTTPException(status_code=404, detail=f"Agent '{body.agent_name}' not found")

    task_id = str(uuid.uuid4())[:8]
    log.info("task %s | agent=%s | sender=%s | input=%s", task_id, agent["name"], body.sender, body.input_text[:80])
    log.info("task %s | agent_id=%s | capabilities=%s", task_id, agent["agent_id"], agent["capabilities"])

    with propagate_attributes(tags=["a2a-server", agent["name"]], metadata={"task_id": task_id}):
        result = _execute_task(agent, task_id, body.input_text, body.sender)
    log.info("task %s | state=%s | %.2fs", task_id, result.state, result.elapsed_s or 0)
    langfuse.flush()
    return result


@app.get("/agents", response_model=list[AgentCard])
def list_agents_endpoint():
    """List all registered agent cards (A2A discovery)."""
    log.info("list-agents | count=%d", len(_agents))
    return [
        AgentCard(
            agent_id=a["agent_id"],
            name=a["name"],
            description=a["description"],
            capabilities=a["capabilities"],
        )
        for a in _agents.values()
    ]


@app.delete("/agents")
def clear_agents():
    """Remove all registered agents. Useful between lab runs."""
    names = [a["name"] for a in _agents.values()]
    count = len(_agents)
    _agents.clear()
    ACTIVE_AGENTS.set(0)
    log.info("clear | removed %d agents: %s", count, names)
    return {"cleared": True, "removed": count}


# ── Prometheus Metrics Endpoint ───────────────────────────────────────

@app.get("/metrics")
def metrics():
    """Prometheus metrics endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ── Health ────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "agents": len(_agents),
        "model": OLLAMA_MODEL,
        "ollama_url": OLLAMA_BASE_URL,
    }


# ── Entrypoint ────────────────────────────────────────────────────────

if __name__ == "__main__":
    log.info("Starting A2A Agent Server on port %d ...", A2A_PORT)
    log.info("Ollama: %s  Model: %s  Think: %s", OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_THINK)
    log.info("Langfuse: %s  Tracing: %s  Auth: %s",
             langfuse._base_url, langfuse._tracing_enabled, langfuse.auth_check())
    log.info("Knowledge base: %d documents", len(KNOWLEDGE_BASE))
    uvicorn.run(app, host="0.0.0.0", port=A2A_PORT)
