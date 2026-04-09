---
name: langfuse-setup
description: Guide for implementing Langfuse observability using the Python SDK v4. Covers tracing, prompt management, sessions, scores, LLM-as-a-Judge, cost tracking, framework integration (Pydantic AI, LangGraph, smolagents), and all known SDK v4 pitfalls. Use when adding Langfuse to a project, debugging Langfuse integration issues, or setting up LLM observability.
allowed-tools: Read, Grep, Glob, Bash(pip *, python *, docker *), WebFetch(domain:langfuse.com)
---

# Langfuse v4 SDK Implementation Guide

Use this skill when implementing Langfuse observability in a new project. This guide covers all known pitfalls with the Langfuse Python SDK v4 and general integration patterns.

---

## 1. Installation & Setup

**Recommended SDK version:** `langfuse>=4.0.6,<5` (verified on v4.0.6). This guide targets the v4 SDK. Do **not** use v3 patterns — `update_current_trace()`, `langfuse.api.*`, and request wrapper objects are all removed or changed in v4.

```bash
pip install "langfuse>=4.0.6,<5" python-dotenv
```

```python
from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()  # reads LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST from env
```

Required `.env` variables:
```env
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=http://localhost:3000  # or https://cloud.langfuse.com
```

---

## 2. Tracing with @observe

The `@observe` decorator creates spans automatically. Nesting creates parent-child relationships.

```python
from langfuse import get_client, observe

langfuse = get_client()

@observe(name="my-pipeline")
def pipeline(query: str) -> str:
    context = retrieve(query)
    answer = generate(query, context)
    langfuse.update_current_span(output=answer)
    return answer

@observe(name="retrieve")
def retrieve(query: str) -> str:
    result = vector_db.search(query)
    langfuse.update_current_span(output=result, metadata={"source": "vector_db"})
    return result

@observe(name="generate", as_type="generation")
def generate(query: str, context: str) -> str:
    langfuse.update_current_generation(model="gpt-4", input=messages)
    response = llm_call(messages)
    langfuse.update_current_generation(output=response, usage_details={...})
    return response
```

### Observation Types (`as_type` parameter)

The `as_type` parameter controls how the observation renders in the Langfuse UI (icon, color, filtering). The default is `"span"`.

```python
@observe(name="my-pipeline")                          # Default: span
@observe(name="rag-agent", as_type="agent")           # Top-level agent runner
@observe(name="execute-tool", as_type="tool")         # Tool / MCP dispatch
@observe(name="retrieve", as_type="retriever")        # Doc retrieval / vector search
@observe(name="evaluate", as_type="evaluator")        # Scoring / judging / reranking
@observe(name="pipeline", as_type="chain")            # Pipeline orchestration
@observe(name="llm-call", as_type="generation")       # LLM call (enables update_current_generation)
@observe(name="embed-query", as_type="embedding")     # Embedding calls (supported, not yet used in labs)
```

All types support `update_current_span()`. Only `as_type="generation"` supports `update_current_generation()` (see pitfall 3c).

**CRITICAL:** Always call `langfuse.flush()` before your script exits, or buffered events will be lost.

---

## 3. Known SDK v4 Pitfalls (MUST READ)

### 3a. update_current_trace() is removed — use propagate_attributes()

```python
from langfuse import propagate_attributes

# WRONG — removed in v4
langfuse.update_current_trace(session_id="abc", user_id="alice", tags=["chat"])

# CORRECT — wrap the call site with propagate_attributes
with propagate_attributes(session_id="abc", user_id="alice", tags=["chat"]):
    result = my_observed_function()
```

### 3b. langfuse.api.* attribute is removed — use high-level methods or LangfuseAPI

```python
# WRONG — .api attribute removed in v4
langfuse.api.prompts.create(request=CreateTextPromptRequest(...))
langfuse.api.datasets.create(request=CreateDatasetRequest(...))

# CORRECT — use high-level methods
langfuse.create_prompt(name="summarizer", prompt="...", labels=["production"], config={...})
langfuse.create_dataset(name="my-dataset", description="...")
langfuse.create_dataset_item(dataset_name="my-dataset", input={...}, expected_output="...")

# For operations without high-level methods, use LangfuseAPI directly
from langfuse.api import LangfuseAPI
rest_api = LangfuseAPI(base_url=..., username=..., password=...)
rest_api.models.create(model_name="my-model", match_pattern="...", unit="TOKENS", ...)
rest_api.dataset_run_items.create(run_name="exp-v1", dataset_item_id=item.id, trace_id=tid)
```

### 3c. update_current_generation() silently does nothing on spans

If `@observe` doesn't have `as_type="generation"`, calling `update_current_generation()` has no effect and no error is raised.

```python
# WRONG — creates a span, update_current_generation is silently ignored
@observe(name="my-llm-call")
def call_llm(): ...

# CORRECT — creates a generation
@observe(name="my-llm-call", as_type="generation")
def call_llm(): ...
```

### 3d. as_type controls UI rendering, not tracing behavior

The `as_type` parameter controls how the observation renders in the Langfuse UI (icon, filtering). Using the wrong type won't break tracing but will make traces harder to navigate. The only functional difference is that `as_type="generation"` is required for `update_current_generation()` to work (see 3c above).

### 3e. Prompt linking requires prompt= AND as_type="generation"

Both conditions must be true for Prompts > Linked Generations to work:

```python
@observe(name="summarize", as_type="generation")  # MUST be generation
def summarize(text: str) -> str:
    prompt = langfuse.get_prompt("summarizer", label="production")
    compiled = prompt.compile(text=text)
    langfuse.update_current_generation(
        model=MODEL,
        input=compiled,
        prompt=prompt,  # MUST pass the prompt object
    )
```

### 3f. start_as_current_span() and start_as_current_generation() are removed

```python
# WRONG — removed in v4
with langfuse.start_as_current_span(name="my-span") as span: ...
with langfuse.start_as_current_generation(name="llm", model="gpt-4") as gen: ...

# CORRECT — use start_as_current_observation
with langfuse.start_as_current_observation(name="my-span") as span: ...
with langfuse.start_as_current_observation(name="llm", as_type="generation", model="gpt-4") as gen: ...
```

### 3g. get_current_trace_id() returns None outside @observe

Capture it inside the decorated function:

```python
@observe(name="my-pipeline")
def my_pipeline(q: str) -> tuple[str, str]:
    trace_id = langfuse.get_current_trace_id()  # valid here
    answer = do_work(q)
    return answer, trace_id  # return for use outside
```

### 3h. Self-hosted v3 server: avoid v2-only endpoints

SDK v4's `api.observations` and `api.metrics` point to v2 endpoints not available on self-hosted v3. Use `api.legacy.observations_v1` and `api.legacy.metrics_v1` instead.

---

## 4. Sessions, Users & Tags

Use `propagate_attributes()` to attach trace-level metadata. This replaces the removed `update_current_trace()`.

```python
from langfuse import propagate_attributes

# Group traces into a session (appears under Sessions in the UI)
with propagate_attributes(session_id="chat-thread-001"):
    response_1 = my_agent("Hello")
    response_2 = my_agent("Follow up question")

# Full example with all trace-level attributes
with propagate_attributes(
    session_id="chat-thread-001",     # groups traces into a session
    user_id="user-abc",               # appears under Users in the UI
    tags=["production", "v2"],         # filterable tags
    metadata={"env": "staging"},       # arbitrary key-value pairs
):
    result = my_observed_function()
```

**Sessions** group related traces (e.g., a multi-turn conversation) and are viewable under **Sessions** in the sidebar.

**Users** enable per-user trace filtering under **Users** in the sidebar.

**Tags** are free-form strings useful for filtering traces by environment, version, A/B test group, etc.

### Cross-Service Tracing (A2A Server Pattern)

When a separate service (e.g., an A2A server) independently traces to Langfuse, use `propagate_attributes(tags=[...])` as a context manager around `@observe`-decorated calls to set trace-level tags for filtering. This lets you distinguish traces from different services in the Langfuse UI.

```python
# a2a_server/server.py — independent service tracing to the same Langfuse project
from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()

@observe(name="handle-request", as_type="agent")
async def handle_request(query: str) -> str:
    docs = await retrieve(query)
    answer = await generate(query, docs)
    return answer

@observe(name="retrieve-docs", as_type="retriever")
async def retrieve(query: str) -> list[str]: ...

@observe(name="llm-call", as_type="generation")
async def generate(query: str, docs: list[str]) -> str: ...

# Entry point — wrap with propagate_attributes to tag all traces from this service
async def on_task(request):
    with propagate_attributes(tags=["a2a-server"]):
        return await handle_request(request.query)
```

Filter by the `a2a-server` tag in the Langfuse UI to see only traces from this service.

---

## 5. Scores & Evaluation

### Scoring by ID (outside @observe)

```python
langfuse.create_score(
    trace_id="trace-abc",
    name="relevance",
    value=0.95,
    data_type="NUMERIC",       # NUMERIC (default), BOOLEAN, or CATEGORICAL
    comment="Highly relevant response",
)

# Score a specific observation within a trace
langfuse.create_score(
    trace_id="trace-abc",
    observation_id="obs-xyz",
    name="faithfulness",
    value=1.0,
)
```

### Scoring inside @observe

```python
@observe(name="my-pipeline")
def my_pipeline(query: str) -> str:
    result = do_work(query)

    # Score the current trace
    langfuse.score_current_trace(name="quality", value=0.9)

    # Score the current span
    langfuse.score_current_span(name="latency-ok", value=True, data_type="BOOLEAN")

    return result
```

### Score data types

| Data Type | Value | Use Case |
|---|---|---|
| `NUMERIC` | Any float (e.g., 0.0–1.0) | Quality scores, confidence, latency |
| `BOOLEAN` | `True` / `False` | Pass/fail checks, correctness |
| `CATEGORICAL` | String (e.g., `"positive"`) | Sentiment, routing category, difficulty |

### LLM-as-a-Judge (server-side evaluators)

Langfuse can automatically score traces using an LLM. Configure under **LLM-as-a-Judge** in the sidebar:

1. **Create an LLM Connection** under Settings > LLM Connections (provider, base URL, API key, model)
2. **Create an evaluator template** with a scoring prompt using `{{input}}`, `{{output}}`, `{{ground_truth}}` variables
3. **Attach the evaluator** to run on new traces matching specific criteria

Pre-built templates (hallucination, toxicity, helpfulness) are available via Langfuse and RAGAS. All evaluator runs create visible traces filterable by environment `langfuse-llm-as-a-judge`.

---

## 6. Cost Tracking

Langfuse auto-calculates costs when a generation span has token usage and a matching model definition with pricing exists.

### Reporting token usage

```python
@observe(name="llm-call", as_type="generation")
def call_llm(messages: list) -> str:
    response = client.chat.completions.create(model="gpt-4", messages=messages)

    langfuse.update_current_generation(
        model="gpt-4",
        output=response.choices[0].message.content,
        usage_details={
            "input": response.usage.prompt_tokens,
            "output": response.usage.completion_tokens,
        },
    )
    return response.choices[0].message.content
```

### Explicit cost ingestion (when auto-calculation isn't available)

```python
langfuse.update_current_generation(
    cost_details={
        "input": 0.001,       # USD
        "output": 0.002,      # USD
    },
)
```

### Custom model pricing

Register custom models so Langfuse can auto-calculate costs:

```python
from langfuse.api import LangfuseAPI
rest_api = LangfuseAPI(base_url=..., username=..., password=...)
rest_api.models.create(
    model_name="my-custom-model",
    match_pattern=r"my-custom-model",
    unit="TOKENS",
    input_price=0.0000025,   # per token
    output_price=0.000010,
)
```

Cost data appears under **Dashboards** in the sidebar.

---

## 7. Prompt Management

### Creating prompts

```python
# Text prompt
langfuse.create_prompt(
    name="summarizer",
    prompt="Summarize the following text:\n\n{{text}}",
    labels=["production"],       # "production" label = served by default
    config={"temperature": 0.3},
)

# Chat prompt
langfuse.create_prompt(
    name="chat-assistant",
    type="chat",
    prompt=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "{{user_input}}"},
    ],
    labels=["production"],
)
```

### Fetching and using prompts

```python
# Fetch by label (default: "production")
prompt = langfuse.get_prompt("summarizer", label="production")

# Compile with variables
compiled = prompt.compile(text="Long document here...")

# Access config
temperature = prompt.config.get("temperature", 0.7)
```

### Versioning workflow

1. Create a new version of the prompt in the Langfuse UI or via `create_prompt()` (each call creates a new version)
2. Move the `production` label to the new version in the UI
3. Code using `get_prompt("name", label="production")` picks up the change — no deploy needed

### Linking prompts to generations

Pass the prompt object to `update_current_generation()` so it appears under **Prompts > Linked Generations**:

```python
@observe(name="summarize", as_type="generation")
def summarize(text: str) -> str:
    prompt = langfuse.get_prompt("summarizer", label="production")
    compiled = prompt.compile(text=text)
    langfuse.update_current_generation(
        model="gpt-4",
        input=compiled,
        prompt=prompt,   # links this generation to the prompt version
    )
    response = llm_call(compiled)
    langfuse.update_current_generation(output=response)
    return response
```

---

## 8. Datasets & Experiments

### Creating datasets

```python
langfuse.create_dataset(name="qa-golden", description="Golden QA pairs for regression testing")

langfuse.create_dataset_item(
    dataset_name="qa-golden",
    input={"question": "What is the capital of France?"},
    expected_output="Paris",
)
```

### Running experiments

```python
dataset = langfuse.get_dataset("qa-golden")
for item in dataset.items:
    # Run your pipeline and capture the trace
    with propagate_attributes(tags=["experiment-v2"]):
        result, trace_id = my_pipeline(item.input["question"])

    # Link the run to the dataset item
    from langfuse.api import LangfuseAPI
    rest_api = LangfuseAPI(base_url=..., username=..., password=...)
    rest_api.dataset_run_items.create(
        run_name="experiment-v2",
        dataset_item_id=item.id,
        trace_id=trace_id,
    )
```

Or use the high-level `run_experiment()`:

```python
def task(item):
    return my_pipeline(item.input["question"])

def evaluator(item, result):
    return {"score": 1.0 if result == item.expected_output else 0.0}

langfuse.run_experiment(
    name="experiment-v2",
    data="qa-golden",
    task=task,
    evaluators=[evaluator],
)
```

---

## 9. OpenAI SDK Auto-Instrumentation

The Langfuse SDK v4 auto-instruments the OpenAI SDK via an in-process OpenTelemetry bridge (no external OTEL Collector needed — `get_client()` registers a `TracerProvider` that sends spans directly to the Langfuse API over HTTP):

```python
from langfuse import get_client
from openai import OpenAI

langfuse = get_client()  # enables OTEL-based auto-instrumentation
client = OpenAI()

# All OpenAI calls are automatically traced as generations
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello!"}],
)
langfuse.flush()
```

To group OpenAI calls under a parent trace, wrap them with `@observe`:

```python
@observe(name="my-workflow")
def workflow(query: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": query}],
    )
    return response.choices[0].message.content
```

For framework-specific Langfuse integration, see the dedicated skills:
- **langfuse-pydantic-ai** — OTEL-native auto-tracing, provider setup, structured output
- **langfuse-langgraph** — Manual `@observe` per node, state management, generation tracking
- **langfuse-smolagents** — OTEL-native auto-tracing, `@tool` requirements, agent inspection

---

## 10. SDK v4 Method Quick Reference (verified on v4.0.6)

| Method | Purpose |
|--------|---------|
| `propagate_attributes(session_id=, user_id=, tags=, metadata=)` | Context manager for trace-level attributes (replaces `update_current_trace`) |
| `langfuse.update_current_span(...)` | Update active span (name, input, output, metadata) — **no** session_id/user_id/tags |
| `langfuse.update_current_generation(...)` | Update active generation (+ model, usage_details, cost_details, prompt) — requires `as_type="generation"` |
| `langfuse.start_as_current_observation(...)` | Context manager for child span/generation (flexible `as_type`) |
| `langfuse.start_observation(...)` | Create child observation (non-context-manager) |
| `langfuse.get_current_trace_id()` | Current trace ID (None outside @observe) |
| `langfuse.get_current_observation_id()` | Current observation/span ID (None outside @observe) |
| `langfuse.create_score(...)` | Score a trace/observation by ID |
| `langfuse.score_current_trace(...)` | Score current trace (inside @observe) |
| `langfuse.score_current_span(...)` | Score current span (inside @observe) |
| `langfuse.create_trace_id(seed=...)` | Deterministic trace ID |
| `langfuse.create_prompt(name=, prompt=, labels=, config=)` | Create prompt (text or chat via `type=`) |
| `langfuse.get_prompt(name, label=...)` | Fetch prompt by name and label |
| `langfuse.create_dataset(name=, description=)` | Create dataset |
| `langfuse.create_dataset_item(dataset_name=, input=, expected_output=)` | Create dataset item |
| `langfuse.get_dataset(name)` | Fetch dataset + items |
| `langfuse.run_experiment(name=, data=, task=, evaluators=)` | Run experiment against dataset |
| `langfuse.set_current_trace_io(input=, output=)` | Set trace I/O |
| `langfuse.set_current_trace_as_public()` | Make current trace public |
| `langfuse.flush()` | Force-send all buffered events |

---

## 11. Langfuse UI Navigation

Exact sidebar labels (tutorials often get these wrong):

| Sidebar Label | What It Shows |
|---|---|
| **Tracing** | All traces (NOT "Traces") |
| **Dashboards** | Cost/latency charts (NOT "Dashboard", and NOT scores) |
| **Scores** | All scores table |
| **Prompts** | Managed prompts + Linked Generations |
| **Sessions** | Session-grouped traces (requires `propagate_attributes(session_id=...)`) |
| **Users** | Per-user traces (requires `propagate_attributes(user_id=...)`) |
| **LLM-as-a-Judge** | Server-side evaluator config (NOT SDK eval results) |
| **Datasets** | Datasets + experiment runs |
| **Settings > LLM Connections** | LLM provider config (NOT "LLM API Keys") |
