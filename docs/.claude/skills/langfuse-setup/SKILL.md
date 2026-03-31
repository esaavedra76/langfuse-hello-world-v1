---
name: langfuse-setup
description: Guide for implementing Langfuse v3 observability in a new project using the Python SDK with Ollama or any OpenAI-compatible LLM. Covers tracing, prompt management, sessions, scores, LLM-as-a-Judge, cost tracking, and all known SDK v3 pitfalls. Use when adding Langfuse to a project, debugging Langfuse integration issues, or setting up LLM observability.
allowed-tools: Read, Grep, Glob, Bash(pip *, python *, docker *), WebFetch(domain:langfuse.com)
---

# Langfuse v3 Implementation Guide

Use this skill when implementing Langfuse observability in a new project. This guide is based on real implementation experience and covers all known pitfalls with the Langfuse Python SDK v3.

For the full known-issues reference, read: `docs/known-issues-and-fixes.md`

---

## 1. Installation & Setup

**Recommended SDK version:** `langfuse>=3.14.0` (verified). This guide targets the v3 SDK exclusively. Do **not** use v2 — its API surface differs significantly (`update_current_trace()`, `start_as_current_span()`, import paths, and scoring all changed). If upgrading from v2, see [Langfuse Python SDK v3 migration guide](https://langfuse.com/docs/sdk/python#upgrading-from-v2).

```bash
pip install "langfuse>=3.14.0" python-dotenv
```

```python
from langfuse import get_client, observe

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

**CRITICAL:** Always call `langfuse.flush()` before your script exits, or buffered events will be lost.

---

## 3. Known SDK v3 Pitfalls (MUST READ)

### 3a. update_current_span() does NOT accept tags, session_id, or user_id

```python
# WRONG — will raise TypeError
langfuse.update_current_span(tags=["demo"], session_id="abc", user_id="alice")

# CORRECT — put them in metadata (for searchability only, NOT for Sessions/Users views)
langfuse.update_current_span(metadata={"tags": ["demo"]})
```

### 3b. session_id, user_id, and tags — use update_current_trace(), NOT update_current_span()

`update_current_span()` does NOT accept these fields (see 3a). Use `update_current_trace()` instead, which directly supports them:

```python
@observe(name="my-function")
def my_function(session_id: str, user_id: str):
    langfuse.update_current_trace(
        session_id=session_id,
        user_id=user_id,
        tags=["my-tag"],
    )
```

This populates the Sessions and Users sidebar views in the Langfuse UI.

**Alternative (low-level ingestion API):** If you need to set trace fields from outside the SDK's decorator context, you can use the ingestion API directly. Note the import path — `langfuse.api.resources`, not `langfuse.api`:

```python
import uuid
from datetime import datetime, timezone
from langfuse.api.resources.ingestion.types import IngestionEvent_TraceCreate, TraceBody

trace_id = langfuse.get_current_trace_id()
langfuse.api.ingestion.batch(batch=[
    IngestionEvent_TraceCreate(
        id=str(uuid.uuid4()),
        timestamp=datetime.now(timezone.utc).isoformat(),
        body=TraceBody(id=trace_id, session_id=session_id, user_id=user_id, tags=["my-tag"]),
    ),
])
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

### 3d. Prompt linking requires prompt= AND as_type="generation"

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

### 3e. api.prompts.create() requires request wrapper objects

Note the import path uses `langfuse.api.resources`, not `langfuse.api`:

```python
from langfuse.api.resources.prompts.types import CreateTextPromptRequest, CreateChatPromptRequest

# WRONG
langfuse.api.prompts.create(name="my-prompt", prompt="...", labels=["production"])

# CORRECT
langfuse.api.prompts.create(request=CreateTextPromptRequest(
    name="my-prompt",
    prompt="Summarize: {{text}}",
    labels=["production"],
    config={"model": "gpt-4", "temperature": 0.3},
))
```

Note: Other `langfuse.api.*` endpoints (datasets, dataset_items, dataset_run_items, models) also require request wrapper objects with **camelCase** parameter names. See 3h for the dataset example.

### 3f. Scoring — prefer langfuse.create_score() or score_current_trace()

`api.score.create()` exists but requires a `request=CreateScoreRequest(...)` wrapper. The high-level helpers are simpler:

```python
# Low-level (works but verbose)
from langfuse.api.resources.score.types import CreateScoreRequest
langfuse.api.score.create(request=CreateScoreRequest(
    trace_id=tid, name="quality", value=0.9, data_type="NUMERIC",
))

# PREFERRED — high-level helper (accepts kwargs directly)
langfuse.create_score(trace_id=tid, name="quality", value=0.9, data_type="NUMERIC")

# Inside @observe — even simpler (auto-resolves current trace)
langfuse.score_current_trace(name="quality", value=0.9, data_type="NUMERIC")

# For categorical scores, use value= (not string_value=)
langfuse.create_score(trace_id=tid, name="label", value="good", data_type="CATEGORICAL")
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

### 3h. Dataset experiment runs need explicit linking

```python
from langfuse.api.resources.dataset_run_items.types import CreateDatasetRunItemRequest

for item in langfuse.api.dataset_items.list(dataset_name="my-dataset").data:
    answer, trace_id = my_pipeline(item.input["question"])
    langfuse.flush()
    langfuse.api.dataset_run_items.create(request=CreateDatasetRunItemRequest(
        runName="experiment-v1",
        datasetItemId=item.id,
        traceId=trace_id,
    ))
```

### 3i. start_as_current_span() and start_as_current_generation() still exist

These methods were NOT removed in v3 (contrary to some migration guides). Both work:

```python
# These work fine in v3.14+
with langfuse.start_as_current_span(name="my-span") as span: ...
with langfuse.start_as_current_generation(name="llm", model="gpt-4") as gen: ...

# Also valid — start_as_current_observation with as_type is more flexible
# (supports "generation", "span", "agent", "tool", "chain", "retriever", etc.)
with langfuse.start_as_current_observation(name="my-span") as span: ...
with langfuse.start_as_current_observation(name="llm", as_type="generation", model="gpt-4") as gen: ...
```

---

## 4. SDK v3 Method Quick Reference (verified on v3.14.5)

| Method | Purpose |
|--------|---------|
| `langfuse.update_current_trace(...)` | Update active trace (session_id, user_id, tags, metadata, name, input, output) |
| `langfuse.update_current_span(...)` | Update active span (name, input, output, metadata, version, level, status_message) — **no** session_id/user_id/tags |
| `langfuse.update_current_generation(...)` | Update active generation (+ model, usage_details, cost_details, prompt) — requires `as_type="generation"` |
| `langfuse.start_as_current_observation(...)` | Context manager for child span/generation (flexible `as_type`) |
| `langfuse.start_as_current_span(...)` | Context manager for child span (convenience shortcut) |
| `langfuse.start_as_current_generation(...)` | Context manager for child generation (convenience shortcut) |
| `langfuse.get_current_trace_id()` | Current trace ID (None outside @observe) |
| `langfuse.get_current_observation_id()` | Current observation/span ID (None outside @observe) |
| `langfuse.create_score(...)` | Score a trace/observation by ID |
| `langfuse.score_current_trace(...)` | Score current trace (inside @observe) |
| `langfuse.score_current_span(...)` | Score current span (inside @observe) |
| `langfuse.create_trace_id(seed=...)` | Deterministic trace ID |
| `langfuse.api.prompts.create(request=...)` | Create prompt (requires `CreateTextPromptRequest` or `CreateChatPromptRequest` — see 3e) |
| `langfuse.get_prompt(name, label=...)` | Fetch prompt by name and label |
| `langfuse.api.datasets.create(request=...)` | Create dataset (requires `CreateDatasetRequest`) |
| `langfuse.api.dataset_items.create(request=...)` | Create dataset item (requires `CreateDatasetItemRequest` with camelCase params) |
| `langfuse.api.dataset_items.list(dataset_name=...)` | List dataset items (accepts direct kwargs) |
| `langfuse.api.dataset_run_items.create(request=...)` | Link trace to dataset item (requires `CreateDatasetRunItemRequest` — see 3h) |
| `langfuse.api.models.create(request=...)` | Create model definition (requires `CreateModelRequest` with camelCase params) |
| `langfuse.api.ingestion.batch(batch=[...])` | Low-level ingestion (alternative to update_current_trace) |
| `langfuse.flush()` | Force-send all buffered events |

---

## 5. Ollama + Thinking Models

If using Ollama with Qwen 3.5 or any thinking-mode model:

**Problem:** The OpenAI-compatible `/v1/chat/completions` endpoint does NOT support `think: false`. Thinking models return empty `content` because all tokens are consumed by hidden reasoning.

**Fix for SDK code:** Use the native Ollama `/api/chat` endpoint with `think: false`. See `scripts/ollama_client.py` in this project for a drop-in replacement that mirrors the OpenAI SDK response types.

**Fix for Langfuse server-side evaluators:** Set **Output token limit** to **4096+** in the evaluator template advanced settings (gear icon). This gives the model enough budget to finish thinking and produce visible output.

**LLM Connection settings for Ollama:**
```
Provider:       OpenAI
Base URL:       http://ollama:11434/v1    (Docker network name, NOT localhost)
API Key:        ollama
Default model:  qwen3.5:9b               (must be a model you've pulled)
```

---

## 6. Langfuse v3 UI Navigation

Exact sidebar labels (tutorials often get these wrong):

| Sidebar Label | What It Shows |
|---|---|
| **Tracing** | All traces (NOT "Traces") |
| **Dashboards** | Cost/latency charts (NOT "Dashboard", and NOT scores) |
| **Scores** | All scores table |
| **Prompts** | Managed prompts + Linked Generations |
| **Sessions** | Session-grouped traces (requires trace-level session_id) |
| **Users** | Per-user traces (requires trace-level user_id) |
| **LLM-as-a-Judge** | Server-side evaluator config (NOT SDK eval results) |
| **Datasets** | Datasets + experiment runs |
| **Settings > LLM Connections** | LLM provider config (NOT "LLM API Keys") |

**"fast (preview)" toggle:** The Tracing page has a toggle that switches queries from Postgres to ClickHouse. If traces appear missing, **disable this toggle first**. The ClickHouse backend may be incomplete due to missing `events_core` tables (Langfuse bug #11924). Run `bash scripts/fix_clickhouse_events_tables.sh --backfill` to fix, or just use the standard (non-fast) mode.

---

## 7. Windows-Specific Issues

**Unicode/emoji crashes:** Add this at the top of every script:
```python
import sys
sys.stdout.reconfigure(encoding="utf-8")
```

**Redis port conflict with WSL:** Remap in docker-compose.yml:
```yaml
redis:
  ports:
    - "127.0.0.1:6380:6379"  # change host port only
```

**ENCRYPTION_KEY rejection:** Generate a real key:
```bash
openssl rand -hex 32
```

---

## 8. Project Structure Pattern

Recommended layout for Langfuse-instrumented projects:

```
project/
  prompts/                   # All prompts as external files
    system_prompt.txt        # System messages
    judge_relevance.txt      # Judge rubrics
    test_cases.json          # Test data
  scripts/
    ollama_client.py         # Ollama wrapper with think:false
    prompt_loader.py         # load_prompt() and load_json()
    your_app.py              # @observe-decorated functions
  docs/
    known-issues-and-fixes.md
  .env                       # LANGFUSE_PUBLIC_KEY, SECRET_KEY, HOST
  docker-compose.yml         # Langfuse + Ollama + infra
```

Keep prompts in external files, not embedded in Python code. Register important prompts (especially judge rubrics) in Langfuse Prompt Management for versioning and tracking.
