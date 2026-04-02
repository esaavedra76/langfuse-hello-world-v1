---
name: langfuse-setup
description: Guide for implementing Langfuse observability using the Python SDK v4 with Ollama or any OpenAI-compatible LLM. Covers tracing, prompt management, sessions, scores, LLM-as-a-Judge, cost tracking, and all known SDK v4 pitfalls. Use when adding Langfuse to a project, debugging Langfuse integration issues, or setting up LLM observability.
allowed-tools: Read, Grep, Glob, Bash(pip *, python *, docker *), WebFetch(domain:langfuse.com)
---

# Langfuse v4 SDK Implementation Guide

Use this skill when implementing Langfuse observability in a new project. This guide is based on real implementation experience and covers all known pitfalls with the Langfuse Python SDK v4.

For the full known-issues reference, read: `docs/known-issues-and-fixes.md`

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

### 3e. start_as_current_span() and start_as_current_generation() are removed

```python
# WRONG — removed in v4
with langfuse.start_as_current_span(name="my-span") as span: ...
with langfuse.start_as_current_generation(name="llm", model="gpt-4") as gen: ...

# CORRECT — use start_as_current_observation
with langfuse.start_as_current_observation(name="my-span") as span: ...
with langfuse.start_as_current_observation(name="llm", as_type="generation", model="gpt-4") as gen: ...
```

### 3f. get_current_trace_id() returns None outside @observe

Capture it inside the decorated function:

```python
@observe(name="my-pipeline")
def my_pipeline(q: str) -> tuple[str, str]:
    trace_id = langfuse.get_current_trace_id()  # valid here
    answer = do_work(q)
    return answer, trace_id  # return for use outside
```

### 3g. Self-hosted v3 server: avoid v2-only endpoints

SDK v4's `api.observations` and `api.metrics` point to v2 endpoints not available on self-hosted v3. Use `api.legacy.observations_v1` and `api.legacy.metrics_v1` instead. The demo scripts don't use these, so no action needed.

---

## 4. SDK v4 Method Quick Reference (verified on v4.0.6)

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

## 5. Ollama + Thinking Models

If using Ollama with Gemma 4, Qwen 3.5, or any thinking-mode model:

**Problem:** The OpenAI-compatible `/v1/chat/completions` endpoint does NOT support `think: false`. Thinking models return empty `content` because all tokens are consumed by hidden reasoning.

**Fix for SDK code:** The project's `scripts/ollama_client.py` uses the native `/api/chat` endpoint. Thinking is controlled via the `OLLAMA_THINK` env var:

```env
OLLAMA_THINK=false    # default — thinking off, fast and predictable
OLLAMA_THINK=true     # thinking on — better reasoning, needs higher max_tokens
```

Per-call override: `client.create(..., think=True)`. Response includes `message.thinking` (reasoning text) and `usage.thinking_tokens`.

**Fix for Langfuse server-side evaluators:** Set **Output token limit** to **4096+** in the evaluator template advanced settings (gear icon). This gives the model enough budget to finish thinking and produce visible output.

**Default model:** `gemma4:e2b` (7.2 GB, Apache 2.0, multimodal). For LLM-as-a-Judge, use `gemma4:26b` (18 GB MoE, 256K context, near-31B quality at 4B-class speed).

**LLM Connection settings for Ollama:**
```
Provider:       OpenAI
Base URL:       http://ollama:11434/v1    (Docker network name, NOT localhost)
API Key:        ollama
Default model:  gemma4:e2b               (or gemma4:26b for judge — must be pulled first)
```

---

## 6. Langfuse UI Navigation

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
    ollama_client.py         # Ollama wrapper with think:false + OLLAMA_THINK
    prompt_loader.py         # load_prompt() — reads from file or Langfuse
    upload_prompts.py        # Upload prompts to Langfuse Prompt Management
    your_app.py              # @observe-decorated functions
  docs/
    known-issues-and-fixes.md
  .env                       # LANGFUSE_PUBLIC_KEY, SECRET_KEY, HOST
  docker-compose.yml         # Langfuse + Ollama + infra
```

Keep prompts in external files, not embedded in Python code. For production, upload them to Langfuse Prompt Management:

```bash
python scripts/upload_prompts.py          # upload all to Langfuse with "production" label
python scripts/upload_prompts.py --list   # check which are uploaded
```

Then set `PROMPT_SOURCE=langfuse` in `.env`. The `load_prompt()` function automatically switches to fetching from Langfuse (with file fallback). This enables versioning, A/B testing, and editing prompts from the Langfuse UI without code changes.

---

## 9. Agentic Architecture Labs

The project includes 7 hands-on labs implementing agentic patterns with Langfuse monitoring. Each lab has 3 implementations (Pydantic AI, LangGraph, smolagents).

**Lab scripts:** `labs/` directory  
**Shared utilities:** `labs/_lab_common.py`  
**Full guide:** `docs/labs-guide.md`

### Key patterns used in labs:

- `@observe` for trace hierarchy
- `propagate_attributes(tags=[...])` for framework/pattern tagging
- `traced_llm_call()` for LangGraph nodes (avoids langchain-openai dependency)
- `score_trace()` for per-pattern quality scoring
- `get_pydantic_model()` / `get_smolagents_model()` for framework-specific model config
- Prompts in `prompts/labNN_*.txt` loaded via `load_prompt()`

### Framework model setup:

```python
# Pydantic AI — uses OllamaProvider
from labs._lab_common import get_pydantic_model, pydantic_model_settings
model = get_pydantic_model()
agent = Agent(model, system_prompt=load_prompt("lab01_extract_issues.txt"))
result = agent.run_sync("query", model_settings=pydantic_model_settings())

# LangGraph — uses existing llm_client via traced_llm_call
from labs._lab_common import traced_llm_call
content = traced_llm_call([{"role": "system", "content": "..."}, {"role": "user", "content": "..."}])

# smolagents — uses OpenAIServerModel
from labs._lab_common import get_smolagents_model
model = get_smolagents_model()
agent = ToolCallingAgent(tools=[...], model=model)
```

### Known framework issues:

- **Pydantic AI + Ollama:** Uses OpenAI endpoint (no `think: false`). Set `max_tokens=2048+` via `pydantic_model_settings()`.
- **LangGraph:** No `langchain-openai` dependency — uses `llm_client.py` via `traced_llm_call()`.
- **smolagents:** Requires `Args:` sections in `@tool` docstrings or agent creation fails with `TypeError`.
