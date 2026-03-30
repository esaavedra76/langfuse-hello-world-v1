---
name: langfuse-setup
description: Guide for implementing Langfuse v4 observability in a new project using the Python SDK with Ollama or any OpenAI-compatible LLM. Covers tracing, prompt management, sessions, scores, LLM-as-a-Judge, cost tracking, and all known SDK v4 pitfalls. Use when adding Langfuse to a project, debugging Langfuse integration issues, or setting up LLM observability.
allowed-tools: Read, Grep, Glob, Bash(pip *, python *, docker *), WebFetch(domain:langfuse.com)
---

# Langfuse v4 Implementation Guide

Use this skill when implementing Langfuse observability in a new project. This guide is based on real implementation experience and covers all known pitfalls with the Langfuse Python SDK v4.

For the full known-issues reference, read: `docs/known-issues-and-fixes.md`

---

## 1. Installation & Setup

```bash
pip install langfuse python-dotenv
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

## 3. Known SDK v4 Pitfalls (MUST READ)

### 3a. update_current_span() does NOT accept tags, session_id, or user_id

```python
# WRONG — will raise TypeError
langfuse.update_current_span(tags=["demo"], session_id="abc", user_id="alice")

# CORRECT — use propagate_attributes() for trace-level attributes
from langfuse import propagate_attributes
with propagate_attributes(session_id="abc", user_id="alice", tags=["demo"]):
    langfuse.update_current_span(metadata={"feature": "search"})
```

### 3b. session_id, user_id, and tags — use propagate_attributes()

`propagate_attributes()` is a context manager that sets trace-level attributes on ALL spans created within its scope:

```python
from langfuse import observe, propagate_attributes

@observe(name="my-function")
def my_function(session_id: str, user_id: str):
    with propagate_attributes(
        session_id=session_id,
        user_id=user_id,
        tags=["my-tag"],
    ):
        do_work()  # all child spans inherit these attributes
```

This populates the Sessions and Users sidebar views in the Langfuse UI.

**Important:** Call `propagate_attributes()` as early as possible. Only the active span and spans created after entering the context will have the attributes.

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

### 3e. Prompt creation uses langfuse.create_prompt() with direct kwargs

The `langfuse.api` sub-client is no longer available in v4. Use top-level methods:

```python
# WRONG (v3 pattern — broken in v4)
from langfuse.api.prompts.types import CreateTextPromptRequest
langfuse.api.prompts.create(request=CreateTextPromptRequest(...))

# CORRECT (v4)
langfuse.create_prompt(
    name="my-prompt",
    prompt="Summarize: {{text}}",
    labels=["production"],
    config={"model": "gpt-4", "temperature": 0.3},
)

# For chat prompts:
langfuse.create_prompt(
    name="qa-assistant",
    type="chat",
    prompt=[
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "{{question}}"},
    ],
    labels=["production"],
)
```

### 3f. Scoring — use langfuse.create_score() or score_current_trace()

```python
# Score by trace ID
langfuse.create_score(trace_id=tid, name="quality", value=0.9, data_type="NUMERIC")

# Inside @observe — score current trace (auto-resolves trace ID)
langfuse.score_current_trace(name="quality", value=0.9, data_type="NUMERIC")

# Score current span
langfuse.score_current_span(name="quality", value=0.9, data_type="NUMERIC")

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

### 3h. Dataset experiments use langfuse.run_experiment()

```python
dataset = langfuse.get_dataset("my-dataset")

def task(*, item, **kwargs):
    return my_pipeline(item.input["question"])

def evaluator(*, output, expected_output, **kwargs):
    return {"name": "score", "value": compute(output, expected_output), "data_type": "NUMERIC"}

langfuse.run_experiment(name="exp-v1", data=dataset.items, task=task, evaluators=[evaluator])
```

### 3i. start_as_current_observation() replaces start_as_current_span/generation

```python
# Use start_as_current_observation with as_type for flexibility
with langfuse.start_as_current_observation(name="my-span") as span:
    span.update(output=result)

with langfuse.start_as_current_observation(name="llm", as_type="generation", model="gpt-4") as gen:
    gen.update(input=messages, output=response)
```

---

## 4. SDK v4 Method Quick Reference (verified on v4.0.1)

| Method | Purpose |
|--------|---------|
| `propagate_attributes(...)` | Context manager: set session_id, user_id, tags, metadata on all child spans |
| `langfuse.update_current_span(...)` | Update active span (name, input, output, metadata, version, level, status_message) |
| `langfuse.update_current_generation(...)` | Update active generation (+ model, usage_details, cost_details, prompt) — requires `as_type="generation"` |
| `langfuse.start_as_current_observation(...)` | Context manager for child span/generation (flexible `as_type`) |
| `langfuse.start_observation(...)` | Create span without setting as current context |
| `langfuse.get_current_trace_id()` | Current trace ID (None outside @observe) |
| `langfuse.get_current_observation_id()` | Current observation/span ID (None outside @observe) |
| `langfuse.set_current_trace_io(...)` | Set trace-level input and/or output |
| `langfuse.create_score(...)` | Score a trace/observation by ID |
| `langfuse.score_current_trace(...)` | Score current trace (inside @observe) |
| `langfuse.score_current_span(...)` | Score current span (inside @observe) |
| `langfuse.create_trace_id(seed=...)` | Deterministic trace ID |
| `langfuse.create_prompt(...)` | Create prompt (text or chat, direct kwargs) |
| `langfuse.update_prompt(...)` | Update prompt labels |
| `langfuse.get_prompt(name, label=...)` | Fetch prompt by name and label |
| `langfuse.create_dataset(...)` | Create a dataset |
| `langfuse.create_dataset_item(...)` | Add item to a dataset |
| `langfuse.get_dataset(name)` | Fetch dataset with items |
| `langfuse.run_experiment(...)` | Run task on dataset items with evaluators |
| `langfuse.create_event(...)` | Create an event observation |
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
