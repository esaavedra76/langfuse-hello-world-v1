# Known Issues and Fixes: Ollama + Langfuse + Windows

Collected during the setup of a Langfuse v3 self-hosted stack with Ollama running Qwen 3.5. These issues are not specific to this project — they will affect any project using similar components.

---

## 1. Qwen 3.5 Thinking Mode Returns Empty Responses via OpenAI API

**Affected models:** Qwen 3.5 (all sizes), and any Ollama model with a built-in thinking/reasoning mode.

**Symptom:** `response.choices[0].message.content` is an empty string `""`, and `finish_reason` is `"length"` even with generous `max_tokens`.

**Root cause:** Qwen 3.5 enables a reasoning mode by default. The model spends tokens on internal chain-of-thought (stored in a separate `thinking`/`reasoning` field) before producing visible content. With typical `max_tokens` values (200-2000), the model exhausts its token budget on thinking and never produces actual output.

**How to observe:**
```python
# Native Ollama API — shows the hidden thinking field
import requests
r = requests.post("http://localhost:11434/api/generate", json={
    "model": "qwen3.5:4b",
    "prompt": "Say hello.",
    "stream": False,
    "options": {"num_predict": 100},
})
data = r.json()
print(data["response"])   # "" (empty!)
print(data["thinking"])   # "Thinking Process:\n1. Analyze..." (all tokens went here)
```

**The fix — use the native Ollama API with `think: false`:**
```python
r = requests.post("http://localhost:11434/api/chat", json={
    "model": "qwen3.5:4b",
    "messages": [{"role": "user", "content": "Say hello."}],
    "think": False,    # disables reasoning mode
    "stream": False,
    "options": {"num_predict": 200},
})
print(r.json()["message"]["content"])  # "Hello!"
```

**What does NOT work:**
- `think: false` on the OpenAI-compatible `/v1/chat/completions` endpoint — the flag is silently ignored
- `/no_think` directive in system or user message content — ignored via the OpenAI endpoint
- Custom Modelfile without `<think>` in the template — the `RENDERER qwen3.5` / `PARSER qwen3.5` directives in the base model override the template
- Simply increasing `max_tokens` — the model may use 20,000+ characters on reasoning for a simple "Hello!" response, making it impractical

**Recommended approach for SDK code:** Create a thin wrapper client that calls `/api/chat` with `think: false` instead of using the OpenAI SDK pointed at `/v1`. See `scripts/ollama_client.py` in this project for a drop-in replacement. The wrapper mirrors the OpenAI SDK response types (`response.choices[0].message.content`, `response.usage.prompt_tokens`, etc.) so existing code requires minimal changes.

**Impact on Langfuse server-side evaluators:** Langfuse's built-in LLM-as-a-Judge evaluators use the OpenAI-compatible `/v1` endpoint internally — there is no way to pass `think: false`. With the default output token limit, thinking models exhaust their budget on reasoning and return empty content.

**Fix for server-side evaluators:** When creating or editing an evaluator template, click the **gear icon** (advanced settings) and set **Output token limit** to **4096 or higher**. This gives the model enough tokens to finish its internal reasoning and produce the visible evaluation response. The thinking tokens are consumed internally but don't affect the visible output.

**Impact on LLM Connection creation:** When adding an LLM Connection in Settings > LLM Connections, Langfuse tests the connection by calling the configured model. Two common errors:

1. **`404 model 'gpt-4.1' not found`** — The default model field is pre-filled with `gpt-4.1`, which doesn't exist in Ollama. Set it to a model you've actually pulled (e.g., `qwen3.5:4b`, `qwen3.5:9b`).

2. **Connection test timeout/empty** — If using a thinking model, the connection test may time out because the model spends too long reasoning. This doesn't necessarily mean the connection is broken — save it and test with a higher output token limit in the evaluator template.

**LLM Connection settings for Ollama:**
```
Provider:       OpenAI
Base URL:       http://ollama:11434/v1    (Docker network name, NOT localhost)
API Key:        ollama                     (Ollama doesn't validate keys)
Default model:  qwen3.5:9b                (or any model from: docker exec ollama ollama list)
```

**Available Qwen 3.5 sizes in Ollama:**
| Tag | Size | Notes |
|-----|------|-------|
| `qwen3.5:4b` | 3.4 GB | Good for demos, fast on CPU |
| `qwen3.5:9b` | 6.6 GB | Better quality, recommended for evals |
| `qwen3.5:27b` | 17 GB | High quality, needs GPU with 24+ GB VRAM |

Pull with: `docker exec ollama ollama pull qwen3.5:9b`

**Field mapping (native Ollama API vs OpenAI API):**
| Native Ollama (`/api/chat`) | OpenAI (`/v1/chat/completions`) |
|---|---|
| `data["message"]["content"]` | `response.choices[0].message.content` |
| `data["prompt_eval_count"]` | `response.usage.prompt_tokens` |
| `data["eval_count"]` | `response.usage.completion_tokens` |
| `data["done_reason"]` | `response.choices[0].finish_reason` |

---

## 2. Langfuse v3 Rejects All-Zero ENCRYPTION_KEY

**Symptom:** `langfuse-web` container crashes on startup with:
```
Invalid environment variables: {
  ENCRYPTION_KEY: ['ENCRYPTION_KEY must be 256 bits, 64 string characters in hex format']
}
```

**Root cause:** Older Langfuse v3 docker-compose examples used `0000000000000000000000000000000000000000000000000000000000000000` as a placeholder. Newer versions validate that the key is a proper random value.

**Fix:** Generate a real key and use it in `docker-compose.yml`:
```bash
openssl rand -hex 32
# produces something like: 0d30a66d57d49522d8e2a2a207141862b07cd2fcb30b87b1b7877333cd75a270
```
```yaml
environment:
  ENCRYPTION_KEY: 0d30a66d57d49522d8e2a2a207141862b07cd2fcb30b87b1b7877333cd75a270
```

---

## 3. Redis Port Conflict on Windows with WSL

**Symptom:** `docker compose up` fails with:
```
Error response from daemon: ports are not available: exposing port TCP 127.0.0.1:6379 -> ...
listen tcp4 127.0.0.1:6379: bind: Only one usage of each socket address is normally permitted.
```

**Root cause:** A Redis instance (or other service) is already running inside WSL and being forwarded to `localhost:6379` via `wslrelay.exe`. Docker can't bind the same port.

**How to diagnose:**
```bash
netstat -ano | grep 6379
# Shows wslrelay.exe (or redis-server) holding the port

tasklist /FI "PID eq <pid>"
# Confirms the process
```

**Fix options:**
1. **Stop the WSL Redis:** `wsl redis-cli shutdown` or `wsl sudo service redis-server stop`
2. **Remap the Docker port** in `docker-compose.yml`:
   ```yaml
   redis:
     ports:
       - "127.0.0.1:6380:6379"   # host:6380 → container:6379
   ```
   The internal `REDIS_PORT` / `REDIS_HOST` env vars used by Langfuse services remain unchanged (`redis:6379`) because they reference the Docker-internal network.

---

## 4. Python Emoji/Unicode Crashes on Windows Console

**Symptom:** Scripts crash with:
```
UnicodeEncodeError: 'charmap' codec can't encode character '\u2753' in position 2:
character maps to <undefined>
```

**Root cause:** Windows console uses cp1252 encoding by default, which can't represent emoji characters (and many other Unicode characters).

**Fix:** Add this near the top of every script (before any `print` calls):
```python
import sys
sys.stdout.reconfigure(encoding="utf-8")
```

This is safe — if stdout already supports UTF-8 (e.g., on Linux/macOS or Windows Terminal with UTF-8 enabled), `reconfigure` is a no-op.

**Alternative:** Set the environment variable `PYTHONIOENCODING=utf-8` before running scripts, but this requires every user to configure it.

---

## 5. Langfuse Python SDK v3 API Changes

The Langfuse Python SDK v3 has breaking changes from v2. If you're following older tutorials or using code generated by an LLM trained on v2 docs, these are the most common issues:

### 5a. `update_current_trace()` exists — use it for trace-level properties

**Clarification:** `update_current_trace()` was **NOT** removed in SDK v3. It exists and is the correct way to set trace-level properties like `session_id`, `user_id`, and `tags`.

```python
@observe(name="my-function")
def my_function(session_id: str, user_id: str):
    langfuse.update_current_trace(
        session_id=session_id,
        user_id=user_id,
        tags=["my-tag"],
        metadata={"version": "1.0"},
    )
```

Note: `update_current_span()` does **not** accept `tags`, `session_id`, or `user_id` — only: `name`, `input`, `output`, `metadata`, `version`, `level`, `status_message`.

### 5b. `tags`, `session_id`, `user_id` — use `update_current_trace()`, NOT `update_current_span()`

**Symptom:** `TypeError: Langfuse.update_current_span() got an unexpected keyword argument 'tags'`

**Root cause:** These are trace-level properties. `update_current_span()` does not accept them.

**Fix:** Use `update_current_trace()` which directly supports these fields:
```python
# WRONG — update_current_span does not accept these
langfuse.update_current_span(tags=["chat"], session_id="abc", user_id="alice")

# CORRECT — use update_current_trace
@observe(name="my-function")
def my_function(session_id: str, user_id: str):
    langfuse.update_current_trace(
        session_id=session_id,
        user_id=user_id,
        tags=["chat"],
    )
```

This populates the Sessions and Users sidebar views in the Langfuse UI.

**Alternative (low-level ingestion API):** If you need to set trace fields from outside the SDK's decorator context, use the ingestion API directly. Note the import path — `langfuse.api.resources`, not `langfuse.api`:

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

### 5c. `start_as_current_span()` and `start_as_current_generation()` still exist

**Clarification:** These methods were **NOT** removed in SDK v3 (contrary to some migration guides). Both work in v3.14+:

```python
# These work fine in v3.14+
with langfuse.start_as_current_span(name="my-span") as span: ...
with langfuse.start_as_current_generation(name="llm", model="gpt-4") as gen: ...

# Also valid — start_as_current_observation with as_type is more flexible
# (supports "generation", "span", "agent", "tool", "chain", "retriever", etc.)
with langfuse.start_as_current_observation(name="my-span") as span: ...
with langfuse.start_as_current_observation(name="llm", as_type="generation", model="gpt-4") as gen: ...
```

### 5d. `api.prompts.create()` requires request wrapper objects

**Symptom:** `TypeError: PromptsClient.create() got an unexpected keyword argument 'name'`

**Root cause:** The prompts API in SDK v3 takes a single `request` parameter that must be a `CreateTextPromptRequest` or `CreateChatPromptRequest` object. It no longer accepts flat keyword arguments.

Note the import path uses `langfuse.api.resources`, not `langfuse.api`:

**Fix:**
```python
from langfuse.api.resources.prompts.types import CreateTextPromptRequest, CreateChatPromptRequest

# WRONG
langfuse.api.prompts.create(
    name="summarizer",
    prompt="Summarize: {{text}}",
    labels=["production"],
    config={"model": "gpt-4", "temperature": 0.3},
)

# CORRECT — wrap in request object
langfuse.api.prompts.create(request=CreateTextPromptRequest(
    name="summarizer",
    prompt="Summarize: {{text}}",
    labels=["production"],
    config={"model": "gpt-4", "temperature": 0.3},
))

# For chat prompts, use CreateChatPromptRequest with type="chat"
langfuse.api.prompts.create(request=CreateChatPromptRequest(
    name="qa-assistant",
    type="chat",
    prompt=[
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "{{question}}"},
    ],
    labels=["production"],
))
```

Note: Other `langfuse.api.*` endpoints (datasets, dataset_items, dataset_run_items, models) also require request wrapper objects with **camelCase** parameter names. See 5i for the dataset example and scripts `04_datasets_and_experiments.py` / `07_cost_tracking.py` for models.

### 5e. Scoring — prefer `langfuse.create_score()` or `score_current_trace()`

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

### 5f. `session_id`, `user_id`, and `tags` are trace-level properties — not settable via spans

**Symptom:** Sessions and Users views in Langfuse UI are empty, even though your code sets `session_id` and `user_id`.

**Root cause:** `session_id`, `user_id`, and `tags` are properties of the **trace**, not of individual spans or generations. The `@observe` decorator creates traces automatically but does not expose these properties. Putting them in `metadata` makes them searchable but does **not** populate the Sessions or Users views.

**Fix:** Use `update_current_trace()` which directly supports these fields:
```python
@observe(name="my-function")
def my_function(session_id: str, user_id: str):
    langfuse.update_current_trace(
        session_id=session_id,
        user_id=user_id,
        tags=["my-tag"],
    )
```

**Alternative (low-level ingestion API):** Note the import path — `langfuse.api.resources`, not `langfuse.api`:
```python
import uuid
from datetime import datetime, timezone
from langfuse.api.resources.ingestion.types import IngestionEvent_TraceCreate, TraceBody

@observe(name="my-function")
def my_function(session_id: str, user_id: str):
    trace_id = langfuse.get_current_trace_id()
    langfuse.api.ingestion.batch(batch=[
        IngestionEvent_TraceCreate(
            id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            body=TraceBody(
                id=trace_id,
                session_id=session_id,
                user_id=user_id,
                tags=["my-tag"],
            ),
        ),
    ])
    # ... rest of function
```

**Note:** The `IngestionEvent_TraceCreate` requires its own `id` (a random UUID for the event itself, not the trace) and a `timestamp` as an ISO string. The `TraceBody.id` must match the current trace ID.

### 5g. Prompt linking requires `prompt=` parameter and `as_type="generation"`

**Symptom:** "Linked Generations" in the Prompts UI is empty, even though your code fetches and uses prompts.

**Root cause:** Two things must be true for Langfuse to link a generation to a prompt:
1. The `@observe` decorator must have `as_type="generation"` — without it, a span is created and `update_current_generation()` silently does nothing
2. The `prompt` object must be passed to `update_current_generation(prompt=prompt)` — storing the prompt name/version in metadata is not enough

**Fix:**
```python
@observe(name="summarize", as_type="generation")  # must be "generation"
def summarize(text: str) -> str:
    prompt = langfuse.get_prompt("summarizer", label="production")
    compiled = prompt.compile(text=text)

    langfuse.update_current_generation(
        model=MODEL,
        input=compiled,
        prompt=prompt,  # <-- this creates the link
    )
    # ... call LLM, update output, return
```

### 5h. `get_current_trace_id()` returns `None` outside `@observe` context

**Symptom:** `trace_id` is `None` when calling `get_current_trace_id()` after a decorated function returns.

**Root cause:** The trace context is scoped to the `@observe` decorator. Once the function returns, the context is closed.

**Fix:** Capture the trace ID **inside** the decorated function and return it:
```python
@observe(name="my-pipeline")
def my_pipeline(question: str) -> tuple[str, str]:
    trace_id = langfuse.get_current_trace_id()  # valid here
    answer = do_work(question)
    return answer, trace_id  # return it for use outside

answer, trace_id = my_pipeline("What is X?")
# trace_id is valid here because we captured it inside
```

### 5i. Dataset experiment runs require explicit linking

**Symptom:** Datasets > Runs shows run names but no linked items or traces.

**Root cause:** Running your pipeline against dataset items does not automatically link the traces to the dataset. You must explicitly call `api.dataset_run_items.create()` to connect each trace to its dataset item.

**Fix:**
```python
from langfuse.api.resources.dataset_run_items.types import CreateDatasetRunItemRequest

items = langfuse.api.dataset_items.list(dataset_name="my-dataset").data

for item in items:
    answer, trace_id = my_pipeline(item.input["question"])
    langfuse.flush()  # ensure trace is persisted

    # Link the trace to the dataset item (requires wrapper with camelCase params)
    langfuse.api.dataset_run_items.create(request=CreateDatasetRunItemRequest(
        runName="experiment-v1",
        datasetItemId=item.id,
        traceId=trace_id,
    ))
```

### 5j. Available methods quick reference (verified on v3.14.5)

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
| `langfuse.api.prompts.create(request=...)` | Create prompt (requires `CreateTextPromptRequest` or `CreateChatPromptRequest` — see 5d) |
| `langfuse.get_prompt(name, label=...)` | Fetch prompt by name and label |
| `langfuse.api.datasets.create(request=...)` | Create dataset (requires `CreateDatasetRequest`) |
| `langfuse.api.dataset_items.create(request=...)` | Create dataset item (requires `CreateDatasetItemRequest` with camelCase params) |
| `langfuse.api.dataset_items.list(dataset_name=...)` | List dataset items (accepts direct kwargs) |
| `langfuse.api.dataset_run_items.create(request=...)` | Link trace to dataset item (requires `CreateDatasetRunItemRequest` — see 5i) |
| `langfuse.api.models.create(request=...)` | Create model definition (requires `CreateModelRequest` with camelCase params) |
| `langfuse.api.ingestion.batch(batch=[...])` | Low-level ingestion (alternative to update_current_trace) |
| `langfuse.flush()` | Force-send all buffered events |

---

## 6. Langfuse v3 UI Navigation Reference

The sidebar menu labels in Langfuse v3 differ from what many tutorials and older docs reference. Exact labels as of Langfuse v3 (2026):

| Sidebar Label | URL Path | Common Mistakes |
|---|---|---|
| **Home** | `/project/[id]` | |
| **Dashboards** | `/project/[id]/dashboards` | Often called "Dashboard" (singular) in tutorials |
| **Tracing** | `/project/[id]/traces` | Often called "Traces" in tutorials |
| **Sessions** | `/project/[id]/sessions` | |
| **Users** | `/project/[id]/users` | |
| **Prompts** | `/project/[id]/prompts` | |
| **Playground** | `/project/[id]/playground` | |
| **Scores** | `/project/[id]/scores` | |
| **LLM-as-a-Judge** | `/project/[id]/evals` | Often called "Evaluators" in tutorials |
| **Human Annotation** | `/project/[id]/annotation-queues` | New in v3 |
| **Datasets** | `/project/[id]/datasets` | |
| **Experiments** | `/project/[id]/experiments` | Beta feature |
| **Settings** | `/project/[id]/settings` | |

**Settings page tabs** (inside Settings sidebar item):

| Tab Label | What It Contains |
|---|---|
| **General** | Project metadata, debug info, danger zone (transfer/delete) |
| **API Keys** | Project API keys for SDK authentication |
| **LLM Connections** | LLM provider connections (OpenAI, Ollama, etc.) — often called "LLM API Keys" in tutorials |
| **Model Definitions** | Custom model pricing and tokenizer config |
| **Protected Prompt Labels** | Lock prompt labels to prevent accidental changes |
| **Scores Configs** | Score type definitions |
| **Members** | Project member management |
| **Integrations** | Blob storage, Slack, PostHog, Mixpanel |
| **Exports** | Data export configuration |
| **Batch Actions** | Batch action progress monitoring |

**LLM-as-a-Judge page** (sidebar):

| Element | Label |
|---|---|
| Page title | "LLM-as-a-Judge Evaluators" |
| Create button | "Set up evaluator" |
| Model config | "Manage Default Eval Model" |
| Setup steps | 0: Set up default model → 1: Select Evaluator → 2: Run Evaluator |

**Common UI confusion:**

| What you're looking for | Where to find it | NOT here |
|---|---|---|
| SDK-created scores (from `create_score()` or `score_current_trace()`) | **Scores** (sidebar) or **Tracing** > click trace > Scores tab | ~~Dashboards~~ (shows cost/latency, not scores by default) |
| SDK-created LLM-as-a-Judge evaluations (judge spans + scores) | **Prompts** (rubric templates) + **Tracing** (as generation spans) + **Scores** (as score entries) | ~~LLM-as-a-Judge~~ (this page is for configuring server-side evaluators, not viewing SDK results) |
| Judge rubric prompts (from SDK) | **Prompts** (sidebar) — judge-relevance, judge-conciseness, judge-factuality. Click version > Linked Generations | Not visible anywhere if prompts aren't registered in Langfuse |
| Prompt-linked generations | **Prompts** > click a prompt version > Linked Generations | Only works if `prompt=` was passed to `update_current_generation()` with `as_type="generation"` |
| Session-grouped traces | **Sessions** (sidebar) | Only works if `session_id` was set on the trace via `update_current_trace()` or ingestion API (not just in metadata) |
| Per-user traces | **Users** (sidebar) | Only works if `user_id` was set on the trace via `update_current_trace()` or ingestion API (not just in metadata) |
| Dataset experiment runs | **Datasets** > click dataset > Runs tab | Only works if `dataset_run_items.create()` was called to link traces |
| Add LLM provider for server-side evals | **Settings** > **LLM Connections** tab | ~~Settings > LLM API Keys~~ (renamed in v3) |
| Traces not showing in Tracing page | **Disable the "fast (preview)" toggle** at the top of the Tracing page (see section 7 below) | Don't assume traces aren't being ingested — check the API first |

**"fast (preview)" toggle on the Tracing page:**

The Tracing page has a **"fast (preview)"** toggle switch. When enabled, it queries ClickHouse directly for faster loading. When disabled, it queries Postgres (the standard backend). If traces appear to be missing:

1. **Turn off the "fast (preview)" toggle** — traces should appear immediately via the Postgres backend
2. If you want fast mode to work, run the backfill script: `bash scripts/fix_clickhouse_events_tables.sh --backfill`
3. The toggle state persists in your browser — if you're confused about missing traces, always check this first

**Why data differs between Fast ON and Fast OFF:**

The `events_full`/`events_core` tables (used by Fast mode and Dashboards) are **NOT** populated by the live Langfuse ingestion pipeline. The worker writes new traces/observations to the `traces` and `observations` ClickHouse tables, but NOT to `events_full`. The `events_core_mv` materialized view only fires on INSERT to `events_full`, so it never sees live data. This means:

- **Fast OFF (Postgres):** Shows all data in real-time — this is the reliable source of truth
- **Fast ON (ClickHouse `events_core`):** Only shows data from the last backfill run — any traces ingested after the backfill are invisible

**Symptoms caused by this gap:**
- Traces appear with Fast OFF but disappear with Fast ON (or vice versa if you only ran the backfill after some scripts)
- Traces without scores (if scores were ingested after the last backfill)
- Dashboard charts showing stale or incomplete data
- Session/User counts not matching between toggle states

**Workaround:** Re-run the backfill after each batch of demo scripts:
```bash
bash scripts/fix_clickhouse_events_tables.sh --backfill
```

---

## 7. ClickHouse `events_core` Table Missing — Empty Dashboard (Langfuse #11924)

**Symptom:** The **Dashboards** page in Langfuse shows no charts, or displays "Internal error. Please check error logs in your self-hosted deployment." Cost/latency/trace-count widgets are all empty even after running demo scripts that produce traces.

**Root cause:** Langfuse v3's production migrations do not create the `events_full`, `events_core`, or `events_core_mv` tables in ClickHouse. These tables are defined in Langfuse's dev setup script (`packages/shared/clickhouse/scripts/dev-tables.sh`) but are missing from the migration pipeline. The dashboard queries depend on `events_core`, so they fail silently or error out.

This is tracked as [Langfuse GitHub issue #11924](https://github.com/langfuse/langfuse/issues/11924).

**How to verify:**
```bash
# Check if the table exists
curl -s "http://localhost:8123/?user=clickhouse&password=clickhouse" \
  --data "SELECT name FROM system.tables WHERE database='default' AND name='events_core'"
# Empty response = table is missing
```

**Fix:** Run the included fix scripts, which create the missing tables and backfill data from existing `observations` and `traces` tables:

```bash
# Bash (Linux/macOS/WSL/Git Bash)
bash scripts/fix_clickhouse_events_tables.sh

# PowerShell (Windows)
.\scripts\fix_clickhouse_events_tables.ps1
```

**When to run:**
- Once after first `docker compose up -d` (creates the missing tables)
- With `--backfill` / `-Backfill` after running demo scripts to sync historical data into the events tables
- After `docker compose down -v && docker compose up -d` (volume reset deletes the tables)
- Not needed once Langfuse ships the official migration fix

**Note:** This is a Langfuse bug, not a project issue. The fix scripts are a workaround until the upstream fix lands.

---

## 8. Invalid Tokenizer Config for Custom Chat Models

**Symptom:** The `langfuse-worker` container logs repeated errors like:
```
Invalid tokenizer config for chat model cmne5fes3000knt07ajmy1kin: {"tokenizerModel":"gpt-3.5-turbo"}
```

**Root cause:** When registering a custom model definition (e.g., `qwen3.5:4b`) with `tokenizerId="openai"`, the `tokenizerConfig` must include `tokensPerMessage` and `tokensPerName` fields for chat models. Using only `{"tokenizerModel": "gpt-3.5-turbo"}` is incomplete — the worker rejects it because it cannot calculate chat-specific token overhead.

**Impact:** The worker fails to calculate token usage and costs for observations using this model. Traces still appear, but cost/usage data may be missing or zero.

**Fix:** Use a complete tokenizer config with chat-specific fields:
```python
# WRONG — missing chat token fields, causes worker errors
tokenizerConfig={"tokenizerModel": "gpt-3.5-turbo"}

# CORRECT — includes required chat token fields
tokenizerConfig={
    "tokenizerModel": "gpt-4o",
    "tokensPerMessage": 3,
    "tokensPerName": 1,
}
```

If the model already exists, delete and recreate it via the API or Langfuse UI (Settings > Model Definitions).

---

## 9. Docker GPU Passthrough for Ollama

**Symptom:** `docker exec ollama ollama ps` shows `100% CPU` even on a machine with an NVIDIA GPU.

**Fix:** Enable GPU passthrough in `docker-compose.yml`:
```yaml
ollama:
  image: ollama/ollama:latest
  deploy:
    resources:
      reservations:
        devices:
          - driver: nvidia
            count: all
            capabilities: [gpu]
```

**Prerequisites:**
- NVIDIA GPU with up-to-date drivers
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed
- Docker Desktop configured to use the NVIDIA runtime

After updating, restart the container: `docker compose up -d ollama`. Verify with:
```bash
docker exec ollama ollama ps
# PROCESSOR column should show "GPU" instead of "CPU"
```
