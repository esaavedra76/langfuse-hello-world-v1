# Known Issues and Fixes: Ollama + Langfuse + Windows

> This troubleshooting log includes historical framework APIs and earlier Ollama deployments. Use [current setup](model-provider.md), [versions](framework-upgrade.md) and [the walkthrough](first-steps.md) for the running workshop.

Collected during the setup of Langfuse server v3.163.0 and Python SDK v4 with Ollama running Gemma 4. Sections 5–7 describe that historical stack. For the current SDK and the supported database migration, see the [framework upgrade guide](framework-upgrade.md).

---

## 1. Thinking Mode Returns Empty Responses via OpenAI API

**Affected models:** Gemma 4 (all sizes), Qwen 3.5 (all sizes), and any Ollama model with a built-in thinking/reasoning mode.

**Symptom:** `response.choices[0].message.content` is an empty string `""`, and `finish_reason` is `"length"` even with generous `max_tokens`.

**Root cause:** Gemma 4, Qwen 3.5, and similar reasoning models enable a thinking mode by default. The model spends tokens on internal chain-of-thought (stored in a separate `thinking`/`reasoning` field) before producing visible content. With typical `max_tokens` values (200-2000), the model exhausts its token budget on thinking and never produces actual output.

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
    "model": "gemma4:e2b",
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

**Recommended approach for SDK code:** The project's `scripts/ollama_client.py` uses the native `/api/chat` endpoint and controls thinking via the `OLLAMA_THINK` environment variable:

```env
# .env — thinking is OFF by default (fast, predictable)
OLLAMA_THINK=false

# Set to true for better reasoning on complex tasks (needs higher max_tokens)
OLLAMA_THINK=true
```

Per-call override is also supported:
```python
from ollama_client import OllamaClient
client = OllamaClient()

# Thinking off (default)
response = client.create(model="gemma4:e2b", messages=[...])

# Thinking on for this call only
response = client.create(model="gemma4:e2b", messages=[...], think=True)
print(response.choices[0].message.thinking)  # reasoning text
print(response.usage.thinking_tokens)         # tokens used for reasoning
```

The `OllamaClient` mirrors OpenAI SDK response types (`response.choices[0].message.content`, `response.usage.prompt_tokens`, etc.) with additional fields: `message.thinking` (reasoning text) and `usage.thinking_tokens` (reasoning token count).

**Impact on Langfuse server-side evaluators:** Langfuse's built-in LLM-as-a-Judge evaluators use the OpenAI-compatible `/v1` endpoint internally — there is no way to pass `think: false`. With the default output token limit, thinking models exhaust their budget on reasoning and return empty content.

**Fix for server-side evaluators:** When creating or editing an evaluator template, click the **gear icon** (advanced settings) and set **Output token limit** to **4096 or higher**. This gives the model enough tokens to finish its internal reasoning and produce the visible evaluation response. The thinking tokens are consumed internally but don't affect the visible output.

**Impact on LLM Connection creation:** When adding an LLM Connection in Settings > LLM Connections, Langfuse tests the connection by calling the configured model. Two common errors:

1. **`404 model 'gpt-4.1' not found`** — The default model field is pre-filled with `gpt-4.1`, which doesn't exist in Ollama. Set it to a model you've actually pulled (e.g., `gemma4:e2b`, `gemma4:26b`).

2. **Connection test timeout/empty** — If using a thinking model, the connection test may time out because the model spends too long reasoning. This doesn't necessarily mean the connection is broken — save it and test with a higher output token limit in the evaluator template.

**LLM Connection settings for Ollama:**
```
Provider:       OpenAI
Base URL:       http://ollama:11434/v1    (Docker network name, NOT localhost)
API Key:        ollama                     (Ollama doesn't validate keys)
Default model:  gemma4:e2b                (or gemma4:26b for judge — any model from: docker exec ollama ollama list)
```

**Available Gemma 4 sizes in Ollama (recommended upgrade):**
| Tag | Size | Notes |
|-----|------|-------|
| `gemma4:e2b` | 7.2 GB | Edge model, effective 2B params, 128K context |
| `gemma4:e4b` | 9.6 GB | Edge model, effective 4B params, 128K context |
| `gemma4:26b` | 18 GB | MoE (3.8B active), 256K context — **recommended** |
| `gemma4:31b` | 20 GB | Dense, highest quality, 256K context, needs GPU with 24+ GB VRAM |

**Available Qwen 3.5 sizes in Ollama (current default):**
| Tag | Size | Notes |
|-----|------|-------|
| `qwen3.5:4b` | 3.4 GB | Good for demos, fast on CPU |
| `qwen3.5:9b` | 6.6 GB | Better quality, recommended for evals |
| `qwen3.5:27b` | 17 GB | High quality, needs GPU with 24+ GB VRAM |

Pull with: `docker exec ollama ollama pull gemma4:26b` or `docker exec ollama ollama pull qwen3.5:4b`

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

## 5. Langfuse Python SDK v4 API Changes

These notes apply to the earlier workshop version with Python SDK v4 and a self-hosted Langfuse server v3.163.0. For current experiment and API examples, see the [Python v4 to v5 migration guide](https://langfuse.com/docs/observability/sdk/upgrade-path/python-v4-to-v5).

### 5a. `update_current_trace()` is removed — use `propagate_attributes()`

**Symptom:** `AttributeError: 'Langfuse' object has no attribute 'update_current_trace'`

**Root cause:** SDK v4 replaced `update_current_trace()` with `propagate_attributes()`, a context manager that sets `session_id`, `user_id`, `tags`, and `metadata` on all observations created within its scope.

**Fix:** Wrap the call site (not the function body) with `propagate_attributes()`:
```python
from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()

@observe(as_type="generation", name="chat-turn")
def chat_turn(messages: list[dict]) -> str:
    langfuse.update_current_generation(model=MODEL, input=messages)
    # ... LLM call ...
    return answer

# At the call site, wrap with propagate_attributes
with propagate_attributes(session_id="session-abc", user_id="alice", tags=["chat"]):
    result = chat_turn(messages)
```

This populates the Sessions and Users sidebar views in the Langfuse UI.

### 5b. `langfuse.api.*` attribute is removed — use high-level methods or `LangfuseAPI`

**Symptom:** `AttributeError: 'Langfuse' object has no attribute 'api'`

**Root cause:** SDK v4 removed the `.api` attribute from the high-level `Langfuse` client. Most operations now have direct high-level methods. For low-level REST operations, use the `LangfuseAPI` client directly.

**Fix — high-level methods (preferred):**
```python
# Prompts — v3: langfuse.api.prompts.create(request=CreateTextPromptRequest(...))
langfuse.create_prompt(name="summarizer", prompt="...", labels=["production"], config={...})
langfuse.create_prompt(name="qa", type="chat", prompt=[...], labels=["production"], config={...})

# Datasets — v3: langfuse.api.datasets.create(request=CreateDatasetRequest(...))
langfuse.create_dataset(name="my-dataset", description="...")

# Dataset items — v3: langfuse.api.dataset_items.create(request=CreateDatasetItemRequest(...))
langfuse.create_dataset_item(dataset_name="my-dataset", input={...}, expected_output="...")

# List dataset items — v3: langfuse.api.dataset_items.list(dataset_name=...).data
dataset = langfuse.get_dataset("my-dataset")
items = dataset.items
```

**Fix — low-level `LangfuseAPI` (for operations without high-level methods):**
```python
import os
from langfuse.api import LangfuseAPI

rest_api = LangfuseAPI(
    base_url=os.getenv("LANGFUSE_HOST", "http://localhost:3000"),
    username=os.getenv("LANGFUSE_PUBLIC_KEY", ""),
    password=os.getenv("LANGFUSE_SECRET_KEY", ""),
)

# Models — no high-level method
rest_api.models.create(model_name="my-model", match_pattern="my-model", unit="TOKENS", ...)

# Dataset run items — no high-level method
rest_api.dataset_run_items.create(run_name="exp-v1", dataset_item_id=item.id, trace_id=trace_id)
```

Note: `LangfuseAPI` methods use **snake_case** keyword arguments directly (no request wrapper objects).

### 5c. Request wrapper types are no longer needed for high-level methods

**Context:** SDK v3 required `CreateTextPromptRequest`, `CreateDatasetRequest`, etc. from `langfuse.api.resources.*.types`. SDK v4 high-level methods accept keyword arguments directly:

```python
# v3 (no longer works — langfuse.api removed)
from langfuse.api.resources.prompts.types import CreateTextPromptRequest
langfuse.api.prompts.create(request=CreateTextPromptRequest(name="x", prompt="...", labels=["production"]))

# v4 (use high-level method)
langfuse.create_prompt(name="x", prompt="...", labels=["production"])
```

The types still exist in `langfuse.api` (e.g., `from langfuse.api import CreateTextPromptRequest`) but are only needed for `LangfuseAPI` operations, not for the high-level `Langfuse` client.

### 5d. `start_as_current_span()` and `start_as_current_generation()` are removed

**Symptom:** `AttributeError: 'Langfuse' object has no attribute 'start_as_current_span'`

**Root cause:** SDK v4 consolidated these into `start_as_current_observation()` with an `as_type` parameter.

**Fix:**
```python
# v3 (removed)
with langfuse.start_as_current_span(name="my-span") as span: ...
with langfuse.start_as_current_generation(name="llm", model="gpt-4") as gen: ...

# v4 (use start_as_current_observation)
with langfuse.start_as_current_observation(name="my-span") as span: ...
with langfuse.start_as_current_observation(name="llm", as_type="generation", model="gpt-4") as gen: ...
```

### 5e. Scoring — use `langfuse.create_score()` or `score_current_trace()`

```python
# Score by trace ID
langfuse.create_score(trace_id=tid, name="quality", value=0.9, data_type="NUMERIC")

# Inside @observe — auto-resolves current trace
langfuse.score_current_trace(name="quality", value=0.9, data_type="NUMERIC")

# Score current span
langfuse.score_current_span(name="quality", value=0.9, data_type="NUMERIC")

# Categorical scores — use value= (not string_value=)
langfuse.create_score(trace_id=tid, name="label", value="good", data_type="CATEGORICAL")
```

### 5f. Prompt linking requires `prompt=` parameter and `as_type="generation"`

**Symptom:** "Linked Generations" in the Prompts UI is empty.

**Root cause:** Two conditions must be true:
1. `@observe` must have `as_type="generation"` — without it, `update_current_generation()` silently does nothing
2. The prompt object must be passed as `prompt=prompt` to `update_current_generation()`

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

### 5g. `get_current_trace_id()` returns `None` outside `@observe` context

Capture the trace ID **inside** the decorated function and return it:
```python
@observe(name="my-pipeline")
def my_pipeline(question: str) -> tuple[str, str]:
    trace_id = langfuse.get_current_trace_id()  # valid here
    answer = do_work(question)
    return answer, trace_id

answer, trace_id = my_pipeline("What is X?")
```

### 5h. Dataset experiments — `run_experiment()` or manual linking

SDK v4 provides `dataset.run_experiment()` for the common pattern. For manual linking, use `LangfuseAPI`:

```python
# Option 1: run_experiment (preferred in v4)
dataset = langfuse.get_dataset("my-dataset")

def task(*, item, **kwargs):
    return my_pipeline(item.input["question"])

def evaluator(*, output, expected_output=None, **kwargs):
    return {"name": "score", "value": compute_score(output, expected_output)}

result = dataset.run_experiment(name="exp-v1", task=task, evaluators=[evaluator])

# Option 2: manual linking via LangfuseAPI
from langfuse.api import LangfuseAPI
rest_api = LangfuseAPI(base_url=..., username=..., password=...)

dataset = langfuse.get_dataset("my-dataset")
for item in dataset.items:
    answer, trace_id = my_pipeline(item.input["question"])
    langfuse.flush()
    rest_api.dataset_run_items.create(
        run_name="exp-v1", dataset_item_id=item.id, trace_id=trace_id,
    )
```

### 5i. Self-hosted v3 server: avoid v2-only API endpoints

SDK v4 remaps `api.observations` and `api.metrics` to v2 endpoints that are **not available** on self-hosted v3 servers. Use the legacy namespace instead:

```python
from langfuse.api import LangfuseAPI
api = LangfuseAPI(...)

# WRONG on self-hosted v3
api.observations.get(...)
api.metrics.daily(...)

# CORRECT — use legacy v1 endpoints
api.legacy.observations_v1.get(...)
api.legacy.metrics_v1.daily(...)
```

Note: The demo scripts in this project do not use these endpoints, so no action is needed.

### 5j. Available methods quick reference (verified on SDK v4.0.6)

| Method | Purpose |
|--------|---------|
| `propagate_attributes(session_id=, user_id=, tags=, metadata=)` | Context manager to set trace-level attributes (replaces `update_current_trace`) |
| `langfuse.update_current_span(...)` | Update active span (name, input, output, metadata) — **no** session_id/user_id/tags |
| `langfuse.update_current_generation(...)` | Update active generation (+ model, usage_details, cost_details, prompt) — requires `as_type="generation"` |
| `langfuse.start_as_current_observation(...)` | Context manager for child span/generation (flexible `as_type`) |
| `langfuse.start_observation(...)` | Create a child observation (non-context-manager) |
| `langfuse.get_current_trace_id()` | Current trace ID (None outside @observe) |
| `langfuse.get_current_observation_id()` | Current observation/span ID (None outside @observe) |
| `langfuse.create_score(...)` | Score a trace/observation by ID |
| `langfuse.score_current_trace(...)` | Score current trace (inside @observe) |
| `langfuse.score_current_span(...)` | Score current span (inside @observe) |
| `langfuse.create_trace_id(seed=...)` | Deterministic trace ID |
| `langfuse.create_prompt(name=, prompt=, labels=, config=)` | Create prompt (text or chat via `type=` param) |
| `langfuse.get_prompt(name, label=...)` | Fetch prompt by name and label |
| `langfuse.create_dataset(name=, description=)` | Create dataset |
| `langfuse.create_dataset_item(dataset_name=, input=, expected_output=)` | Create dataset item |
| `langfuse.get_dataset(name)` | Fetch dataset with all items (`.items` attribute) |
| `langfuse.run_experiment(name=, data=, task=, evaluators=)` | Run experiment against dataset items |
| `langfuse.set_current_trace_io(input=, output=)` | Set trace I/O (replaces that part of `update_current_trace`) |
| `langfuse.set_current_trace_as_public()` | Make current trace public |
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
| Session-grouped traces | **Sessions** (sidebar) | Only works if `session_id` was set on the trace via `propagate_attributes()` (not just in metadata) |
| Per-user traces | **Users** (sidebar) | Only works if `user_id` was set on the trace via `propagate_attributes()` (not just in metadata) |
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

---

## 10. Agentic Framework Labs — Known Issues

### 10a. Pydantic AI + Ollama Thinking Mode

When using Pydantic AI with OllamaProvider, it uses the OpenAI-compatible `/v1/chat/completions` endpoint which does NOT support `think: false`. The lab scripts use `pydantic_model_settings(max_tokens=2048)` to give the model enough token budget to finish thinking and produce content. If you get empty responses, increase `max_tokens` further.

### 10b. LangGraph — No langchain-openai Dependency

The LangGraph lab scripts do NOT use langchain model wrappers (`ChatOpenAI`, etc.) — they use the project's existing `llm_client.py` via `traced_llm_call()` for all LLM calls. This avoids adding `langchain-openai` as a dependency. If you want to use `ChatOpenAI`, install it separately: `uv add langchain-openai`.

### 10c. smolagents Tool Docstring Format

smolagents requires tool functions decorated with `@tool` to have docstrings that follow a specific format with `Args:` sections. Missing or malformed docstrings cause `TypeError` at agent creation time.

Example of correct format:
```python
@tool
def my_tool(query: str) -> str:
    """Search for information about a topic.

    Args:
        query: The search query string.
    """
    return "result"
```

### 10d. smolagents + Ollama — Max Tokens

smolagents uses the OpenAI-compatible endpoint. For thinking models (Qwen 3.5, Gemma 4), the agent may produce incomplete or empty tool calls. This is the same thinking-mode issue as section 1. The lab scripts work with `max_steps=6-12` but quality depends on the model's ability to follow tool-calling instructions.

### 10e. LangGraph Fan-Out Execution Order

LangGraph's fan-out pattern (multiple edges from START) executes nodes sequentially by default in the synchronous `invoke()` mode, not truly in parallel. For true parallelism, use `ainvoke()` with async nodes. The lab scripts demonstrate the structural pattern; actual parallelism requires async execution.

### 10f. Prompt Source: File vs. Langfuse

All scripts use `load_prompt()` from `scripts/prompt_loader.py`. By default, prompts load from `prompts/*.txt` files. To use Langfuse Prompt Management instead:

1. Upload prompts: `python scripts/upload_prompts.py`
2. Set `PROMPT_SOURCE=langfuse` in `.env`

If a prompt is not found in Langfuse, `load_prompt()` falls back to the file automatically. Prompt names in Langfuse match filenames without the `.txt` extension (e.g., `lab01_extract_issues`).

**Common issue:** If you get `404 Prompt not found` errors after setting `PROMPT_SOURCE=langfuse`, run `python scripts/upload_prompts.py --list` to check which prompts are missing, then re-upload with `python scripts/upload_prompts.py`.
