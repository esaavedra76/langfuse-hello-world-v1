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

## 5. Langfuse Python SDK v4 API Changes

The Langfuse Python SDK v4 (released March 2026) is a major rewrite based on OpenTelemetry. It introduces breaking changes from v3 and v2. If you're following older tutorials or using code generated by an LLM trained on v2/v3 docs, these are the most common issues:

### 5a. `update_current_trace()` removed — use `propagate_attributes()`

**Symptom:** `AttributeError: 'Langfuse' object has no attribute 'update_current_trace'`

**Root cause:** In v4, trace-level attributes (session_id, user_id, tags) are propagated to all spans via the `propagate_attributes()` context manager instead of being set on a trace object.

**Fix:**
```python
from langfuse import observe, propagate_attributes

# v2/v3 (broken in v4)
langfuse.update_current_trace(session_id="abc", user_id="alice", tags=["demo"])

# v4 (fixed) — use propagate_attributes context manager
@observe(name="my-function")
def my_function(session_id: str, user_id: str):
    with propagate_attributes(session_id=session_id, user_id=user_id, tags=["demo"]):
        do_work()  # all spans created here inherit these attributes
```

`propagate_attributes()` accepts: `user_id`, `session_id`, `metadata`, `version`, `tags`, `trace_name`.

### 5b. `tags`, `session_id`, `user_id` not supported on `update_current_span()`

**Symptom:** `TypeError: Langfuse.update_current_span() got an unexpected keyword argument 'tags'`

**Fix:** Use `propagate_attributes()` for trace-level attributes. `update_current_span()` only accepts: `name`, `input`, `output`, `metadata`, `version`, `level`, `status_message`.

```python
from langfuse import observe, propagate_attributes

@observe(name="my-function")
def my_function():
    # Set trace-level attributes
    with propagate_attributes(session_id="abc", user_id="alice", tags=["chat"]):
        # Set span-level metadata
        langfuse.update_current_span(metadata={"feature": "search"})
        do_work()
```

### 5c. `start_as_current_span()` and `start_as_current_generation()` removed

**Symptom:** `AttributeError: 'Langfuse' object has no attribute 'start_as_current_span'`

**Fix:** Use `start_as_current_observation()` with the `as_type` parameter:
```python
# v2/v3 (broken in v4)
with langfuse.start_as_current_span(name="my-span") as span:
    ...
with langfuse.start_as_current_generation(name="llm-call", model="gpt-4") as gen:
    ...

# v4 (fixed)
with langfuse.start_as_current_observation(name="my-span") as span:
    ...
with langfuse.start_as_current_observation(name="llm-call", as_type="generation", model="gpt-4") as gen:
    ...
```

### 5d. `langfuse.api.*` removed — use top-level methods

**Symptom:** `AttributeError: 'Langfuse' object has no attribute 'api'`

**Root cause:** The `langfuse.api` sub-client is no longer exposed on the main client. All common operations are now top-level methods.

**Fix for prompt creation:**
```python
# v3 (broken in v4)
from langfuse.api.prompts.types import CreateTextPromptRequest
langfuse.api.prompts.create(request=CreateTextPromptRequest(
    name="summarizer", prompt="Summarize: {{text}}", labels=["production"],
))

# v4 (fixed) — direct kwargs on top-level method
langfuse.create_prompt(
    name="summarizer",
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

**Fix for dataset creation:**
```python
# v3 (broken in v4)
langfuse.api.datasets.create(name="my-dataset", description="...")
langfuse.api.dataset_items.create(dataset_name="my-dataset", input=..., expected_output=...)

# v4 (fixed) — top-level methods
langfuse.create_dataset(name="my-dataset", description="...")
langfuse.create_dataset_item(dataset_name="my-dataset", input=..., expected_output=...)
```

### 5e. Score creation — use `langfuse.create_score()`

Scores use top-level methods. `langfuse.api.score` no longer exists.

```python
# Score by trace ID
langfuse.create_score(trace_id=tid, name="quality", value=0.9, data_type="NUMERIC")

# Inside @observe — score the current trace or span
langfuse.score_current_trace(name="quality", value=0.9, data_type="NUMERIC")
langfuse.score_current_span(name="quality", value=0.9, data_type="NUMERIC")

# Categorical scores use value= (not string_value=)
langfuse.create_score(trace_id=tid, name="label", value="good", data_type="CATEGORICAL")
```

### 5f. Session/user tracking — use `propagate_attributes()`, not ingestion API

**Symptom:** Sessions and Users views in Langfuse UI are empty.

**Root cause:** `session_id`, `user_id`, and `tags` must be propagated to spans. In v4, `propagate_attributes()` replaces the ingestion API for this purpose.

**Fix:**
```python
from langfuse import observe, propagate_attributes

@observe(name="chat-turn")
def chat_turn(messages, session_id, user_id):
    with propagate_attributes(session_id=session_id, user_id=user_id, tags=["chat"]):
        # All spans created here will have session_id and user_id
        return call_llm(messages)
```

**Important:** Call `propagate_attributes()` as early as possible. Only the active span and spans created after entering the context will have the attributes. Pre-existing spans are NOT retroactively updated.

### 5g. Prompt linking requires `prompt=` parameter and `as_type="generation"`

**Symptom:** "Linked Generations" in the Prompts UI is empty.

Two conditions must be true:
1. `@observe` must have `as_type="generation"`
2. The prompt object must be passed to `update_current_generation(prompt=prompt)`

```python
@observe(name="summarize", as_type="generation")
def summarize(text: str) -> str:
    prompt = langfuse.get_prompt("summarizer", label="production")
    compiled = prompt.compile(text=text)
    langfuse.update_current_generation(model=MODEL, input=compiled, prompt=prompt)
    # ... call LLM, update output, return
```

### 5h. `get_current_trace_id()` returns `None` outside `@observe` context

Capture the trace ID **inside** the decorated function:
```python
@observe(name="my-pipeline")
def my_pipeline(question: str) -> tuple[str, str]:
    trace_id = langfuse.get_current_trace_id()  # valid here
    answer = do_work(question)
    return answer, trace_id
```

### 5i. Dataset experiments — use `langfuse.run_experiment()`

**v3 pattern (manual linking, broken in v4):**
```python
items = langfuse.api.dataset_items.list(dataset_name="my-dataset").data
for item in items:
    answer, trace_id = my_pipeline(item.input["question"])
    langfuse.api.dataset_run_items.create(run_name="exp-v1", dataset_item_id=item.id, trace_id=trace_id)
```

**v4 pattern (automatic linking via run_experiment):**
```python
dataset = langfuse.get_dataset("my-dataset")

def task(*, item, **kwargs):
    return my_pipeline(item.input["question"])

def evaluator(*, output, expected_output, **kwargs):
    return {"name": "quality", "value": compute_score(output, expected_output), "data_type": "NUMERIC"}

result = langfuse.run_experiment(
    name="exp-v1",
    data=dataset.items,
    task=task,
    evaluators=[evaluator],
)
```

`run_experiment()` automatically traces all executions, links traces to dataset items, and runs evaluators.

### 5j. `set_current_trace_io()` for trace-level input/output

New in v4 — set the trace-level input and output (different from span I/O):
```python
@observe(name="my-pipeline")
def my_pipeline(question: str) -> str:
    langfuse.set_current_trace_io(input=question)
    answer = do_work(question)
    langfuse.set_current_trace_io(output=answer)
    return answer
```

### 5k. Available methods quick reference (SDK v4)

| Method | Purpose |
|--------|---------|
| `propagate_attributes(...)` | Context manager to set session_id, user_id, tags, metadata on all child spans |
| `langfuse.update_current_span(...)` | Update the active span (name, input, output, metadata, version, level, status_message) |
| `langfuse.update_current_generation(...)` | Update the active generation (+ model, model_parameters, usage_details, cost_details, prompt) |
| `langfuse.start_as_current_observation(...)` | Context manager to create a child span/generation |
| `langfuse.start_observation(...)` | Create a span without setting it as current context |
| `langfuse.get_current_trace_id()` | Get the current trace ID (None outside @observe) |
| `langfuse.get_current_observation_id()` | Get the current observation/span ID (None outside @observe) |
| `langfuse.set_current_trace_io(...)` | Set trace-level input and/or output |
| `langfuse.create_score(...)` | Score a trace/observation by ID |
| `langfuse.score_current_trace(...)` | Score current trace (inside @observe) |
| `langfuse.score_current_span(...)` | Score current span (inside @observe) |
| `langfuse.create_trace_id(seed=...)` | Create a deterministic trace ID |
| `langfuse.create_prompt(...)` | Create a prompt (text or chat, direct kwargs) |
| `langfuse.update_prompt(...)` | Update prompt labels |
| `langfuse.get_prompt(name, label=...)` | Fetch a prompt by name and label |
| `langfuse.create_dataset(...)` | Create a dataset |
| `langfuse.create_dataset_item(...)` | Add an item to a dataset |
| `langfuse.get_dataset(name)` | Fetch a dataset with its items |
| `langfuse.run_experiment(...)` | Run a task on dataset items with evaluators |
| `langfuse.create_event(...)` | Create an event observation |
| `langfuse.flush()` | Force-send all pending events |

---

## 6. Langfuse UI Navigation Reference

The sidebar menu labels in Langfuse differ from what many tutorials and older docs reference. Exact labels as of Langfuse v3/v4 (2026):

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
| Session-grouped traces | **Sessions** (sidebar) | Only works if `session_id` was set via `propagate_attributes()` (not just in metadata) |
| Per-user traces | **Users** (sidebar) | Only works if `user_id` was set via `propagate_attributes()` (not just in metadata) |
| Dataset experiment runs | **Datasets** > click dataset > Runs tab | Only works if `run_experiment()` was used or traces were manually linked |
| Add LLM provider for server-side evals | **Settings** > **LLM Connections** tab | ~~Settings > LLM API Keys~~ (renamed in v3) |

---

## 7. Docker GPU Passthrough for Ollama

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
