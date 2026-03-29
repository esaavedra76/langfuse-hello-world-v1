# 🪢 Langfuse v3 Hello World

A complete, self-contained project to explore **every major Langfuse feature** using local Docker and Ollama — no cloud accounts, no API keys, no costs.

## What's Inside

| Script | Feature Explored |
|--------|-----------------|
| `00_setup.py` | Pull Ollama model, verify connectivity |
| `01_tracing_basics.py` | `@observe` decorator, nested spans, generation tracking |
| `02_prompt_management.py` | Create/version/fetch prompts, chat prompts, config |
| `03_sessions_and_users.py` | Multi-turn sessions, user tracking |
| `04_datasets_and_experiments.py` | Golden test sets, experiment runs, comparisons |
| `05_scores_and_feedback.py` | Numeric/categorical/boolean scores, user feedback |
| `06_llm_as_judge_evals.py` | LLM-as-a-Judge on relevance, conciseness, factuality |
| `07_cost_tracking.py` | Token usage, model pricing, cost-per-user/feature |

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Your Python Scripts                       │
│   (langfuse SDK → OpenAI-compatible client → Ollama)        │
└────────────┬────────────────────────────┬───────────────────┘
             │ traces/scores              │ LLM calls
             ▼                            ▼
┌────────────────────┐          ┌──────────────────┐
│   Langfuse Web     │          │     Ollama       │
│   (port 3000)      │          │   (port 11434)   │
│   UI + API         │          │   Local LLM      │
└────────┬───────────┘          └──────────────────┘
         │
┌────────┴───────────┐
│   Langfuse Worker  │
│   (async events)   │
└────────┬───────────┘
         │
    ┌────┴────┬──────────┬──────────┐
    ▼         ▼          ▼          ▼
┌────────┐ ┌──────┐ ┌────────┐ ┌───────┐
│Postgres│ │Redis │ │Click-  │ │MinIO  │
│  :5432 │ │:6380 │ │House   │ │(S3)   │
│        │ │      │ │:8123   │ │:9090  │
└────────┘ └──────┘ └────────┘ └───────┘
```

## Prerequisites

- **Docker Desktop** (with at least **8 GB RAM** allocated, 12+ recommended)
- **Python 3.10+**
- ~5 GB disk space (Docker images + Ollama model)

## Quick Start

### 1. Start the Stack

```bash
cd langfuse-hello-world

# Start all services (Langfuse + Ollama + infra)
docker compose up -d

# Watch logs until langfuse-web says "Ready" (~2-3 minutes)
docker compose logs -f langfuse-web
```

### 2. Install Python Dependencies

```bash
# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

pip install -r requirements.txt
pip install python-dotenv
```

### 3. Run Setup (Pull Model + Verify)

```bash
python scripts/00_setup.py
```

This pulls the `qwen3.5:4b` model into Ollama and verifies both Langfuse and Ollama are ready.

### 4. Run the Demos

```bash
python scripts/01_tracing_basics.py
python scripts/02_prompt_management.py
python scripts/03_sessions_and_users.py
python scripts/04_datasets_and_experiments.py
python scripts/05_scores_and_feedback.py
python scripts/06_llm_as_judge_evals.py
python scripts/07_cost_tracking.py
```

### 5. Explore the UI

Open **http://localhost:3000** in your browser.

- **Email**: `admin@example.com`
- **Password**: `admin123`

## What to Look For in the UI

### After Demo 01 (Tracing)
Navigate to **Traces**. You'll see 3 traces, each with nested spans:
- `qa-pipeline` (root span)
  - `retrieve-context` (child span)
  - `generate-answer` (generation — shows model, tokens, I/O)

### After Demo 02 (Prompts)
Navigate to **Prompts**. You'll see:
- `summarizer` with 2 versions (v1=production, v2=staging)
- `qa-assistant` as a chat prompt
- Click a version to see the template, variables, and config

### After Demo 03 (Sessions)
Navigate to **Sessions**. You'll see:
- Two conversation sessions with threaded traces
- Navigate to **Users** to see alice and bob

### After Demo 04 (Datasets)
Navigate to **Datasets**. You'll see:
- `qa-golden-set` with 5 test items
- Each item has input, expected output, and linked experiment runs

### After Demo 05 (Scores)
Navigate to **Traces** and click any trace. The **Scores** tab shows:
- `user-feedback` (numeric: 0 or 1)
- `quality-label` (categorical: good/poor/excellent/fair)
- `response-length` (numeric: 0-1)
The **Dashboard** aggregates these.

### After Demo 06 (LLM-as-a-Judge)
Navigate to **Traces** tagged `demo-llm-judge`. Each trace has:
- The original generation span
- Nested judge evaluation spans (one per dimension)
- Scores for relevance, conciseness, and (where applicable) factuality

### After Demo 07 (Cost Tracking)
Navigate to **Dashboard**. You'll see:
- Cost and token usage over time
- Filter by user or tag to compare costs
- Each trace in the list shows token count and estimated cost

## Setting Up UI-Based LLM-as-a-Judge Evaluators

The SDK approach (Demo 06) gives you full control. To use the built-in evaluator UI:

1. **Add Ollama as an LLM Provider**:
   - Go to **Settings** → **LLM API Keys**
   - Click **Add**
   - Provider: `OpenAI`
   - Base URL: `http://ollama:11434/v1` (use the Docker network name)
   - API Key: `ollama` (Ollama doesn't validate keys)
   - Save

2. **Create an Evaluator**:
   - Go to **Evaluators** → **Create**
   - Select **LLM-as-a-Judge**
   - Choose your template (or create a custom one)
   - Select the Ollama model you added
   - Configure which traces to evaluate (filter by tags, etc.)
   - Save — Langfuse will run evaluations asynchronously via the Worker

## Choosing a Different Model

Edit `.env` to change the model:

```env
# Default
OLLAMA_MODEL=qwen3.5:4b

# Smaller/faster (good for demos)
OLLAMA_MODEL=qwen2.5:0.5b

# Larger/better quality
OLLAMA_MODEL=llama3.2:3b
OLLAMA_MODEL=mistral:7b

# With GPU support (uncomment GPU section in docker-compose.yml)
OLLAMA_MODEL=llama3.1:8b
```

Then re-run `python scripts/00_setup.py` to pull the new model.

## Cleanup

```bash
# Stop everything (preserve data)
docker compose down

# Stop and delete all data
docker compose down -v

# Remove the Ollama model cache too
docker volume rm langfuse-hello-world_ollama_data
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `langfuse-web` not starting | Wait 2-3 min; ClickHouse and Postgres need to initialize first |
| Ollama model download slow | Use a smaller model like `qwen2.5:0.5b` in `.env` |
| "Connection refused" errors | Ensure all containers are healthy: `docker compose ps` |
| Out of memory | Increase Docker Desktop RAM to 12+ GB |
| Traces not appearing | Scripts call `langfuse.flush()`; wait a few seconds for async processing |
| Port conflicts | Edit `docker-compose.yml` port mappings if 3000, 11434, etc. are in use |

## References

- [Langfuse Docs](https://langfuse.com/docs)
- [Langfuse Self-Hosting Guide](https://langfuse.com/self-hosting)
- [Langfuse Python SDK v3](https://langfuse.com/docs/observability/sdk/overview)
- [Ollama Models](https://ollama.com/library)
- [Langfuse GitHub](https://github.com/langfuse/langfuse)
