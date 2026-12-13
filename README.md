# Langfuse Hello World

[**Start here with one support ticket**](docs/first-steps.md). Follow an agent through a decision, a failed lookup and human review. Then trace the same run in Langfuse and explore 12 demos and 15 labs.

```console
python labs/first_agent.py
python labs/first_agent.py --fail-once --budget 3
```

The first exercise needs only Python. The workshop can run locally with Docker and Ollama. The [local installer](scripts/install_langfuse.py) generates the project keys on first use.

> **Stack** — Langfuse server 4.97.0 (self-hosted), Python SDK 5.3.0, and Ollama. See the [upgrade guide](docs/framework-upgrade.md) for the full version matrix and instructions for existing v3 deployments.

---

## Why LLM Observability Matters

Building with LLMs is fundamentally different from traditional software. LLM outputs are non-deterministic, expensive to run, and hard to debug. You can't write a unit test that says "assert LLM response == expected" because the same prompt can produce different outputs every time.

**Observability** solves this by giving you visibility into what your LLM application is actually doing:

| Problem | How Observability Helps |
|---------|------------------------|
| "Why did the model give a bad answer?" | **Tracing** shows the full execution path — what context was retrieved, what prompt was sent, what the model returned |
| "Which prompt version works better?" | **Prompt Management** lets you version, A/B test, and swap prompts without redeploying code |
| "Is this model worth the cost?" | **Cost Tracking** breaks down token usage and spend per user, feature, or model |
| "How do I measure quality at scale?" | **Scores & Evals** let you attach human feedback, programmatic checks, or LLM-as-a-Judge evaluations to every trace |
| "Did my last change make things better or worse?" | **Datasets & Experiments** let you run your pipeline against golden test sets and compare results across runs |

Langfuse is an open-source platform that provides all of this. This project teaches you each feature through runnable demos.

---

## What You'll Learn

This project is structured as a progressive tutorial. Each script builds on concepts from the previous one:

<p align="center">
  <img src="docs/images/readme-demo-flow.svg" alt="Learning path — 12 progressive demos" />
</p>

| # | Script | What It Teaches | Why It Matters |
|---|--------|----------------|----------------|
| 0 | `00_setup.py` | Pull the Ollama model, verify connectivity | Ensures your local stack is healthy before you start |
| 1 | `01_tracing_basics.py` | `@observe` decorator, nested spans, generation tracking | **Tracing is the foundation** — without it, you're flying blind. Every other feature builds on traces |
| 2 | `02_prompt_management.py` | Create/version/fetch prompts, chat prompts, config | Prompts are your "source code" for LLM behavior. Managing them outside your codebase lets you iterate without redeploying |
| 3 | `03_sessions_and_users.py` | Multi-turn sessions, user tracking | Real apps have conversations, not single requests. Sessions let you debug entire user journeys |
| 4 | `04_datasets_and_experiments.py` | Golden test sets, experiment runs, comparisons | You need repeatable benchmarks to know if changes improve or degrade quality |
| 5 | `05_scores_and_feedback.py` | Numeric/categorical/boolean scores, user feedback | Scores are how you quantify quality — from thumbs-up/down to detailed rubrics |
| 6 | `06_llm_as_judge_evals.py` | LLM-as-a-Judge on relevance, conciseness, factuality | Human evaluation doesn't scale. Using an LLM to judge other LLM outputs lets you evaluate thousands of traces automatically |
| 7 | `07_cost_tracking.py` | Token usage, model pricing, cost-per-user/feature | LLM calls cost money. Knowing where your budget goes lets you optimize (shorter prompts, smaller models, caching) |
| 8 | `08_online_evals.py` | Async LLM-as-a-Judge on production traces | Evaluating quality in production — sample traces, run judge evaluations, post scores back to Langfuse |
| 9 | `09_guardrail_evals.py` | PII, toxicity, hallucination, prompt injection detection | Review recorded traces for issues and decide where live checks would help |
| 10 | `10_synthetic_probes.py` | End-to-end user journey validation | Synthetic probes verify your full stack (A2A lifecycle, MCP reachability) is healthy |
| 11 | `11_provider_monitor.py` | Multi-provider LLM health comparison | Compare availability and latency across all configured LLM providers |

---

## Architecture

<p align="center">
  <img src="docs/images/readme-architecture.svg" alt="Langfuse Hello World architecture" />
</p>

Postgres stores config and user data. ClickHouse handles trace, observation, and score analytics. Redis powers queues and caching. MinIO provides S3-compatible blob storage for media and exports. The worker handles background processing. The stack also includes Prometheus, Grafana, Loki, Alloy, Blackbox Exporter, and Alertmanager. The dashboard at port 8080 links to all services.

---

## Prerequisites

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/) for the model labs
- Docker Desktop or Docker Engine with Compose and Linux containers for local services
- Disk space for Docker images, database volumes and your Ollama model. See the [Langfuse sizing guide](https://langfuse.com/self-hosting/deployment/docker-compose#sizes).
- The Compose Ollama service requests NVIDIA GPU access. The [first steps](docs/first-steps.md) include a host Ollama option.

---

## Quick Start

### 1. Start the Stack

For a fresh local installation, start Docker and run these commands from the repository root. If you have a shared instance, follow [the shared server instructions](docs/first-steps.md#2-see-those-decisions-in-langfuse) instead.

```console
python scripts/install_langfuse.py --check
python scripts/install_langfuse.py
```

This starts only Langfuse and its data services. Keep the generated `.env` private. Existing files retain their credentials. To send a trace without a model and check that it arrived, run `uv run --locked labs/first_agent.py --verify --fail-once`.

For an existing Langfuse v3 deployment, complete the [migration prerequisites](docs/framework-upgrade.md#existing-langfuse-v3-volumes) before starting the v4 containers.

```bash
# Add the model server for demos 00-09
docker compose up -d ollama

# Optional full workshop including MCP, A2A, monitoring and visual editors
docker compose up -d --build
```

**Updating Ollama:**

```bash
# Check current version
docker exec ollama ollama --version

# Pull latest image and restart (model data persists)
docker compose pull ollama && docker compose up -d ollama    # Bash
docker compose pull ollama; docker compose up -d ollama      # PowerShell
```

### 2. Install Python Dependencies

```bash
uv sync --locked
```

This installs the Pydantic AI, LangGraph, and smolagents labs in `.venv`. Add the `google-adk` extra to run the Google ADK variants, and add `aws` for the Bedrock demo.

```bash
uv sync --locked --extra google-adk
uv sync --locked --extra aws
```

If you don't have `uv`, see the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

### 3. Run Setup (Pull Model + Verify)

```bash
uv run scripts/00_setup.py
```

This pulls the `gemma4:e2b` model (or whichever `LLM_MODEL` is set in `.env`) into Ollama and verifies both Langfuse and Ollama are ready.

### 4. Run the Demos (in order)

```bash
uv run scripts/01_tracing_basics.py
uv run scripts/02_prompt_management.py
uv run scripts/03_sessions_and_users.py
uv run scripts/04_datasets_and_experiments.py
uv run scripts/05_scores_and_feedback.py
uv run scripts/06_llm_as_judge_evals.py
uv run scripts/07_cost_tracking.py

# Demos 08-09 need recorded traces. Demo 10 needs both MCP servers and A2A.
# Demo 11 can contact all configured providers, including paid accounts.
uv run scripts/08_online_evals.py       # Async LLM-as-a-Judge on production traces
uv run scripts/09_guardrail_evals.py    # Safety guardrail evaluations
uv run scripts/10_synthetic_probes.py   # End-to-end stack health probes
uv run scripts/11_provider_monitor.py   # Multi-provider LLM health check
```

### 4b. (Optional) Upload Prompts to Langfuse

All scripts load prompts from `prompts/*.txt` by default. To manage them in the Langfuse UI instead:

```bash
uv run scripts/upload_prompts.py          # upload all prompts with "production" label
```

Then set `PROMPT_SOURCE=langfuse` in `.env`. See [Prompt Management: Choosing a Strategy](#prompt-management-choosing-a-strategy) for details.

### 5. Explore the UI

Open the services in your browser:

| Service | URL | Credentials |
|---------|-----|-------------|
| **Langfuse** | [http://localhost:3000](http://localhost:3000) | `LANGFUSE_INIT_USER_EMAIL` and `LANGFUSE_INIT_USER_PASSWORD` in `.env` |
| **Stack Dashboard** | [http://localhost:8080](http://localhost:8080) | No auth |
| **Grafana** | [http://localhost:3002](http://localhost:3002) | `admin` / `langfuse` |
| **Prometheus** | [http://localhost:9099](http://localhost:9099) | No auth |
| **A2A Server** | [http://localhost:8003/docs](http://localhost:8003/docs) | No auth |

---

## Deep Dive: What to Look For in the UI

### Demo 01 — Tracing Basics

**Navigate to: Tracing** (sidebar)

This is the most important demo. Tracing is the backbone of LLM observability — every other feature (scores, evals, cost tracking) attaches to traces.

You'll see 3 traces, each with nested spans:

<p align="center">
  <img src="docs/images/readme-trace-example.svg" alt="Trace structure example from Demo 01" />
</p>

**What to notice:**
- Click a trace to see the **waterfall view** — this shows timing and hierarchy, just like browser DevTools for network requests
- Click the `generate-answer` generation to see the exact **input prompt** and **output completion** — this is how you debug "why did the model say that?"
- Check the **metadata** panel — it shows custom data you attached (pipeline version, provider)
- Look at **token counts** on the generation — this is where cost visibility starts

**Key concept:** The `@observe` decorator automatically creates spans. Nesting decorated functions creates parent-child relationships. You get a full execution trace without manual instrumentation.

---

### Demo 02 — Prompt Management

**Navigate to: Prompts** (sidebar)

In production, prompts change far more often than code. Prompt management lets product teams, prompt engineers, and developers iterate on prompts independently.

You'll see:
- **`summarizer`** with 2 versions — v1 is labeled `production`, v2 is `staging`
- **`qa-assistant`** as a chat prompt (system + user message template)

**What to notice:**
- Each version has a **label** (`production`, `staging`, `latest`) — your code fetches by label, not version number, so you can promote a new version without changing code
- The **config** field stores model parameters (temperature, max_tokens) alongside the prompt — keeping prompt + config together prevents drift
- Click **Linked Generations** on a prompt version to see which traces used it — this is how you track "which prompt version produced this output?"

**Key concept:** Prompts are versioned and labeled. Your code says `get_prompt("summarizer", label="production")`. To roll out a new prompt, you create a new version and move the `production` label — zero code changes.

---

### Demo 03 — Sessions & Users

**Navigate to: Sessions** (sidebar), then **Users** (sidebar)

Single-request tracing is useful, but real applications have multi-turn conversations. Sessions group related traces together.

You'll see:
- **Two conversation sessions** — each with multiple back-and-forth traces threaded together
- **Users tab** shows `alice` and `bob` with their respective trace histories

**What to notice:**
- Click a session to see the full conversation flow — traces are ordered chronologically
- The **Users** view aggregates all traces by user — useful for investigating "user X reported a problem, what happened?"
- Session + User tracking enables per-user analytics: response times, error rates, costs

**Key concept:** `session_id` groups traces into conversations. `user_id` enables per-user debugging and analytics. Both are set via `propagate_attributes()` which wraps the call site so all child observations inherit them.

---

### Demo 04 — Datasets & Experiments

**Navigate to: Datasets** (sidebar)

How do you know if a prompt change actually improves quality? You need a benchmark. Datasets are curated sets of inputs with expected outputs — your "golden test set."

You'll see:
- **`qa-golden-set`** with 5 test items
- Each item has an **input** (question), **expected output** (reference answer), and linked **experiment runs**
- The SDK experiment runner records the answer and its word-overlap score for each item in the low- and high-temperature runs.

**What to notice:**
- Click an item to see its **linked runs** — each run captures what your pipeline produced for that input
- Compare runs side-by-side: did changing the prompt or model improve the answer?
- This is the foundation for **regression testing** your LLM app — run experiments before and after changes

**Key concept:** Datasets + Experiments give you repeatable evaluation. Instead of manually checking outputs, you run your pipeline against a fixed set of inputs and compare results systematically.

---

### Demo 05 — Scores & Feedback

**Navigate to: Tracing** (sidebar), click any trace, then check the **Scores** tab

Scores are how you attach quality signals to traces. They come from three sources: user feedback (thumbs up/down), programmatic checks (response length, format validation), and human review.

You'll see scores of different types:
- **`user-feedback`** — numeric (0 or 1), simulating thumbs up/down
- **`quality-label`** — categorical (good / poor / excellent / fair)
- **`response-length`** — numeric (0-1), a programmatic quality heuristic

**What to notice:**
- Go to **Scores** (sidebar) to see all scores in a table — this is the primary view for browsing scores
- In **Tracing** (sidebar), click any `scored-pipeline` trace, then the **Scores** tab to see scores attached to that specific trace
- In **Tracing**, you can also filter by score name/value to find problematic outputs (e.g., all traces where `user-feedback = 0`)
- Note: the **Dashboards** page shows aggregated metrics (cost, latency, trace count) but does not display score charts by default — use **Scores** (sidebar) for score-specific views

**Key concept:** Scores turn qualitative judgments ("this answer is bad") into quantitative data you can track, alert on, and optimize against.

---

### Demo 06 — LLM-as-a-Judge Evaluations

**Navigate to: Tracing** (sidebar), look for traces with metadata tag `demo-llm-judge`

Human evaluation doesn't scale. If you have 10,000 traces per day, you can't manually review them all. LLM-as-a-Judge uses a (typically stronger) LLM to evaluate outputs across dimensions like relevance, conciseness, and factuality.

Each trace has:
- The **original generation** span (the answer your app produced)
- **Nested judge generation spans** (one per evaluation dimension), each linked to its rubric prompt
- **Scores** for relevance, conciseness, and (where applicable) factuality — at both trace and span level

**What to notice:**
- Go to **Prompts** (sidebar) — you'll see `judge-relevance`, `judge-conciseness`, and `judge-factuality` rubric prompts. Click a version > **Linked Generations** to see which traces were evaluated with that rubric. This is the production pattern: store judge rubrics in Langfuse so you can version, inspect, and iterate on them.
- In **Tracing** (sidebar), click a `generate-and-evaluate` trace to see the nested spans: the original generation + judge evaluations. Each `judge-evaluation` span is a generation linked to its rubric prompt.
- Go to **Scores** (sidebar) to see all judge scores in a table — compare across traces to find which questions your pipeline handles well vs. poorly
- Click any `judge-evaluation` span > **Scores** tab to see the score + reasoning for that specific evaluation

**Important:** The **LLM-as-a-Judge** sidebar page is for configuring Langfuse's *built-in server-side evaluators* — it does **not** show results from SDK-based evaluations like this demo. SDK evaluation results appear in **Prompts** (rubric templates), **Tracing** (as generation spans), and **Scores** (as score entries). To set up server-side evaluators, see the "Setting Up UI-Based LLM-as-a-Judge Evaluators" section below.

**Key concept:** LLM-as-a-Judge automates quality evaluation. You define rubrics (criteria + scoring guidelines), store them as versioned prompts in Langfuse, and the judge LLM evaluates every output. This scales to thousands of evaluations per day, and you can track exactly which rubric version produced which scores.

---

### Demo 07 — Cost Tracking

**Navigate to: Dashboards** (sidebar)

LLM API calls have real costs. Without tracking, you won't know which features, users, or prompts are consuming your budget until you get the bill.

You'll see:
- **Cost and token usage over time** — charts on the dashboard
- Per-trace cost breakdowns (input tokens, output tokens, estimated cost)
- Filtering by user or metadata tags to compare costs across features

**What to notice:**
- Each generation shows **input tokens** and **output tokens** separately — input tokens are often the bigger cost driver (long system prompts, RAG context)
- The **model definition** (created in the script) maps token counts to dollar amounts
- Filter by user to answer: "Which users are costing us the most?" Filter by tag to answer: "Which feature is the most expensive?"

**Key concept:** Cost tracking turns "we spent $X on OpenAI this month" into "feature A costs $Y per request for user segment Z." This drives optimization decisions: shorter prompts, caching, model downsizing.

---

## Setting Up UI-Based LLM-as-a-Judge Evaluators

Demo 06 uses the SDK to run judge evaluations in your Python code. Langfuse also has built-in server-side evaluators that run automatically via the Worker — no code needed. Here's how to set them up:

1. **Pull a model for evaluations** (if not already available):
   ```bash
   docker exec ollama ollama pull gemma4:31b
   ```
   You can use any Ollama model. Larger models give better judge quality — Gemma 4 26b or 31b are recommended. Check available models with `docker exec ollama ollama list`.

2. **Add Ollama as an LLM Connection**:
   - Go to **Settings** (sidebar) > **LLM Connections** tab
   - Click **Add new LLM connection**
   - Provider: `OpenAI`
   - Base URL: `http://ollama:11434/v1` (use the Docker network name, not localhost — Langfuse runs inside Docker and can't reach `localhost`)
   - API Key: `ollama` (Ollama doesn't validate keys)
   - **Default model**: set this to a model you have pulled (e.g., `gemma4:e2b` or `gemma4:26b`). Langfuse tests the connection by calling this model — if left as the default (`gpt-4.1`), you'll get a `404 model 'gpt-4.1' not found` error
   - Save

3. **Set the Default Eval Model**:
   - Go to **LLM-as-a-Judge** (sidebar)
   - Click **Manage Default Eval Model**
   - Select the Ollama connection you just added

4. **Create an Evaluator**:
   - On the same **LLM-as-a-Judge** page, click **Set up evaluator**
   - Step 0: Confirm the default model is set
   - Step 1: Select an evaluator template (or create a custom one)
   - Step 2: In the template settings, click the **gear icon** (advanced settings) and set **Output token limit** to **4096 or higher** (see note below)
   - Configure which traces to evaluate (filter by tags, etc.)
   - Save — Langfuse will run evaluations asynchronously via the Worker

**Important — Output token limit for thinking models:** Langfuse's server-side evaluators use the OpenAI-compatible `/v1` endpoint, which does NOT support disabling thinking mode. Models like Gemma 4 and Qwen 3.5 spend tokens on internal reasoning before producing visible content. With the default output token limit, the model may exhaust its budget on thinking and return empty results. Setting **Output token limit** to **4096+** gives the model enough budget to finish reasoning and produce the actual evaluation. This applies to any thinking-mode model (Gemma 4, Qwen 3.5, etc.).

---

## Configuring Model Costs

Langfuse tracks costs per trace, user, and feature — but it needs to know how much each model costs per token. Popular models (OpenAI, Anthropic, Google) have **built-in pricing** that works automatically. For custom, self-hosted, or new models you need to register pricing yourself.

### Option A: Via the UI

1. Go to **Settings** (sidebar) > **Models** tab
2. Click **+ Add model definition**
3. Fill in:

| Field | Description | Example |
|-------|-------------|---------|
| **Model name** | Display name | `gemini-3.1-flash-lite-preview` |
| **Match pattern** | Regex matched against the `model` parameter in traces | `gemini-3\.1-flash-lite.*` |
| **Unit** | Pricing unit | `TOKENS` |
| **Input price** | Cost per input token | `0.0000001` ($0.10 / 1M tokens) |
| **Output price** | Cost per output token | `0.0000004` ($0.40 / 1M tokens) |
| **Tokenizer** | How Langfuse counts tokens when usage isn't reported | `openai` (with `tokenizerModel: gpt-4o`) |

The **match pattern** is the key — it's a regex that Langfuse applies to the `model` field on every generation. A single definition can match multiple model variants (e.g., `claude-3-sonnet.*` matches all dated versions).

### Option B: Via the API (in code)

Demo 07 (`scripts/07_cost_tracking.py`) shows the programmatic approach using the Langfuse REST API:

```python
from langfuse import get_client

langfuse = get_client()

langfuse.api.models.create(
    model_name="gemini-3.1-flash-lite-preview",
    match_pattern=r"gemini-3\.1-flash-lite.*",
    unit="TOKENS",
    input_price=0.0000001,    # per token
    output_price=0.0000004,   # per token
    tokenizer_id="openai",
    tokenizer_config={
        "tokenizerModel": "gpt-4o",
        "tokensPerMessage": 3,
        "tokensPerName": 1,
    },
)
```

### Verifying Cost Tracking

After registering pricing and running a traced generation:
- **Tracing** (sidebar) > click a trace > generation span shows token counts + estimated cost
- **Dashboards** (sidebar) > cost charts show spend over time
- **Users** (sidebar) > per-user cost breakdown

---

## Choosing a Different Model

Edit `LLM_MODEL` in `.env`. The `.env` file includes a full catalog of model options per provider — just uncomment the one you want:

```env
LLM_PROVIDER=ollama
LLM_MODEL=gemma4:e2b            # <-- change this line

# Gemma 4 (Apache 2.0, multimodal, released April 2026):
# LLM_MODEL=gemma4:e2b          # 7.2 GB — edge, 2.3B effective, 128K ctx (DEFAULT)
# LLM_MODEL=gemma4:e4b          # 9.6 GB — edge, 4.5B effective, 128K ctx
# LLM_MODEL=gemma4:26b          # 18 GB  — MoE 3.8B active, 256K ctx, BEST FOR LLM-AS-A-JUDGE
# LLM_MODEL=gemma4:31b          # 20 GB  — dense, highest quality, 256K ctx
# LLM_MODEL=qwen3.5:4b          # 3.4 GB — previous default, smallest thinking model
```

For Ollama models, re-run `python scripts/00_setup.py` to pull the new model. See `.env.example` for the full list across all 4 providers (Ollama, Azure, Gemini, Bedrock).

**LLM-as-a-Judge recommendation:** Use `gemma4:26b` (18 GB) — it runs at MoE speed (only 3.8B active params) but benchmarks within 1-3% of the full 31B dense model on reasoning tasks. Its 256K context window and strong reasoning scores (GPQA Diamond 82.3%, MMLU Pro 82.6%) make it ideal for evaluation tasks.

---

## Switching Between Ollama and Cloud Providers

All scripts (demos 01-07 and labs 01-14) auto-detect the LLM provider from two env vars in `.env`. Zero code changes needed.

```env
# Two variables control everything:
LLM_PROVIDER=ollama              # ollama | azure | gcp | aws
LLM_MODEL=gemma4:e2b            # model name for the active provider
```

Examples per provider:

```env
# ── Ollama (default — works out of the box) ──
LLM_PROVIDER=ollama
LLM_MODEL=gemma4:e2b            # or gemma4:26b (judge), gemma4:e4b, gemma4:31b

# ── Azure OpenAI ──
LLM_PROVIDER=azure
LLM_MODEL=gpt-4o
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
AZURE_OPENAI_API_KEY=<your-key>
AZURE_OPENAI_API_VERSION=2025-04-01-preview

# ── Google Gemini ──
LLM_PROVIDER=gcp
LLM_MODEL=gemini-2.5-flash
GEMINI_API_KEY=<your-key>

# ── AWS Bedrock ──
LLM_PROVIDER=aws
LLM_MODEL=anthropic.claude-sonnet-4-5-20250929-v1:0
AWS_REGION=us-east-1
# + AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (or use aws configure)
```

For cloud providers, install the optional dependencies first:

```bash
uv sync --extra azure   # Azure OpenAI
uv sync --extra gcp     # Google Gemini
uv sync --extra aws     # AWS Bedrock
```

**How it works:** `LLM_PROVIDER` drives everything — the unified `llm_client.py` factory selects the right client, and the lab shared module (`_lab_common.py`) configures all 4 frameworks (Pydantic AI, LangGraph, smolagents, Google ADK) for the active provider automatically. See the [Cloud Provider Guides](#cloud-provider-guides) for detailed setup per provider.

---

## Prompt Management: Choosing a Strategy

Prompts change far more often than code. Choosing where to store and manage them is an early architectural decision that affects iteration speed, team collaboration, and deployment workflows.

### Strategy Comparison

| Strategy | Best For | Pros | Cons |
|----------|----------|------|------|
| **Files in git** (this project's default) | Development, learning, small teams, prompts tightly coupled to code | Versioned with code; PR review on changes; works offline; no extra infra | Requires redeploy to change; no A/B testing; no runtime usage tracking; non-engineers can't easily edit |
| **Langfuse Prompt Management** (supported) | Production, teams with prompt engineers, rapid iteration, A/B testing | Edit without deploy; labels for environments; linked generations; non-engineers can iterate via UI | Requires Langfuse running; prompts can drift from code if not synced |
| **Database (custom)** | Multi-tenant apps, per-customer prompts, platforms with their own admin UIs | Full programmatic control; custom metadata; per-tenant customization | Build your own versioning/UI/rollback; no built-in observability linkage |
| **Hybrid: git + Langfuse** (recommended for teams) | Teams that want code review on prompt changes but production flexibility | PR review as source of truth + Langfuse for serving and UI editing; CI/CD can auto-upload on merge | Two systems to keep in sync |

**Guidance:**
- **Learning / solo development** — files in git. Simple, zero overhead, prompts evolve with the code that uses them.
- **Team with prompt engineers or product people editing prompts** — Langfuse (or hybrid). They can iterate in the UI without touching code or waiting for deploys.
- **Multi-tenant SaaS where each customer has different prompts** — database. You need per-tenant storage with programmatic access, which a prompt management UI doesn't cover.
- **Production team that values code review** — hybrid. Prompts live in git (reviewed via PRs), and CI/CD uploads them to Langfuse on merge. Runtime serves from Langfuse with labels, but git remains the source of truth.

### This Project: File vs. Langfuse

This project supports two modes out of the box, controlled by one env var:

| `PROMPT_SOURCE` | Behavior |
|-----------------|----------|
| `file` (default) | Reads from `prompts/*.txt` — no Langfuse needed |
| `langfuse` | Fetches by name + label from Langfuse Prompt Management, falls back to file |

### Step 1: Upload prompts to Langfuse

```bash
# Upload all 67 lab prompts + 16 demo prompts with "production" label
python scripts/upload_prompts.py

# Preview without uploading
python scripts/upload_prompts.py --dry-run

# Upload only lab01 prompts
python scripts/upload_prompts.py --prefix lab01

# Upload with a different label (e.g., for A/B testing)
python scripts/upload_prompts.py --label staging

# Check which prompts are in Langfuse
python scripts/upload_prompts.py --list
```

### Step 2: Switch scripts to use Langfuse prompts

```env
# .env — change from "file" to "langfuse"
PROMPT_SOURCE=langfuse
```

That's it. All scripts (demos + labs) automatically fetch prompts from Langfuse instead of disk. If a prompt isn't found in Langfuse, it falls back to the file.

### Step 3: Edit prompts in the Langfuse UI

Open **Prompts** (sidebar) in Langfuse. Edit any prompt, create a new version, and move the `production` label to it. Scripts pick up the change on next run — zero code changes, zero redeploys.

Prompt names in Langfuse match filenames without extension: `lab01_extract_issues.txt` → `lab01_extract_issues`.

---

## Cleanup

```bash
# Stop everything (preserve data)
docker compose down

# Stop and delete all data
docker compose down -v

# Remove the Ollama model cache too
docker volume rm langfuse-hello-world_ollama_data
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `langfuse-web` not starting | Wait 2-3 min; ClickHouse and Postgres need to initialize first |
| Ollama model download slow | Use a smaller model like `qwen2.5:0.5b` or `gemma4:e2b` in `.env` |
| "Connection refused" errors | Ensure all containers are healthy: `docker compose ps` |
| Out of memory | Increase Docker Desktop RAM to 12+ GB |
| Traces not appearing | Scripts call `langfuse.flush()`; wait a few seconds for async processing |
| Traces or historical data missing after a server upgrade | Check the web and worker logs and review [v3 volume migration](docs/framework-upgrade.md#existing-langfuse-v3-volumes) |
| Worker logs "Invalid tokenizer config" | Custom model needs chat fields in tokenizerConfig. See [known issue #8](docs/known-issues-and-fixes.md#8-invalid-tokenizer-config-for-custom-chat-models) |
| Lab 05/09 "Could not connect to MCP server" | Start the MCP infrastructure: `docker compose up -d mcp-tools-server mcp-server mongodb` |
| Port conflicts | Edit `docker-compose.yml` port mappings if 3000, 11434, etc. are in use |

---

## Build Your Own: Hello World Exercise

Now that you've seen all the demos, build your own traced LLM application from scratch using the existing Langfuse + Ollama stack. Create your code in a new `my-app/` folder.

### Goal

Build a simple "Ask Me Anything" pipeline that:
1. Takes a user question
2. Calls the LLM with a system prompt
3. Returns the answer
4. Is fully traced in Langfuse with proper observability

### Step-by-Step

**1. Create the folder and files:**
```bash
mkdir my-app
```

You'll need two files: `my-app/app.py` (your code) and `my-app/system_prompt.txt` (your prompt).

**2. Write a system prompt** in `my-app/system_prompt.txt`:
```
You are a helpful assistant. Answer questions clearly and concisely.
```

**3. Write `my-app/app.py`** following this pattern:

```python
#!/usr/bin/env python3
"""My first Langfuse-traced LLM app."""

import os, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # Windows fix
from dotenv import load_dotenv

load_dotenv()  # Reads LANGFUSE_* and OLLAMA_* from the project .env

from langfuse import get_client, observe, propagate_attributes

# --- Reuse the project's Ollama client (handles thinking-mode models) ---
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from llm_client import get_llm_client, get_model

langfuse = get_client()
MODEL = get_model()        # reads LLM_MODEL from .env
client = get_llm_client()  # auto-detects provider from LLM_PROVIDER

# --- Load your prompt from file ---
SYSTEM_PROMPT = (Path(__file__).parent / "system_prompt.txt").read_text(encoding="utf-8").strip()


@observe(name="my-llm-call", as_type="generation")
def ask(question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    # Record input on the generation
    langfuse.update_current_generation(model=MODEL, input=messages)

    # Call the LLM
    response = client.chat.completions.create(
        model=MODEL, messages=messages, max_tokens=500, temperature=0.7,
    )

    answer = response.choices[0].message.content

    # Record output and token usage
    langfuse.update_current_generation(
        output=answer,
        usage_details={
            "input": response.usage.prompt_tokens,
            "output": response.usage.completion_tokens,
        },
    )
    return answer


if __name__ == "__main__":
    questions = [
        "What is observability?",
        "Why is tracing important for LLM apps?",
    ]

    for q in questions:
        print(f"\nQ: {q}")
        # propagate_attributes sets user_id and tags on the trace
        with propagate_attributes(user_id="me", tags=["my-app"]):
            a = ask(q)
        print(f"A: {a[:200]}...")

    langfuse.flush()
    print("\nDone! Check http://localhost:3000 -> Tracing")
```

### What to Verify in Langfuse

After running `python my-app/app.py`:

| Where | What You Should See |
|-------|---------------------|
| **Tracing** (sidebar) | 2 traces named `my-llm-call`, each with input/output and token counts |
| **Users** (sidebar) | A user `me` with 2 traces |
| **Dashboards** (sidebar) | Token usage and cost (if you ran demo 07 to register model pricing) |

### Stretch Goals

Once the basics work, try adding:

- **Scoring:** Call `langfuse.score_current_trace(name="quality", value=0.8, data_type="NUMERIC")` inside `ask()` to attach a score
- **Prompt management:** Register your system prompt with `langfuse.create_prompt()`, fetch it with `get_prompt()`, and pass `prompt=prompt` to `update_current_generation()` — then check Prompts > Linked Generations
- **Sessions:** Add `session_id` to `propagate_attributes()` to group multiple questions into a conversation
- **LLM-as-a-Judge:** Add a judge step that evaluates the answer (see demo 06 for the pattern)

### Key Patterns to Remember

1. **`as_type="generation"`** on `@observe` for LLM calls — without it, `update_current_generation()` is silently ignored
2. **`langfuse.flush()`** before exit — or events are lost
3. **`propagate_attributes()`** for `session_id`, `user_id`, `tags` — wraps the call site to propagate to all child observations
4. **`prompt=prompt`** to link generations to managed prompts
5. **`get_llm_client()`** instead of `OpenAI` — handles thinking-mode models via native Ollama API
6. **`OLLAMA_THINK=true`** in `.env` — enable thinking/reasoning mode for Gemma 4, Qwen 3.5 (better quality, more tokens)
7. **External prompt files** — keep prompts out of your Python code

---

## Project Structure

<p align="center">
  <img src="docs/images/project-structure.svg" alt="Project structure and data flow" />
</p>

| Directory | Purpose |
|-----------|---------|
| `scripts/` | 12 progressive demo scripts (00-11), utility modules (`prompt_loader.py`, `llm_client.py`), OCR wrapper |
| `labs/` | 14 four-framework labs, Lab 15 with Deep Agents, the first agent and durable approval |
| `mcp_server/` | Dockerized MCP server (FastMCP + MongoDB) exposing IoT sensor tools over HTTP at port 8001 |
| `mcp_tools_server/` | Dockerized MCP server (FastMCP) exposing research tools (calculator, lookup, analyzer) at port 8002 |
| `prompts/` | 83 prompt templates (`.txt`) and JSON data files — uploadable to Langfuse for production |
| `synthetic_data/user_inputs/` | Externalized test data for all labs (feedback, queries, reviews, claims, OCR samples) |
| `synthetic_data/images/` | Generated document images for OCR testing (invoices, receipts, letters, forms, reports) |
| `synthetic_data/config.json` | Configurable settings for image generation (document types, degradation effects) |
| `infra/` | Monitoring stack configs: Prometheus, Grafana dashboards, Loki, Alloy, Blackbox Exporter, Alertmanager |
| `landing/` | Nginx-served stack dashboard landing page (port 8080) |
| `a2a_server/` | Dockerized A2A (Agent-to-Agent) protocol server with Prometheus metrics |
| `docs/` | Labs guide, framework guides, architecture reports, observability stack guide, 125+ SVG diagrams |

---

## Synthetic Test Data & OCR Images

All lab test data is externalized into `synthetic_data/user_inputs/` as JSON files — no hardcoded test data in Python scripts. Labs load their inputs via `load_user_inputs()` from `prompt_loader.py`. OCR variants in labs 01-04 send actual document images from `synthetic_data/images/` to multimodal models for vision-based extraction.

<p align="center">
  <img src="docs/images/synthetic-data-architecture.svg" alt="Synthetic test data architecture" />
</p>

### Generating Document Images for OCR

The project includes a configurable document image generator that creates realistic test images with degradation effects:

<p align="center">
  <img src="docs/images/ocr-degradation-pipeline.svg" alt="OCR document generation pipeline" />
</p>

```bash
# Generate all document images (30 images: 5 types x 2-3 variants x 3 quality levels)
python synthetic_data/generate_images.py

# Generate only a specific document type
python synthetic_data/generate_images.py --type invoice       # invoice | receipt | letter | form | report

# Generate only a specific quality level
python synthetic_data/generate_images.py --variant dirty      # clean | scanned | dirty

# Combine filters
python synthetic_data/generate_images.py --type receipt --variant scanned

# Different random seed for varied degradation patterns (default: 42)
python synthetic_data/generate_images.py --seed 99

# Custom output directory
python synthetic_data/generate_images.py --output-dir /tmp/ocr_test

# List all available document types, quality levels, and degradation effects
python synthetic_data/generate_images.py --list

# Or use the wrapper script (passes all args through):
python scripts/create_ocr_sample.py --type form --variant dirty
```

**CLI reference:**

| Flag | Values | Default | Description |
|------|--------|---------|-------------|
| `--type` | `invoice`, `receipt`, `letter`, `form`, `report` | all | Generate only this document type |
| `--variant` | `clean`, `scanned`, `dirty` | all | Generate only this quality level |
| `--seed` | any integer | `42` | Random seed for reproducible degradation |
| `--output-dir` | path | `synthetic_data/images/` | Override output directory |
| `--list` | — | — | List available types, variants, and effects |

**Degradation effects** (configurable in `synthetic_data/config.json`):

| Effect | What it simulates | Applies to |
|--------|-------------------|------------|
| Noise | Scanner artifacts (Gaussian noise) | scanned, dirty |
| Rotation | Misaligned scanning (up to ±5°) | scanned, dirty |
| Blur | Out-of-focus capture (Gaussian blur) | scanned, dirty |
| Lighting | Uneven brightness / directional gradients | dirty |
| Dirt | Dark spots and smudges on the paper | dirty |
| Paper aging | Yellowed/sepia-toned paper | dirty |

---

## Agentic Architecture Labs

Follow the [step-by-step workshop](docs/first-steps.md) for all 15 labs. Labs 01–14 each have four implementations (Pydantic AI, LangGraph, smolagents and Google ADK). Lab 15 uses Deep Agents. The first fourteen labs include these variants.

- **Standard** (56 scripts) — Clean, DRY code using shared modules (`_lab_common.py`, `prompt_loader.py`) and external prompt files. Test data loaded from `synthetic_data/user_inputs/`
- **Barebone** (56 scripts) — Fully self-contained, no shared imports, inline prompts, direct LLM calls — ideal for learning and copy-paste
- **OCR** (32 scripts) — Multimodal document processing variants for labs 01-04 (16 standard + 16 barebone), sending actual document images (invoices, receipts, letters, forms, reports) to vision-capable models

See the [Labs Guide](docs/labs-guide.md) for setup, detailed descriptions, and what to look for in Langfuse.

The [durable approval exercise](docs/labs-guide.md#durable-approval-with-langgraph) uses SQLite checkpoints to resume a LangGraph workflow after its Python process exits. It runs without an LLM.

| Lab | Pattern | Use Case | Langfuse Focus | OCR |
|-----|---------|----------|----------------|-----|
| 01 | Pipeline Chain | Customer feedback processing (extract → classify → summarize) | Per-stage timing, validation gates | Yes |
| 02 | Router | Support ticket routing (technical / billing / general) | Routing accuracy scoring, conditional dispatch | Yes |
| 03 | Parallelization | Product review multi-analysis (3 parallel analyzers) | Sibling spans, latency comparison | Yes |
| 04 | Evaluator-Optimizer | Technical Q&A iterative refinement | Quality progression across iterations | Yes |
| 05 | Tool Use | Research assistant via Dockerized MCP server (calculator, lookup, analyzer) | Tool selection tracking, MCP over HTTP | — |
| 06 | ReAct Agent | Fact verification (think → act → observe) | Iteration count, reasoning chain depth | — |
| 07 | Planning Agent | Technology research planner (plan → execute) | Plan completion ratio, per-step spans | — |
| 08 | RAG Agent | Knowledge base Q&A with corrective retrieval | Retrieval relevance, answer groundedness, citations | — |
| 09 | Tool Calling + MCP | IoT sensor monitoring via Dockerized MCP server + MongoDB | Tool selection accuracy, tool chaining, real MCP over HTTP | — |
| 10 | RAG with Reranking | Multi-strategy retrieval + LLM reranking | Retrieval precision, rerank score distribution, RRF fusion | — |
| 11 | GraphRAG | Knowledge graph-based retrieval + graph traversal | Entity extraction, graph connectivity, answer groundedness | — |
| 12 | A2A Communication | Agent-to-Agent specialist routing via Agent Cards | Agent discovery, task routing, specialist coordination | — |
| 13 | A2A Orchestrator | Dynamic task decomposition with worker agents | Sub-task creation, worker dispatch, result synthesis | — |
| 14 | A2A Debate | Multi-perspective argumentation with judge | Argument quality, perspective diversity, consensus scoring | — |
| 15 | Deep Agent | Bundled "Claude Code-style" harness: planning + virtual filesystem + subagent delegation (LangChain `deepagents`) | Plan/TODO span, virtual FS ops, subagent context isolation | — |

Labs include **OCR-sourced examples** (scanned invoices, letters, reports) alongside regular text inputs, demonstrating real-world document processing pipelines.

```bash
# Run any lab — standard (4 implementations per pattern):
python labs/lab01_pipeline_chain/pydantic_ai_pipeline.py
python labs/lab01_pipeline_chain/langgraph_pipeline.py
python labs/lab01_pipeline_chain/smolagents_pipeline.py
python labs/lab01_pipeline_chain/adk_pipeline.py

# Run barebone variants (self-contained, no shared modules):
python labs/lab01_pipeline_chain/pydantic_ai_pipeline_barebone.py
python labs/lab01_pipeline_chain/langgraph_pipeline_barebone.py
python labs/lab01_pipeline_chain/smolagents_pipeline_barebone.py
python labs/lab01_pipeline_chain/adk_pipeline_barebone.py

# Run OCR variants (document processing, labs 01-04):
python labs/lab01_pipeline_chain/pydantic_ai_pipeline_ocr.py
python labs/lab01_pipeline_chain/langgraph_pipeline_ocr.py
python labs/lab01_pipeline_chain/smolagents_pipeline_ocr.py
python labs/lab01_pipeline_chain/adk_pipeline_ocr.py

# Run Lab 15, the Deep Agents harness exercise:
uv run labs/lab15_deep_agent/deepagents_research.py
uv run labs/lab15_deep_agent/deepagents_research_barebone.py
```

Lab 15 uses a LangGraph-based harness with planning, a virtual filesystem, and subagent delegation. Use a larger local model or a cloud provider for the multi-step tool calls.

**Tip:** Use Langfuse tags to compare frameworks — each script tags traces with the framework name. Filter by `pydantic-ai`, `langgraph`, `smolagents`, or `google-adk` in the Tracing sidebar. Barebone scripts add a `barebone` tag for easy filtering.

---

## Architecture & Research Documents

- [Labs Guide](docs/labs-guide.md) — Full guide for all 15 agentic architecture labs
- [MCP & Tool Calling Guide](docs/mcp-tool-calling-guide.md) — Model Context Protocol, advanced tool calling, Langfuse observability
- [Agentic Architectures Report](docs/agentic-architectures-report.md) — In-depth analysis of agentic architecture patterns (pipelines, routers, ReAct, planning, multi-agent, etc.)
- [Agentic Architectures Reference](docs/agentic-architectures-reference.md) — Quick-reference catalog of all architecture patterns with diagrams
- [Agentic Framework Comparison](docs/agentic-framework-comparison.md) — Side-by-side comparison of agentic frameworks
- [Langfuse Agentic Observability Research](docs/langfuse-agentic-observability-research.md) — Research on observability strategies for agentic systems
- [Implementation Notes](docs/implementation-notes.md) — Non-obvious compatibility constraints, workarounds, and "why doesn't this work?" answers
- [Observability Stack Guide](docs/observability-stack-guide.md) — Prometheus, Grafana, Loki, Alertmanager setup, dashboards, SLOs, and troubleshooting

## Framework Guides

- [Pydantic AI Guide](docs/guide-pydantic-ai.md) — Agents, tools, structured output, and Langfuse OTEL integration
- [LangGraph Guide](docs/guide-langgraph.md) — State graphs, conditional edges, cyclic loops, and Langfuse tracing
- [smolagents Guide](docs/guide-smolagents.md) — Tool-calling agents, ReAct loops, and Langfuse observability
- [Google ADK Guide](docs/guide-adk.md) — LlmAgent + LiteLlm + InMemoryRunner, multi-provider routing, and @observe-wrapped Langfuse integration

## Cloud Provider Guides

- [AWS Bedrock Guide](docs/aws-bedrock-guide.md) — Enable Bedrock models and connect to demo scripts
- [Azure OpenAI Guide](docs/azure-openai-guide.md) — Set up Azure OpenAI Service
- [GCP Gemini Guide](docs/gcp-gemini-guide.md) — Configure Google Gemini

## References

- [Langfuse Docs](https://langfuse.com/docs)
- [Langfuse Self-Hosting Guide](https://langfuse.com/self-hosting)
- [Langfuse Python SDK v5](https://langfuse.com/docs/observability/sdk/overview)
- [Ollama Models](https://ollama.com/library)
- [Langfuse GitHub](https://github.com/langfuse/langfuse)
