# Google Cloud Gemini Guide

This guide walks you through enabling the Gemini API on Google Cloud and connecting it to the Langfuse Hello World demo scripts.

> **Last verified:** March 2026 — Google Cloud Console, Gemini 2.5/3.1 Pro/Flash models, Vertex AI Model Garden.

---

## Prerequisites

- A Google Cloud account ([create one free](https://cloud.google.com/free))
- The Langfuse Hello World project cloned and Docker Compose stack running (`docker compose up -d`)

---

## Option A — Google AI Studio (Quickest Start)

If you just want an API key to try Gemini without Vertex AI infrastructure, use Google AI Studio. This is the fastest path.

### Step 1 — Get an API Key

1. Go to [Google AI Studio](https://aistudio.google.com).
2. Sign in with your Google account.
3. Click **Get API Key** in the left sidebar.
4. Click **Create API Key**.
5. Select a Google Cloud project (or create one).
6. Copy the generated API key.

### Step 2 — Configure the Project

Edit your `.env` file:

```env
LLM_PROVIDER=gcp
GEMINI_API_KEY=your-api-key-here
LLM_MODEL=gemini-3.1-flash
```

Skip to [Step — Install and Run](#install-and-run) below.

---

## Option B — Vertex AI (Production / GCP Console)

For production workloads or if you need Vertex AI features (VPC-SC, CMEK, IAM), use the GCP Console.

### Step 1 — Create or Select a Project

1. Go to [console.cloud.google.com](https://console.cloud.google.com).
2. Click the **project dropdown** at the top of the page.
3. Click **New Project** (or select an existing one).
4. Give it a name and click **Create**.
5. Make sure the project is selected in the top bar.

### Step 2 — Enable Billing

1. In the left sidebar (hamburger menu), go to **Billing**.
2. Link a billing account to your project. Gemini API calls require billing enabled.

### Step 3 — Enable the Vertex AI API

1. In the left sidebar, go to **APIs & Services** > **Library**.
2. Search for **Vertex AI API**.
3. Click on it, then click **Enable**.
4. Wait for the API to be enabled (a few seconds).

### Step 4 — Explore Models in Model Garden

1. In the left sidebar, go to **Vertex AI** > **Model Garden**.
2. Search for **Gemini** to see all available models:

| Model ID | Description |
|----------|-------------|
| `gemini-3.1-pro` | Latest — highest capability, complex reasoning, coding |
| `gemini-3.1-flash` | Latest — fast and capable, balanced cost/performance (recommended) |
| `gemini-2.5-pro` | Previous gen — complex reasoning, coding, 1M token context |
| `gemini-2.5-flash` | Previous gen — balanced cost/performance |
| `gemini-2.5-flash-lite` | Lowest latency — optimized for high-volume, simple tasks |

3. Click on a model card to see pricing, capabilities, and a **Try it** playground.

### Step 5 — Get an API Key

For the Gemini OpenAI-compatible endpoint, you need a Google AI API key (even when using GCP):

1. Go to [Google AI Studio](https://aistudio.google.com) > **Get API Key**.
2. Select your GCP project.
3. Copy the key.

Alternatively, for Vertex AI service account authentication, see [Vertex AI OpenAI compatibility docs](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/start/openai).

### Step 6 — Configure the Project

Edit your `.env` file:

```env
LLM_PROVIDER=gcp
GEMINI_API_KEY=your-api-key-here
LLM_MODEL=gemini-3.1-flash
```

---

## Install and Run {#install-and-run}

The GCP provider uses the `openai` package to call Gemini's OpenAI-compatible endpoint (already in the base dependencies):

```bash
# From the project root — pick the framework you'll exercise:
uv sync --extra pydantic-ai --reinstall   # or langgraph / smolagents / google-adk
```

Run the setup script to verify connectivity:

```bash
python scripts/00_setup.py
```

You should see:

```
  Provider: gcp | Model: gemini-3.1-flash
  ...
  LLM says: <response from Gemini>
```

Then run the demos:

```bash
python scripts/01_tracing_basics.py
python scripts/02_prompt_management.py
# ... etc.
```

---

## Available Models

| Model ID | Context | Best for | Pricing (per 1M tokens, input/output) |
|----------|---------|----------|---------------------------------------|
| `gemini-3.1-pro` | 2M tokens | Complex reasoning, code generation | Check current pricing |
| `gemini-3.1-flash` | 1M tokens | General-purpose, balanced | Check current pricing |
| `gemini-2.5-pro` | 1M tokens | Complex reasoning, proven | ~$1.25 / $10.00 |
| `gemini-2.5-flash` | 1M tokens | General-purpose, proven | ~$0.15 / $0.60 |
| `gemini-2.5-flash-lite` | 1M tokens | High-volume, low-latency | ~$0.075 / $0.30 |

> See [Google AI pricing](https://ai.google.dev/gemini-api/docs/pricing) or [Vertex AI pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing) for current rates.

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `401 Unauthorized` | Check that `GEMINI_API_KEY` is correct and not expired |
| `403 Permission Denied` | Enable the Vertex AI API in GCP Console; check billing is linked |
| `Model not found` | Verify the model ID matches exactly (e.g. `gemini-3.1-flash`, not `gemini-3.1-flash-001`) |
| Slow first response | First call may take a few seconds for cold-start; subsequent calls are faster |
| `429 Rate limit` | Free tier has rate limits — upgrade to a paid plan or reduce request frequency |

---

## Switching Between Providers

```env
# Gemini
LLM_PROVIDER=gcp

# Back to local Ollama
LLM_PROVIDER=ollama

# Azure OpenAI
LLM_PROVIDER=azure

# AWS Bedrock
LLM_PROVIDER=aws
```

No code changes needed — just update `LLM_PROVIDER` and the relevant credentials.
