# Azure OpenAI Deployment Guide

This guide walks you through deploying an Azure OpenAI model and connecting it to the Langfuse Hello World demo scripts.

> **Last verified:** March 2026 — Azure AI Foundry portal, API version `2025-04-01-preview`.

---

## Prerequisites

- An active Azure subscription ([create one free](https://azure.microsoft.com/free/))
- The Langfuse Hello World project cloned and Docker Compose stack running (`docker compose up -d`)

---

## Step 1 — Create an Azure OpenAI Resource

1. Sign in to the **Azure portal** at [portal.azure.com](https://portal.azure.com).
2. Click **+ Create a resource** (top-left).
3. Search for **Azure OpenAI** and select it.
4. Click **Create**.
5. Fill in the required fields:
   - **Subscription**: select your subscription.
   - **Resource group**: create a new one or select an existing one.
   - **Region**: choose a region that supports your desired model (see region table below).
   - **Name**: give your resource a unique name (e.g. `my-openai-resource`).
   - **Pricing tier**: select **Standard S0**.
6. Click **Review + create**, then **Create**.
7. Wait for the deployment to complete, then click **Go to resource**.

### Region availability (common models)

| Model | Recommended regions |
|-------|-------------------|
| gpt-4o | East US, East US 2, West US 3, Sweden Central |
| gpt-4o-mini | East US, East US 2, West US 3, Sweden Central |
| gpt-4.1 | East US 2, West US 3, Sweden Central |

> Check the [Azure OpenAI models page](https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/models) for the latest region availability.

---

## Step 2 — Deploy a Model

Azure OpenAI model deployments are now managed via **Azure AI Foundry**.

1. From your Azure OpenAI resource page, click **Go to Azure AI Foundry** (or navigate to [ai.azure.com](https://ai.azure.com)).
2. Make sure the **New Foundry** toggle is **on** (top of the page).
3. In the top-right navigation, click **Discover**.
4. In the left pane, click **Models**.
5. Search for and select your model (e.g. **gpt-4o**).
6. Click **Deploy** > **Custom settings**.
7. Configure:
   - **Deployment name**: give it a name (e.g. `gpt-4o`) — this is the value you'll use as `LLM_MODEL` in your `.env` file.
   - **Model version**: select the latest available (e.g. `2024-11-20`).
   - **Deployment type**: **Standard** (pay-per-token) or **Provisioned** (reserved capacity).
   - **Rate limit**: set tokens-per-minute as needed (start with the default).
8. Click **Deploy**.
9. Wait for the status to show **Succeeded**.

### Verify in the Playground

1. In Azure AI Foundry, click **Build** (top-right navigation).
2. Click **Playgrounds** in the left pane.
3. Select your deployment and send a test message to confirm it works.

---

## Step 3 — Get Your Endpoint and Key

1. Go back to the **Azure portal** > your **Azure OpenAI resource**.
2. In the left sidebar, click **Keys and Endpoint** (under *Resource Management*).
3. Copy:
   - **Endpoint** — e.g. `https://my-openai-resource.openai.azure.com`
   - **KEY 1** (or KEY 2) — your API key.

---

## Step 4 — Configure the Project

Edit your `.env` file in the project root:

```env
# --- LLM Provider Selection ---
LLM_PROVIDER=azure

# --- Azure OpenAI ---
AZURE_OPENAI_ENDPOINT=https://my-openai-resource.openai.azure.com
AZURE_OPENAI_API_KEY=your-key-here
AZURE_OPENAI_API_VERSION=2025-04-01-preview
LLM_MODEL=gpt-4o
```

> **Important:** `LLM_MODEL` must match the **deployment name** you chose in Step 2, not the model's base name.

---

## Step 5 — Install Dependencies and Run

The Azure provider uses the `openai` package (already in the base dependencies):

```bash
# From the project root — pick the framework you'll exercise:
uv sync --extra pydantic-ai --reinstall   # or langgraph / smolagents / google-adk
```

Run the setup script to verify connectivity:

```bash
python scripts/00_setup.py
```

You should see a smoke test response from Azure OpenAI. Then run the demos:

```bash
python scripts/01_tracing_basics.py
python scripts/02_prompt_management.py
# ... etc.
```

---

## Cost Considerations

Azure OpenAI uses pay-per-token pricing. Approximate costs (as of March 2026):

| Model | Input (per 1M tokens) | Output (per 1M tokens) |
|-------|-----------------------|------------------------|
| gpt-4o | $2.50 | $10.00 |
| gpt-4o-mini | $0.15 | $0.60 |

Running all 8 demo scripts typically uses fewer than 10,000 tokens total, costing well under $0.10.

> See [Azure OpenAI pricing](https://azure.microsoft.com/en-us/pricing/details/azure-openai/) for current rates.

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `AuthenticationError` | Double-check `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_ENDPOINT` |
| `DeploymentNotFound` | Ensure `LLM_MODEL` matches your **deployment name** exactly |
| `RegionNotAvailable` | The model may not be available in your chosen region — try East US 2 |
| `RateLimitError` | Increase the TPM (tokens-per-minute) limit in Azure AI Foundry |
| Empty responses | Unlike Ollama's Qwen, Azure models don't have the "thinking" issue — check your prompt |

---

## Switching Back to Ollama

To switch back to the local Ollama setup:

```env
LLM_PROVIDER=ollama
```

No other changes needed — the `llm_client.py` module handles the rest.
