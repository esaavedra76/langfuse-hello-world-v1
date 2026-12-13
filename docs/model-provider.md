# Connect a model and follow its work

Run commands from the repository root. The workshop separates **where inference runs** from **where traces go**. You can use an existing GPU server and keep Langfuse on your own computer. The two introductory exercises, `first_agent.py` and `durable_approval.py`, need no model.

## 1. Set up once

1. Start Docker and run `python scripts/install_langfuse.py` if local Langfuse is missing. It generates private keys in the ignored `.env` on first use. Preserve that file with your volumes.
2. Run `uv sync --locked --extra google-adk` for the five Python integrations. Use `uv run --no-sync` below to keep that environment intact.
3. Open the model server's **models** endpoint. With an OpenAI-compatible server use its base URL ending in `/v1` followed by `/models`. Copy the exact returned ID. The server operator controls which weights are loaded.
4. Edit the existing inference entries in `.env`. Replace the angle brackets. Keep the Langfuse keys and database settings unchanged.

```dotenv
LLM_PROVIDER=openai
LLM_BASE_URL=http://<gpu-host>:<port>/v1
OPENAI_MODEL=<served-id>
LLM_API_KEY=local
LLM_THINK=false
LLM_TIMEOUT=300
LLM_RETRIES=1
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=2048
```

Here `openai` selects the **chat completions protocol**. Requests go to `LLM_BASE_URL`. Use the server's actual token if it requires authentication. The value `local` is a placeholder for an unauthenticated endpoint on a trusted network. Leave `LLM_THINK` blank unless the server understands [llama.cpp chat template options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md). Clear any old `LLM_MODEL` override when switching providers. Exported shell variables take precedence over the file.

## 2. Verify the route

```console
uv run --no-sync scripts/00_setup.py
uv run --no-sync scripts/hello_world.py
uv run --no-sync scripts/check_provider.py
```

Setup checks Langfuse readiness, authentication, model discovery and a small completion. The last command asks for the digit 4 through the shared client, Pydantic AI, smolagents, Google ADK and LangChain. It also reads a synthetic digit from an image and checks a structured tool argument. It flushes telemetry and waits for all selected observations. Open the printed trace URL and expand the steps. For a text-only model use `scripts/check_provider.py raw pydantic smolagents adk langchain`.

## 3. Run an exercise

1. Run `uv run --no-sync labs/lab01_pipeline_chain/langgraph_pipeline.py`. Predict which customer issue will be urgent.
2. In Tracing, open a pipeline. Compare its extracted facts, classification and proposed action. Open a generation to inspect the model ID and usage.
3. Repeat with `langgraph_pipeline_barebone.py` in the same folder. The workflow keeps its prompts inline and shares the provider adapter. [Follow all 15 labs](first-steps.md#5-work-through-the-15-architectures).
4. For OCR, use a synthetic JPEG with `OCR_IMAGE_PATH` and run `uv run --no-sync scripts/hello_world.py --ocr`. Inputs and responses can appear in traces. Use synthetic data throughout.

## 4. Reach tools and specialists

```console
docker compose up -d --build mcp-tools-server mcp-server a2a-server
uv run --no-sync scripts/10_synthetic_probes.py
```

Lab 05 needs the research tools, Lab 09 needs the sensor server and MongoDB, and Labs 12–14 need A2A. The probe registers a temporary agent, requests an answer, removes that agent, checks a sum and lookup, and lists sensors. Compare the **model** in the A2A health response at `/health` with the Python setup output. Recreate the agent container with `docker compose up -d a2a-server` after a configuration change.

| Setting | Effect |
| --- | --- |
| `LLM_MODEL` | Overrides the selected provider's model. Leave unset for provider-specific selection. |
| `LLM_TIMEOUT`, `LLM_RETRIES`, `PROBE_TIMEOUT` | Client timeout in seconds, retries and optional service probe timeout. |
| `LLM_MAX_TOKENS`, `LLM_TEMPERATURE` | Generation defaults. Individual exercises can request shorter outputs or deterministic evaluation. |
| `DOCKER_LLM_BASE_URL` | Override a host-only model URL for Docker. For a LAN server leave unset. A container's localhost points to itself. |
| `LANGFUSE_HOST`, `DOCKER_LANGFUSE_URL` | Host and container views of Langfuse. Clear conflicting SDK variable `LANGFUSE_BASE_URL`. |
| `MCP_TOOLS_SERVER_URL`, `MCP_SERVER_URL`, `A2A_SERVER_URL` | Host addresses for research tools, sensors and remote agents. |
| `LLM_MONITOR_PROVIDERS` | Explicit comma-separated list for Demo 11. Unset checks only the active provider. |
| `DEMO_INPUT_PRICE`, `DEMO_OUTPUT_PRICE` | Illustrative per-token prices for Demo 07. They do not measure electricity or GPU depreciation. |

## 5. Switch intentionally

[Gemini](gcp-gemini-guide.md) is opt-in. No automatic cloud fallback occurs when the GPU is busy. A single inference slot may queue parallel requests in Lab 03. Check server load and the trace before increasing retries. If answers are empty, check the thinking option and token budget. For a tool failure run `scripts/check_provider.py tools` before debugging the agent loop.

Ollama is an optional Compose profile. Only select `LLM_PROVIDER=ollama` with `OLLAMA_MODEL` and `OLLAMA_BASE_URL` if you intend to use it. Its setup pulls weights. Azure and Bedrock are additional adapters for selected Python demos. The compatible chat API is the common path across frameworks and A2A.

[n8n](guide-n8n.md) and [Langflow](langflow-guide.md) store credentials in their editors. Re-render or regenerate flows and verify the selected credential after switching models. A saved visual workflow keeps its own selection.
