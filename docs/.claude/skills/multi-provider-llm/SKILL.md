---
name: multi-provider-llm
description: Guide for setting up multi-provider LLM switching (Ollama, Azure OpenAI, Google Gemini, AWS Bedrock) with a unified client interface. Covers provider factory pattern, model resolution, environment configuration, and provider monitoring. Use when adding multi-LLM support.
allowed-tools: Read, Grep, Glob, Bash(python *, pip *)
---

# Multi-Provider LLM Setup Guide

Use this skill when adding multi-provider LLM support to a project. This guide covers the unified client factory pattern, provider configuration, model resolution, framework integration, and provider monitoring.

---

## 1. Architecture Overview

The multi-provider system provides a unified `client.chat.completions.create(...)` interface across four LLM providers:

| Provider | Key (`LLM_PROVIDER`) | Backend | Authentication |
|---|---|---|---|
| Ollama | `ollama` (default) | Local Ollama server | None (local) |
| Azure OpenAI | `azure` | Azure OpenAI Service | API key + endpoint |
| Google Gemini | `gcp` | Gemini API or Vertex AI | API key |
| AWS Bedrock | `aws` | Bedrock Converse API | AWS credentials |

All providers return OpenAI-SDK-compatible response objects (`ChatCompletion`, `Choice`, `Message`, `Usage` dataclasses), so calling code works unchanged across providers.

**Reference:** `scripts/llm_client.py`, `scripts/ollama_client.py`

---

## 2. The Unified Client Factory

### Core Functions

```python
from llm_client import get_llm_client, get_model, get_provider

# Get the active provider name
provider = get_provider()     # e.g., "ollama", "azure", "gcp", "aws"

# Get the model name for the active provider
model = get_model()           # e.g., "gemma4:e2b", "gpt-4o", "gemini-2.5-flash"

# Get an OpenAI-SDK-compatible client
client = get_llm_client()

# Use it -- same interface regardless of provider
response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=1024,
    temperature=0.7,
)
content = response.choices[0].message.content
tokens = response.usage.prompt_tokens + response.usage.completion_tokens
```

### Factory Pattern

The `get_llm_client()` function reads `LLM_PROVIDER` from the environment and dispatches to a provider-specific factory:

```python
_FACTORIES = {
    "ollama": _create_ollama_client,    # Returns OllamaClient (native /api/chat)
    "azure":  _create_azure_client,     # Returns AzureOpenAI from openai package
    "gcp":    _create_gcp_client,       # Returns OpenAI or VertexGeminiClient
    "aws":    _create_aws_client,       # Returns BedrockClient (boto3 wrapper)
}

def get_llm_client():
    provider = get_provider()
    factory = _FACTORIES.get(provider)
    if factory is None:
        raise ValueError(f"Unknown LLM_PROVIDER '{provider}'")
    return factory()
```

---

## 3. Provider Configuration

### Ollama (Default)

Ollama is the default provider. No API key required -- just a running Ollama server.

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=gemma4:e2b
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_THINK=false
```

**Key detail:** The Ollama client uses the **native** `/api/chat` endpoint (not `/v1/chat/completions`) because only the native endpoint supports the `think` flag. This flag controls reasoning mode for models like Gemma 4 and Qwen 3.5. When `think=false` (default), the model produces content directly and avoids exhausting its token budget on internal reasoning.

**Thinking mode:** Set `OLLAMA_THINK=true` to enable chain-of-thought reasoning. The reasoning text is available in `response.choices[0].message.thinking`. Requires higher `max_tokens` (2048+).

### Azure OpenAI

```env
LLM_PROVIDER=azure
AZURE_MODEL=gpt-4o
AZURE_OPENAI_ENDPOINT=https://my-resource.openai.azure.com
AZURE_OPENAI_API_KEY=your-key-here
AZURE_OPENAI_API_VERSION=2025-04-01-preview
```

Uses the `AzureOpenAI` class from the `openai` package. The `AZURE_OPENAI_API_VERSION` defaults to `2025-04-01-preview` if not set.

### Google Gemini (GCP)

```env
LLM_PROVIDER=gcp
GEMINI_MODEL=gemini-2.5-flash
GEMINI_API_KEY=your-api-key
```

Two authentication paths based on key type:

- **AI Studio keys** (starting with `AIza`): Uses the OpenAI-compatible endpoint at `generativelanguage.googleapis.com/v1beta/openai/`. Simple, supports the `openai` SDK directly.
- **Account-bound / GCP keys**: Uses the Vertex AI REST API at `aiplatform.googleapis.com` via the `VertexGeminiClient` wrapper, which converts between OpenAI and Gemini message formats.

### AWS Bedrock

```env
LLM_PROVIDER=aws
BEDROCK_MODEL=anthropic.claude-sonnet-4-5-20250929-v1:0
AWS_REGION=us-east-1
```

Uses the standard AWS credential chain (env vars, `~/.aws/credentials`, IAM role). No explicit API key variable -- authentication goes through boto3.

The `BedrockClient` wraps the Converse API (`bedrock.converse(...)`) and converts between OpenAI message format and Bedrock's format (separate `system` parameter, content blocks).

---

## 4. Model Resolution

The `get_model()` function resolves the model name with a three-tier priority:

```
1. Provider-specific env var (highest priority)
2. LLM_MODEL env var (global override)
3. Built-in default (lowest priority)
```

### Provider-Specific Variables

| Provider | Env Var | Default Model |
|---|---|---|
| `ollama` | `OLLAMA_MODEL` | `gemma4:e2b` |
| `azure` | `AZURE_MODEL` | `gpt-4o` |
| `gcp` | `GEMINI_MODEL` | `gemini-2.5-flash` |
| `aws` | `BEDROCK_MODEL` | `anthropic.claude-sonnet-4-5-20250929-v1:0` |

### Why Provider-Specific Variables

Provider-specific variables avoid collisions when multiple providers are configured in the same `.env` file. For example, you can have:

```env
OLLAMA_MODEL=gemma4:e2b
AZURE_MODEL=gpt-4o
GEMINI_MODEL=gemini-2.5-flash
BEDROCK_MODEL=anthropic.claude-sonnet-4-5-20250929-v1:0
```

Switching between providers requires only changing `LLM_PROVIDER` -- the correct model is automatically selected.

### Global Override

Set `LLM_MODEL` to override the provider-specific variable (useful for quick testing):

```env
LLM_PROVIDER=ollama
LLM_MODEL=qwen3.5:latest   # overrides OLLAMA_MODEL
```

---

## 5. Response Dataclasses

All providers return these OpenAI-SDK-compatible dataclasses (defined in `scripts/ollama_client.py`):

```python
@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    thinking_tokens: int = 0          # Ollama-only: tokens spent on reasoning

@dataclass
class Message:
    role: str = "assistant"
    content: str = ""
    thinking: Optional[str] = None    # Ollama-only: reasoning text

@dataclass
class Choice:
    index: int = 0
    message: Message = field(default_factory=Message)
    finish_reason: str = "stop"

@dataclass
class ChatCompletion:
    choices: list[Choice] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str = ""
```

The Ollama, Vertex Gemini, and Bedrock clients all construct these dataclasses from their native response formats. The Azure client returns native OpenAI SDK objects, which are compatible.

---

## 6. Adding a New Provider

### Step 1: Create the Factory Function

Add to `scripts/llm_client.py`:

```python
def _create_my_provider_client():
    """Return a client for My Provider.

    Required env vars:
      MY_PROVIDER_API_KEY — the API key
      MY_PROVIDER_ENDPOINT — the API endpoint
    """
    api_key = os.environ["MY_PROVIDER_API_KEY"]
    endpoint = os.environ["MY_PROVIDER_ENDPOINT"]
    return MyProviderClient(api_key, endpoint)
```

### Step 2: Implement the Client Wrapper

The client must expose `client.chat.completions.create(...)` and return `ChatCompletion`:

```python
class MyProviderClient:
    def __init__(self, api_key: str, endpoint: str):
        self.api_key = api_key
        self.endpoint = endpoint
        self.chat = self
        self.completions = self

    def create(self, *, model: str, messages: list[dict],
               max_tokens: int = 1024, temperature: float = 0.7, **kwargs) -> ChatCompletion:
        from ollama_client import Usage, Message, Choice, ChatCompletion

        # Call your provider's API
        # ...

        return ChatCompletion(
            model=model,
            choices=[Choice(
                message=Message(role="assistant", content=response_text),
                finish_reason="stop",
            )],
            usage=Usage(
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
        )
```

### Step 3: Register the Provider

Add to the registration dictionaries in `scripts/llm_client.py`:

```python
_FACTORIES = {
    "ollama": _create_ollama_client,
    "azure":  _create_azure_client,
    "gcp":    _create_gcp_client,
    "aws":    _create_aws_client,
    "my_provider": _create_my_provider_client,  # Add here
}

_DEFAULT_MODELS = {
    "ollama": "gemma4:e2b",
    "azure":  "gpt-4o",
    "gcp":    "gemini-2.5-flash",
    "aws":    "anthropic.claude-sonnet-4-5-20250929-v1:0",
    "my_provider": "my-model-name",              # Add here
}

_PROVIDER_MODEL_VARS = {
    "ollama": "OLLAMA_MODEL",
    "azure":  "AZURE_MODEL",
    "gcp":    "GEMINI_MODEL",
    "aws":    "BEDROCK_MODEL",
    "my_provider": "MY_PROVIDER_MODEL",           # Add here
}
```

### Step 4: Add Framework Support (Optional)

If the provider exposes an OpenAI-compatible endpoint, framework integration is usually automatic. Otherwise, add handler branches in `labs/_lab_common.py`:

```python
# In get_pydantic_model():
elif provider == "my_provider":
    from pydantic_ai.providers.openai import OpenAIProvider
    return OpenAIChatModel(MODEL, provider=OpenAIProvider(
        base_url=endpoint, api_key=api_key,
    ))

# In get_smolagents_model():
elif provider == "my_provider":
    return OpenAIServerModel(
        model_id=MODEL, api_base=endpoint, api_key=api_key,
    )
```

### Step 5: Update Provider Monitor

Add detection logic to `scripts/11_provider_monitor.py`:

```python
# In detect_available_providers():
if os.getenv("MY_PROVIDER_API_KEY"):
    providers.append({
        "name": "my_provider",
        "model": os.getenv("MY_PROVIDER_MODEL", _DEFAULT_MODELS.get("my_provider", "")),
        "available": True,
    })
```

---

## 7. Framework Integration

The multi-provider system integrates with three agent frameworks via `labs/_lab_common.py`.

### Pydantic AI

```python
from labs._lab_common import get_pydantic_model, pydantic_model_settings
from pydantic_ai import Agent

model = get_pydantic_model()
agent = Agent(model, system_prompt="You are a helpful assistant.")
result = agent.run_sync("Hello!", model_settings=pydantic_model_settings())
```

Provider-specific behavior:
- **Ollama:** Uses `OllamaProvider()` which connects to the local server
- **Azure:** Uses `OpenAIProvider` with Azure endpoint and API key
- **GCP:** Uses `OpenAIProvider` with Gemini OpenAI-compatible endpoint
- **Others:** Uses default `OpenAIProvider()`

For multimodal (image) input, use `get_pydantic_model_multimodal()` which uses `OpenAIProvider` pointed at `/v1` for Ollama (since `OllamaProvider` does not support `image_url` content format).

### LangGraph

LangGraph nodes use raw LLM calls via the unified client:

```python
from labs._lab_common import call_llm, traced_llm_call, MODEL

# Simple call (no tracing)
content, usage = call_llm(messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"},
])

# Traced call (automatically logged to Langfuse as a generation)
content = traced_llm_call(messages=[
    {"role": "user", "content": "Hello!"},
])
```

### smolagents

```python
from labs._lab_common import get_smolagents_model
from smolagents import ToolCallingAgent

model = get_smolagents_model()
agent = ToolCallingAgent(tools=[], model=model)
result = agent.run("Hello!")
```

Provider-specific behavior:
- **Ollama:** Uses `OpenAIServerModel` with `api_base` pointing to `/v1`
- **GCP:** Uses `OpenAIServerModel` with Gemini endpoint and API key
- **Others:** Uses default `OpenAIServerModel`

---

## 8. Provider Monitoring

The provider monitor (`scripts/11_provider_monitor.py`) tests all configured providers and reports availability, latency, and basic response quality.

### Usage

```bash
python scripts/11_provider_monitor.py
```

### What It Tests

For each detected provider:
1. Sends a simple test prompt: `"What is 2 + 2? Reply with just the number."`
2. Measures response latency
3. Checks response correctness (contains "4")
4. Reports token usage

### How Provider Detection Works

```python
def detect_available_providers() -> list[dict]:
    providers = []

    # Ollama -- always available
    providers.append({"name": "ollama", "model": ..., "available": True})

    # Azure -- requires endpoint + key
    if os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("AZURE_OPENAI_API_KEY"):
        providers.append({"name": "azure", ...})

    # GCP -- requires API key
    if os.getenv("GEMINI_API_KEY"):
        providers.append({"name": "gcp", ...})

    # AWS -- requires credentials or profile
    if os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("AWS_PROFILE"):
        providers.append({"name": "aws", ...})

    return providers
```

### Langfuse Scores

The monitor posts two scores per provider to the current trace:

| Score Name | Type | Meaning |
|---|---|---|
| `provider-{name}-available` | NUMERIC (0/1) | 1.0 = provider responded successfully |
| `provider-{name}-latency` | NUMERIC | Response time in seconds |

Filter by tag `provider-monitor` in Langfuse to see monitoring traces.

### Provider Switching During Test

The monitor temporarily overrides `LLM_PROVIDER` and the provider-specific model env var for each test, restoring the original values afterward. This allows testing all providers in a single run regardless of the current default.

**Reference:** `scripts/11_provider_monitor.py`

---

## 9. Environment Configuration Reference

### .env.example Variables

```env
# -- Provider selection --
LLM_PROVIDER=ollama                    # ollama | azure | gcp | aws
LLM_MODEL=                             # Global model override (optional)

# -- Ollama --
OLLAMA_MODEL=gemma4:e2b
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_THINK=false                     # Enable reasoning mode for Gemma 4 / Qwen 3.5

# -- Azure OpenAI --
AZURE_MODEL=gpt-4o
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
AZURE_OPENAI_API_KEY=your-key
AZURE_OPENAI_API_VERSION=2025-04-01-preview

# -- Google Gemini --
GEMINI_MODEL=gemini-2.5-flash
GEMINI_API_KEY=your-api-key

# -- AWS Bedrock --
BEDROCK_MODEL=anthropic.claude-sonnet-4-5-20250929-v1:0
AWS_REGION=us-east-1
# AWS_ACCESS_KEY_ID=...              # Or use AWS_PROFILE / IAM role
# AWS_SECRET_ACCESS_KEY=...
```

### Quick Switching Between Providers

Change only `LLM_PROVIDER` -- the provider-specific model variables are already configured:

```bash
# Switch to Azure
LLM_PROVIDER=azure python scripts/01_hello_trace.py

# Switch to Gemini
LLM_PROVIDER=gcp python scripts/01_hello_trace.py

# Switch to Bedrock
LLM_PROVIDER=aws python scripts/01_hello_trace.py

# Back to Ollama (default)
python scripts/01_hello_trace.py
```

---

## 10. Reference Files

| File | Purpose |
|---|---|
| `scripts/llm_client.py` | Unified client factory, provider wrappers (Azure, GCP, AWS), model resolution |
| `scripts/ollama_client.py` | Ollama native API client, response dataclasses (Usage, Message, Choice, ChatCompletion) |
| `labs/_lab_common.py` | Framework integration (Pydantic AI, LangGraph, smolagents), traced LLM calls |
| `scripts/11_provider_monitor.py` | Provider health monitoring and availability testing |
| `.env.example` | Full environment variable reference for all providers |