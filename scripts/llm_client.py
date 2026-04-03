"""
llm_client.py — Unified LLM client factory.

Provides a single ``get_llm_client()`` function that returns an OpenAI-SDK-
compatible client for whichever LLM provider is configured via the
``LLM_PROVIDER`` environment variable.

Supported providers
-------------------
  ollama   — Local Ollama server (default). Uses the native /api/chat
             endpoint with ``think: false`` to avoid empty responses from
             reasoning models like Gemma 4 and Qwen 3.5.
  azure    — Azure OpenAI Service. Requires AZURE_OPENAI_ENDPOINT,
             AZURE_OPENAI_API_KEY, and AZURE_OPENAI_API_VERSION.
  gcp      — Google Gemini via the OpenAI-compatible endpoint.
             Requires GEMINI_API_KEY.
  aws      — Amazon Bedrock via boto3 Converse API.
             Requires AWS credentials (profile, env vars, or IAM role).

Usage
-----
Every demo script replaces::

    from ollama_client import OllamaClient
    client = OllamaClient()

with::

    from llm_client import get_llm_client, get_model
    client = get_llm_client()
    MODEL  = get_model()

The returned client exposes ``client.chat.completions.create(...)`` with the
same signature and return types the scripts already expect.
"""

import os
from typing import Optional


# ---------------------------------------------------------------------------
# Provider: Ollama (default)
# ---------------------------------------------------------------------------

def _create_ollama_client():
    """Return the native OllamaClient (see ollama_client.py)."""
    from ollama_client import OllamaClient
    return OllamaClient()


# ---------------------------------------------------------------------------
# Provider: Azure OpenAI
# ---------------------------------------------------------------------------

def _create_azure_client():
    """Return an AzureOpenAI client from the ``openai`` package.

    Required env vars:
      AZURE_OPENAI_ENDPOINT    — e.g. https://my-resource.openai.azure.com
      AZURE_OPENAI_API_KEY     — the key from the Azure portal
      AZURE_OPENAI_API_VERSION — e.g. 2025-04-01-preview
    """
    from openai import AzureOpenAI

    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
    api_key = os.environ["AZURE_OPENAI_API_KEY"]
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")

    return AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
    )


# ---------------------------------------------------------------------------
# Provider: Google Gemini (Vertex AI)
# ---------------------------------------------------------------------------

def _create_gcp_client():
    """Return a Gemini client using the Vertex AI REST API.

    Supports two authentication methods:

      1. **API key** (``GEMINI_API_KEY``) — works with account-bound keys and
         AI Studio keys via ``aiplatform.googleapis.com``.
      2. **OpenAI-compatible** — if the key starts with ``AIza`` (AI Studio),
         uses ``generativelanguage.googleapis.com/v1beta/openai/`` which is
         simpler and supports the OpenAI SDK natively.

    Required env vars:
      GEMINI_API_KEY — API key from Google AI Studio or GCP console
    """
    api_key = os.environ["GEMINI_API_KEY"]

    # AI Studio keys (AIza...) work with the OpenAI-compatible endpoint
    if api_key.startswith("AIza"):
        from openai import OpenAI
        return OpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )

    # Account-bound / GCP keys: use Vertex AI native REST API with a wrapper
    return VertexGeminiClient(api_key)


class VertexGeminiClient:
    """OpenAI-SDK-compatible wrapper around the Vertex AI Gemini REST API.

    Uses ``aiplatform.googleapis.com`` with ``?key=`` authentication, which
    works with account-bound API keys restricted to the Vertex AI API.
    """

    VERTEX_URL = "https://aiplatform.googleapis.com/v1/publishers/google/models"

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.chat = self
        self.completions = self

    def create(
        self,
        *,
        model: str,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs,
    ):
        """Call Vertex AI Gemini and return an OpenAI-shaped response."""
        import requests as _requests
        from ollama_client import Usage, Message, Choice, ChatCompletion

        # Convert OpenAI messages to Gemini contents format
        system_parts = []
        contents = []
        for msg in messages:
            role = msg["role"]
            if role == "system":
                text = msg["content"] if isinstance(msg["content"], str) else str(msg["content"])
                system_parts.append({"text": text})
                continue

            gemini_role = "model" if role == "assistant" else "user"
            parts = []

            content = msg.get("content", "")
            if isinstance(content, str):
                parts.append({"text": content})
            elif isinstance(content, list):
                # OpenAI multimodal content parts
                for part in content:
                    if part.get("type") == "text":
                        parts.append({"text": part["text"]})
                    elif part.get("type") == "image_url":
                        url = part["image_url"]["url"]
                        if url.startswith("data:"):
                            # data:image/jpeg;base64,... → inline_data
                            meta, b64 = url.split(",", 1)
                            mime = meta.split(":")[1].split(";")[0]
                            parts.append({"inline_data": {"mime_type": mime, "data": b64}})

            # Ollama-native images field
            if "images" in msg:
                for img_b64 in msg["images"]:
                    parts.append({"inline_data": {"mime_type": "image/jpeg", "data": img_b64}})

            if parts:
                contents.append({"role": gemini_role, "parts": parts})

        body: dict = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            },
        }
        if system_parts:
            body["systemInstruction"] = {"parts": system_parts}

        url = f"{self.VERTEX_URL}/{model}:generateContent?key={self.api_key}"
        resp = _requests.post(url, json=body, headers={"Content-Type": "application/json"}, timeout=300)
        resp.raise_for_status()
        data = resp.json()

        # Extract response
        candidate = data.get("candidates", [{}])[0]
        text = ""
        for part in candidate.get("content", {}).get("parts", []):
            text += part.get("text", "")

        usage_meta = data.get("usageMetadata", {})
        prompt_tokens = usage_meta.get("promptTokenCount", 0)
        completion_tokens = usage_meta.get("candidatesTokenCount", 0)

        return ChatCompletion(
            model=model,
            choices=[
                Choice(
                    message=Message(role="assistant", content=text),
                    finish_reason="stop" if candidate.get("finishReason") == "STOP" else "length",
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )


# ---------------------------------------------------------------------------
# Provider: AWS Bedrock (thin wrapper around boto3 Converse API)
# ---------------------------------------------------------------------------

def _create_aws_client():
    """Return a BedrockClient that wraps boto3's Converse API.

    Authentication uses the standard AWS credential chain (env vars,
    ~/.aws/credentials, IAM role, etc.).

    Optional env vars:
      AWS_REGION — defaults to us-east-1
    """
    return BedrockClient()


class BedrockClient:
    """Minimal OpenAI-SDK-compatible wrapper around the Bedrock Converse API.

    Exposes ``client.chat.completions.create(...)`` so existing script code
    works unchanged.
    """

    def __init__(self):
        import boto3
        region = os.getenv("AWS_REGION", "us-east-1")
        self.bedrock = boto3.client("bedrock-runtime", region_name=region)
        # Allow chaining: client.chat.completions.create(...)
        self.chat = self
        self.completions = self

    def create(
        self,
        *,
        model: str,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs,
    ):
        """Call Bedrock Converse and return an OpenAI-shaped response."""
        from ollama_client import Usage, Message, Choice, ChatCompletion

        # Convert OpenAI-style messages to Bedrock Converse format.
        # Converse expects system prompts in a separate parameter.
        system_prompts = []
        converse_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_prompts.append({"text": msg["content"]})
            else:
                converse_messages.append({
                    "role": msg["role"],
                    "content": [{"text": msg["content"]}],
                })

        request = {
            "modelId": model,
            "messages": converse_messages,
            "inferenceConfig": {
                "maxTokens": max_tokens,
                "temperature": temperature,
            },
        }
        if system_prompts:
            request["system"] = system_prompts

        response = self.bedrock.converse(**request)

        # Extract content from Bedrock response
        output_msg = response.get("output", {}).get("message", {})
        content_blocks = output_msg.get("content", [])
        content = content_blocks[0]["text"] if content_blocks else ""

        # Token usage
        usage_data = response.get("usage", {})
        prompt_tokens = usage_data.get("inputTokens", 0)
        completion_tokens = usage_data.get("outputTokens", 0)

        stop_reason = response.get("stopReason", "end_turn")

        return ChatCompletion(
            model=model,
            choices=[
                Choice(
                    message=Message(role="assistant", content=content),
                    finish_reason="stop" if stop_reason == "end_turn" else "length",
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )


# ---------------------------------------------------------------------------
# Default models per provider
# ---------------------------------------------------------------------------

_DEFAULT_MODELS = {
    "ollama": "gemma4:e2b",
    "azure":  "gpt-4o",
    "gcp":    "gemini-2.5-flash",
    "aws":    "anthropic.claude-sonnet-4-5-20250929-v1:0",
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_FACTORIES = {
    "ollama": _create_ollama_client,
    "azure":  _create_azure_client,
    "gcp":    _create_gcp_client,
    "aws":    _create_aws_client,
}


def get_provider() -> str:
    """Return the active LLM provider name (lowercase)."""
    return os.getenv("LLM_PROVIDER", "ollama").lower()


_PROVIDER_MODEL_VARS = {
    "ollama": "OLLAMA_MODEL",
    "azure":  "AZURE_MODEL",
    "gcp":    "GEMINI_MODEL",
    "aws":    "BEDROCK_MODEL",
}


def get_model() -> str:
    """Return the model name to use for the active provider.

    Resolution order:
      1. Provider-specific env var (OLLAMA_MODEL, GEMINI_MODEL, AZURE_MODEL,
         BEDROCK_MODEL) — avoids collisions when multiple providers are
         configured in the same .env
      2. LLM_MODEL env var — global override, useful for quick switching
      3. Built-in default for the active provider
    """
    provider = get_provider()
    # 1. Provider-specific var (highest priority — no collisions)
    pvar = _PROVIDER_MODEL_VARS.get(provider)
    if pvar:
        val = os.getenv(pvar)
        if val:
            return val
    # 2. Global override
    env_model = os.getenv("LLM_MODEL")
    if env_model:
        return env_model
    # 3. Built-in default
    return _DEFAULT_MODELS.get(provider, "gpt-4o")


def get_llm_client():
    """Create and return an LLM client for the configured provider.

    Reads ``LLM_PROVIDER`` from the environment (default: ``ollama``).
    Returns a client with an ``client.chat.completions.create(...)`` interface.
    """
    provider = get_provider()
    factory = _FACTORIES.get(provider)
    if factory is None:
        supported = ", ".join(sorted(_FACTORIES))
        raise ValueError(
            f"Unknown LLM_PROVIDER '{provider}'. Supported: {supported}"
        )
    return factory()
