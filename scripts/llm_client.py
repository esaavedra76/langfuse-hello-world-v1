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
# Provider: Google Gemini (OpenAI-compatible endpoint)
# ---------------------------------------------------------------------------

def _create_gcp_client():
    """Return an OpenAI client pointing at the Gemini OpenAI-compatible API.

    Required env vars:
      GEMINI_API_KEY — API key from Google AI Studio or GCP console
    """
    from openai import OpenAI

    api_key = os.environ["GEMINI_API_KEY"]

    return OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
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
    "ollama": "qwen3.5:4b",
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


def get_model() -> str:
    """Return the model name to use.

    Resolution order:
      1. LLM_MODEL env var (single source of truth for all providers)
      2. OLLAMA_MODEL env var (legacy fallback for ollama provider only)
      3. Built-in default for the active provider
    """
    env_model = os.getenv("LLM_MODEL")
    if env_model:
        return env_model
    # Legacy fallback: OLLAMA_MODEL still works for ollama provider
    provider = get_provider()
    if provider == "ollama":
        return os.getenv("OLLAMA_MODEL", _DEFAULT_MODELS["ollama"])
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
