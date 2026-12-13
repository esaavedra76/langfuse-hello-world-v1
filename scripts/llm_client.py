"""Unified chat completions for the workshop's explicitly selected provider."""

import os
from typing import Optional

from model_config import endpoint, get_model, get_provider, vision_messages


def workshop_ui():
    return (os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST") or "Langfuse").rstrip("/")


class CompatibleClient:
    """Keep model-specific request extensions out of the exercises."""

    def __init__(self, provider):
        from openai import OpenAI
        self.config = endpoint(provider)
        self.client = OpenAI(**self.config.client_options)
        self.chat = self.completions = self

    def create(self, *, messages, **options):
        # A configured global limit caps the smaller exercise-specific budgets.
        if os.getenv("LLM_MAX_TOKENS"):
            limit = int(os.environ["LLM_MAX_TOKENS"])
            options["max_tokens"] = min(options.get("max_tokens") or limit, limit)
        if os.getenv("LLM_TEMPERATURE") and options.get("temperature") != 0:
            options["temperature"] = float(os.environ["LLM_TEMPERATURE"])
        response = self.client.chat.completions.create(
            messages=vision_messages(messages), **{**self.config.request_options, **options}
        )
        if not response.choices or not (response.choices[0].message.content or response.choices[0].message.tool_calls):
            raise RuntimeError("Empty model reply. Check the model's thinking mode and token limit.")
        return response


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
def get_llm_client(provider=None):
    selected = get_provider(provider)
    if selected in {"openai", "gcp"}:
        return CompatibleClient(selected)
    return {"ollama": _create_ollama_client, "aws": _create_aws_client,
            "azure": _create_azure_client}[selected]()
