"""
Thin wrapper around the Ollama native /api/chat endpoint.

WHY THIS EXISTS
---------------
Gemma 4, Qwen 3.5, and similar "reasoning" models enable a thinking/reasoning
mode by default. When thinking is active, the model spends tokens on internal
reasoning (stored in a separate ``thinking`` / ``reasoning`` field) before
producing the visible ``content``. With a typical max_tokens of 200, the model
exhausts its budget on thinking and returns an **empty** content string.

The Ollama *native* API (``/api/chat``) supports a ``"think"`` flag that
controls this behavior. The OpenAI-compatible endpoint (``/v1/chat/completions``)
does **not** honor this flag.

THINKING MODE
-------------
Controlled by the ``OLLAMA_THINK`` environment variable or per-call ``think=`` kwarg:

  - ``OLLAMA_THINK=false`` (default): Thinking disabled. Model produces content
    directly. Fast, predictable, lower token usage.
  - ``OLLAMA_THINK=true``: Thinking enabled. Model reasons internally first,
    then produces content. Better quality for complex tasks. The reasoning is
    available in ``response.choices[0].message.thinking``. Requires higher
    max_tokens (2048+).
  - Per-call override: ``client.create(..., think=True)`` overrides the env var.

The response dataclasses (Usage, Message, Choice, ChatCompletion) mirror the
OpenAI SDK's return types so the rest of the code works without changes.
Additional fields: ``message.thinking`` (reasoning text) and
``usage.thinking_tokens`` (token count for reasoning).
"""

import os
import requests
from dataclasses import dataclass, field
from typing import Optional

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# Enable thinking/reasoning mode for models that support it (Gemma 4, Qwen 3.5).
# When True, the model produces a chain-of-thought in a separate "thinking" field
# before generating visible content. Requires higher max_tokens.
# Set OLLAMA_THINK=true in .env to enable.
OLLAMA_THINK = os.getenv("OLLAMA_THINK", "false").lower() in ("true", "1", "yes")

# ---------------------------------------------------------------------------
# Dataclasses that mirror the OpenAI SDK response types.
# This allows all existing code like ``response.choices[0].message.content``
# and ``response.usage.prompt_tokens`` to work unchanged.
# ---------------------------------------------------------------------------

@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    thinking_tokens: int = 0


@dataclass
class Message:
    role: str = "assistant"
    content: str = ""
    thinking: Optional[str] = None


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


class OllamaClient:
    """Drop-in replacement for OpenAI().chat.completions that uses the native
    Ollama API with thinking disabled."""

    def __init__(self, base_url: Optional[str] = None):
        self.base_url = (base_url or OLLAMA_BASE).rstrip("/")
        # Mimic the OpenAI SDK's chaining: client.chat.completions.create(...)
        # Both .chat and .completions point back to self so the same .create()
        # method is reached regardless of how the caller chains the call.
        self.chat = self
        self.completions = self

    def create(
        self,
        *,
        model: str,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.7,
        think: Optional[bool] = None,
        **kwargs,
    ) -> ChatCompletion:
        # Uses /api/chat (native Ollama endpoint) instead of
        # /v1/chat/completions (OpenAI-compatible endpoint).
        # Only the native endpoint supports the "think" flag.
        #
        # think=None → use OLLAMA_THINK env var (default: false)
        # think=True → enable thinking for this call
        # think=False → disable thinking for this call
        use_think = think if think is not None else OLLAMA_THINK

        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "think": use_think,
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": temperature,
                },
            },
            timeout=300,
        )
        resp.raise_for_status()
        data = resp.json()

        # Native API returns content in data["message"]["content"].
        # When think=True, reasoning goes into data["message"]["thinking"]
        # and content has the final answer. Both are populated.
        msg = data.get("message", {})
        content = msg.get("content", "")
        thinking = msg.get("thinking", "")

        # Token counts use different field names than the OpenAI API:
        #   prompt_eval_count  → prompt tokens (OpenAI: prompt_tokens)
        #   eval_count         → completion tokens (OpenAI: completion_tokens)
        #   thinking_eval_count → thinking tokens (Gemma 4, Qwen 3.5 with think=True)
        prompt_tokens = data.get("prompt_eval_count", 0) or 0
        completion_tokens = data.get("eval_count", 0) or 0
        thinking_tokens = data.get("thinking_eval_count", 0) or 0

        return ChatCompletion(
            model=model,
            choices=[
                Choice(
                    message=Message(
                        role="assistant",
                        content=content,
                        thinking=thinking if thinking else None,
                    ),
                    finish_reason="stop" if data.get("done_reason") == "stop" else "length",
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens + thinking_tokens,
                thinking_tokens=thinking_tokens,
            ),
        )
