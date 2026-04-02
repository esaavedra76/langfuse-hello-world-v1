"""
Thin wrapper around the Ollama native /api/chat endpoint.

WHY THIS EXISTS
---------------
Gemma 4, Qwen 3.5, and similar "reasoning" models enable a thinking/reasoning
mode by default. When thinking is active, the model spends tokens on internal
reasoning (stored in a separate ``thinking`` / ``reasoning`` field) before
producing the visible ``content``. With a typical max_tokens of 200, the model
exhausts its budget on thinking and returns an **empty** content string.

The Ollama *native* API (``/api/chat``) supports a ``"think": false`` flag that
disables this behavior, so the model produces content directly. However, the
OpenAI-compatible endpoint (``/v1/chat/completions``) does **not** honor this
flag — the thinking still happens and content comes back empty.

This client replaces the OpenAI SDK client in all demo scripts:
  - Before: ``OpenAI(base_url="http://localhost:11434/v1")``  → empty responses
  - After:  ``OllamaClient()``  → uses native API with ``think: false`` → actual content

The response dataclasses (Usage, Message, Choice, ChatCompletion) mirror the
OpenAI SDK's return types so the rest of the code (``response.choices[0].message.content``,
``response.usage.prompt_tokens``, etc.) works without any changes.
"""

import os
import requests
from dataclasses import dataclass, field
from typing import Optional

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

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


@dataclass
class Message:
    role: str = "assistant"
    content: str = ""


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
        **kwargs,
    ) -> ChatCompletion:
        # KEY FIX: Uses /api/chat (native Ollama endpoint) instead of
        # /v1/chat/completions (OpenAI-compatible endpoint).
        # Only the native endpoint supports "think": false.
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "think": False,   # <-- disables thinking/reasoning mode (Gemma 4, Qwen 3.5, etc.)
                "stream": False,
                "options": {
                    "num_predict": max_tokens,     # native equivalent of max_tokens
                    "temperature": temperature,
                },
            },
            timeout=300,
        )
        resp.raise_for_status()
        data = resp.json()

        # Native API returns content in data["message"]["content"].
        # When think=True (default), this field is empty and reasoning
        # goes into data["message"]["thinking"] instead.
        msg = data.get("message", {})
        content = msg.get("content", "")

        # Token counts use different field names than the OpenAI API:
        #   prompt_eval_count  → prompt tokens (OpenAI: prompt_tokens)
        #   eval_count         → completion tokens (OpenAI: completion_tokens)
        prompt_tokens = data.get("prompt_eval_count", 0) or 0
        completion_tokens = data.get("eval_count", 0) or 0

        return ChatCompletion(
            model=model,
            choices=[
                Choice(
                    message=Message(role="assistant", content=content),
                    finish_reason="stop" if data.get("done_reason") == "stop" else "length",
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )
