"""
Shared utilities for all agentic architecture lab scripts.

Provides model configuration for four frameworks:
  - Pydantic AI   (Agent + OpenAIChatModel + OllamaProvider)
  - LangGraph     (StateGraph with raw LLM calls via llm_client)
  - smolagents    (ToolCallingAgent + OpenAIServerModel)
  - Google ADK    (LlmAgent + LiteLlm + InMemoryRunner)

Also provides Langfuse initialization, tracing helpers, and display utilities.
"""

import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_project_root, "scripts"))

from dotenv import load_dotenv

load_dotenv(os.path.join(_project_root, ".env"))

from langfuse import get_client, observe, propagate_attributes  # noqa: E402
from llm_client import get_llm_client, get_model, get_provider  # noqa: E402

langfuse = get_client()
MODEL = get_model()
llm_client = get_llm_client()

# Default model settings — high max_tokens avoids empty responses from
# reasoning models (Qwen 3.5, Gemma 4) whose thinking phase can exhaust
# a small token budget before producing visible content.
DEFAULT_MAX_TOKENS = 2048


# ── Pydantic AI ─────────────────────────────────────────────────────────────

def get_pydantic_model():
    """Return a pydantic-ai model configured for the active LLM provider."""
    from pydantic_ai.models.openai import OpenAIChatModel

    provider = get_provider()
    if provider == "ollama":
        from pydantic_ai.providers.ollama import OllamaProvider

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        return OpenAIChatModel(MODEL, provider=OllamaProvider(base_url=f"{base_url}/v1"))
    elif provider == "azure":
        from pydantic_ai.providers.openai import OpenAIProvider

        return OpenAIChatModel(
            MODEL,
            provider=OpenAIProvider(
                base_url=os.environ["AZURE_OPENAI_ENDPOINT"] + "/openai/",
                api_key=os.environ["AZURE_OPENAI_API_KEY"],
            ),
        )
    elif provider == "gcp":
        from pydantic_ai.providers.openai import OpenAIProvider

        api_key = os.environ["GEMINI_API_KEY"]
        if api_key.startswith("AIza"):
            base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
        else:
            # Account-bound / Vertex AI keys — use Vertex AI OpenAI-compat endpoint
            # Note: Pydantic AI requires OpenAI-compat; for account-bound keys this
            # may not work. Fall back to AI Studio endpoint and let it fail with a
            # clear error rather than silently using the wrong endpoint.
            base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
        return OpenAIChatModel(
            MODEL,
            provider=OpenAIProvider(base_url=base_url, api_key=api_key),
        )
    else:
        from pydantic_ai.providers.openai import OpenAIProvider

        return OpenAIChatModel(MODEL, provider=OpenAIProvider())


def get_pydantic_model_multimodal():
    """Return a pydantic-ai model that supports multimodal (image) input.

    For Ollama, uses OpenAIProvider pointed at /v1 instead of OllamaProvider,
    because OllamaProvider doesn't support the image_url content format.
    All other providers already support multimodal through OpenAIProvider.
    """
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    provider = get_provider()
    if provider == "ollama":
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return OpenAIChatModel(
            MODEL,
            provider=OpenAIProvider(base_url=f"{base}/v1", api_key="ollama"),
        )
    # All other providers already use OpenAIProvider and support multimodal
    return get_pydantic_model()


def pydantic_model_settings(max_tokens: int = DEFAULT_MAX_TOKENS, temperature: float = 0.7):
    """Return a dict suitable for Agent(..., model_settings=...) or run_sync(model_settings=...)."""
    from pydantic_ai import ModelSettings

    return ModelSettings(max_tokens=max_tokens, temperature=temperature)


# ── smolagents ──────────────────────────────────────────────────────────────

def get_smolagents_model():
    """Return a smolagents model configured for the active LLM provider."""
    from smolagents import OpenAIServerModel

    provider = get_provider()
    if provider == "ollama":
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return OpenAIServerModel(
            model_id=MODEL,
            api_base=f"{base}/v1",
            api_key="ollama",
        )
    elif provider == "gcp":
        return OpenAIServerModel(
            model_id=MODEL,
            api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=os.environ["GEMINI_API_KEY"],
        )
    else:
        return OpenAIServerModel(model_id=MODEL)


# ── Google ADK ──────────────────────────────────────────────────────────────

def get_adk_model():
    """Return a google-adk LiteLlm model wired to the active LLM provider.

    ADK wraps any OpenAI-compatible endpoint through LiteLlm, so the same
    Ollama / Azure / GCP / AWS switch from llm_client.py can be honored.
    """
    from google.adk.models.lite_llm import LiteLlm

    provider = get_provider()
    if provider == "ollama":
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return LiteLlm(model=f"ollama_chat/{MODEL}", api_base=base)
    if provider == "azure":
        return LiteLlm(
            model=f"azure/{MODEL}",
            api_base=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
        )
    if provider == "gcp":
        return LiteLlm(
            model=f"gemini/{MODEL}",
            api_key=os.environ["GEMINI_API_KEY"],
        )
    if provider == "aws":
        return LiteLlm(model=f"bedrock/{MODEL}")
    # Plain OpenAI-compatible default
    return LiteLlm(model=MODEL)


def run_adk_agent_sync(
    agent,
    user_input,
    *,
    app_name: str = "lab-adk",
    user_id: str = "lab-user",
) -> str:
    """Run a Google ADK agent synchronously and return the final text response.

    ``user_input`` may be a plain string or a pre-built ``google.genai.types.Content``
    (needed for multimodal / image inputs in OCR labs).
    """
    import asyncio
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    runner = InMemoryRunner(agent=agent, app_name=app_name)

    if isinstance(user_input, str):
        content = types.Content(role="user", parts=[types.Part(text=user_input)])
    else:
        content = user_input

    async def _run():
        session = await runner.session_service.create_session(
            app_name=app_name, user_id=user_id,
        )
        final = ""
        async for event in runner.run_async(
            user_id=user_id, session_id=session.id, new_message=content,
        ):
            if event.is_final_response() and event.content and event.content.parts:
                final = "".join(
                    p.text for p in event.content.parts if getattr(p, "text", None)
                )
        return final

    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():  # Jupyter / nested loop
            import nest_asyncio  # type: ignore

            nest_asyncio.apply()
            return loop.run_until_complete(_run())
    except RuntimeError:
        pass
    return asyncio.run(_run())


def adk_image_content(prompt_text: str, img_bytes: bytes, *, media_type: str = "image/jpeg"):
    """Build an ADK multimodal ``Content`` combining a prompt and an inline image.

    Used by OCR labs (01-04) where the image bytes are sent alongside text.
    """
    from google.genai import types

    return types.Content(
        role="user",
        parts=[
            types.Part(text=prompt_text),
            types.Part(inline_data=types.Blob(data=img_bytes, mime_type=media_type)),
        ],
    )


# ── LangChain chat model (for deepagents) ──────────────────────────────────

def get_langchain_chat_model(temperature: float = 0.7, max_tokens: int = DEFAULT_MAX_TOKENS):
    """Return a LangChain BaseChatModel configured for the active LLM provider.

    Used by Lab 15 (deepagents). Requires ``langchain-openai`` for the
    Ollama / Azure / Gemini-AI-Studio paths; ``langchain-google-genai`` (a
    transitive dep of deepagents) for account-bound Gemini keys; and
    ``langchain-aws`` (optional) for Bedrock.
    """
    from langchain_openai import ChatOpenAI

    provider = get_provider()
    if provider == "ollama":
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return ChatOpenAI(
            model=MODEL,
            base_url=f"{base}/v1",
            api_key="ollama",
            temperature=temperature,
            max_tokens=max_tokens,
        )
    if provider == "azure":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_deployment=MODEL,
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview"),
            temperature=temperature,
            max_tokens=max_tokens,
        )
    if provider == "gcp":
        api_key = os.environ["GEMINI_API_KEY"]
        if api_key.startswith("AIza"):
            return ChatOpenAI(
                model=MODEL,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                api_key=api_key,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=MODEL,
            google_api_key=api_key,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
    if provider == "aws":
        from langchain_aws import ChatBedrockConverse

        return ChatBedrockConverse(
            model_id=MODEL,
            region_name=os.getenv("AWS_REGION", "us-east-1"),
            temperature=temperature,
            max_tokens=max_tokens,
        )
    return ChatOpenAI(model=MODEL, temperature=temperature, max_tokens=max_tokens)


# ── Raw LLM calls (for LangGraph nodes) ────────────────────────────────────

def call_llm(
    messages: list[dict],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.7,
) -> tuple[str, dict]:
    """Call the LLM via the unified client.  Returns (content, usage_dict)."""
    response = llm_client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    content = response.choices[0].message.content or ""
    usage = {
        "input": response.usage.prompt_tokens if response.usage else 0,
        "output": response.usage.completion_tokens if response.usage else 0,
    }
    return content, usage


def _messages_for_langfuse(messages: list[dict]) -> list[dict]:
    """Convert Ollama-native image messages to OpenAI vision format for Langfuse.

    Ollama native API uses ``"images": [base64]`` on messages, but Langfuse only
    renders media previews for the OpenAI ``image_url`` content-part format.
    This converts messages for *logging only* — the actual API call still uses
    the native format.
    """
    converted = []
    for msg in messages:
        if "images" in msg and msg["images"]:
            parts = [{"type": "text", "text": msg.get("content", "")}]
            for img_b64 in msg["images"]:
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                })
            converted.append({"role": msg["role"], "content": parts})
        else:
            converted.append(msg)
    return converted


@observe(as_type="generation")
def traced_llm_call(
    messages: list[dict],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.7,
) -> str:
    """Langfuse-traced LLM call — logs input, output, model, and token usage."""
    langfuse.update_current_generation(
        input=_messages_for_langfuse(messages),
        model=MODEL,
        metadata={"provider": get_provider()},
    )
    content, usage = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content, usage_details=usage)
    return content


# ── Scoring ─────────────────────────────────────────────────────────────────

def score_trace(name: str, value, *, data_type: str = "NUMERIC", comment: str | None = None):
    """Attach a score to the current Langfuse trace."""
    kwargs: dict = dict(
        trace_id=langfuse.get_current_trace_id(),
        name=name,
        value=value,
        data_type=data_type,
    )
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# ── Display ─────────────────────────────────────────────────────────────────

def print_header(lab_num: int, title: str, framework: str):
    print("=" * 70)
    print(f"  Lab {lab_num:02d}: {title}")
    print(f"  Framework: {framework}  |  Model: {MODEL}  |  Provider: {get_provider()}")
    print("=" * 70)


def print_result(label: str, text: str, max_len: int = 300):
    display = text[:max_len] + ("..." if len(text) > max_len else "")
    print(f"\n  [{label}] {display}")


def print_footer():
    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)


# ── Timing ──────────────────────────────────────────────────────────────────

class Timer:
    """Simple context-manager timer."""

    def __init__(self, label: str = ""):
        self.label = label
        self.elapsed = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self._start
        if self.label:
            print(f"  [{self.label}] {self.elapsed:.2f}s")
