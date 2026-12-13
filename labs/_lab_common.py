"""
Shared utilities for all agentic architecture lab scripts.

Provides model configuration for four frameworks:
  - Pydantic AI   (Agent + OpenAIChatModel + OpenAIProvider)
  - LangGraph     (StateGraph with raw LLM calls via llm_client)
  - smolagents    (ToolCallingAgent + OpenAIModel)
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
from llm_client import get_llm_client, get_model, get_provider, workshop_ui  # noqa: E402
from model_config import endpoint, vision_messages  # noqa: E402

langfuse = get_client()
MODEL = get_model()
llm_client = get_llm_client()

# Default model settings — high max_tokens avoids empty responses from
# reasoning models (Qwen 3.5, Gemma 4) whose thinking phase can exhaust
# a small token budget before producing visible content.
DEFAULT_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))
DEFAULT_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))


# ── Pydantic AI ─────────────────────────────────────────────────────────────

def get_pydantic_model():
    """Return a pydantic-ai model configured for the active LLM provider."""
    from pydantic_ai.models.openai import OpenAIChatModel

    from pydantic_ai.providers.openai import OpenAIProvider
    from openai import AsyncOpenAI

    if get_provider() == "azure":
        from openai import AsyncAzureOpenAI
        client = AsyncAzureOpenAI(azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                                  api_version=os.environ["AZURE_OPENAI_API_VERSION"],
                                  api_key=os.environ["AZURE_OPENAI_API_KEY"])
        return OpenAIChatModel(MODEL, provider=OpenAIProvider(openai_client=client))
    config = endpoint()
    client = AsyncOpenAI(**config.client_options)
    return OpenAIChatModel(MODEL, provider=OpenAIProvider(openai_client=client),
                           settings={**pydantic_model_settings(), **config.request_options})


def get_pydantic_model_multimodal():
    return get_pydantic_model()


def pydantic_model_settings(max_tokens: int = DEFAULT_MAX_TOKENS, temperature: float = DEFAULT_TEMPERATURE):
    """Return a dict suitable for Agent(..., model_settings=...) or run_sync(model_settings=...)."""
    from pydantic_ai import ModelSettings

    return ModelSettings(max_tokens=min(DEFAULT_MAX_TOKENS, max_tokens), temperature=temperature)


# ── smolagents ──────────────────────────────────────────────────────────────

def get_smolagents_model():
    """Return a smolagents model configured for the active LLM provider."""
    from smolagents import OpenAIModel

    config = endpoint()
    return OpenAIModel(model_id=MODEL, api_base=config.url, api_key=config.key,
                       client_kwargs={"timeout": config.timeout, "max_retries": config.retries},
                       max_tokens=DEFAULT_MAX_TOKENS, temperature=DEFAULT_TEMPERATURE,
                       **config.request_options)


# ── Google ADK ──────────────────────────────────────────────────────────────

def get_adk_model():
    """Return a google-adk LiteLlm model wired to the active LLM provider.

    ADK wraps any OpenAI-compatible endpoint through LiteLlm, so the same
    Ollama / Azure / GCP / AWS switch from llm_client.py can be honored.
    """
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    from google.adk.models.lite_llm import LiteLlm

    provider = get_provider()
    if provider in {"openai", "gcp", "ollama"}:
        config = endpoint()
        return LiteLlm(model=f"openai/{MODEL}", api_base=config.url, api_key=config.key,
                       timeout=config.timeout, num_retries=config.retries,
                       temperature=DEFAULT_TEMPERATURE, max_tokens=DEFAULT_MAX_TOKENS, **config.request_options)
    if provider == "azure":
        return LiteLlm(
            model=f"azure/{MODEL}",
            api_base=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
        )
    if provider == "aws":
        return LiteLlm(model=f"bedrock/{MODEL}")
    raise ValueError(f"Unsupported ADK provider {provider}")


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

def get_langchain_chat_model(temperature: float = DEFAULT_TEMPERATURE, max_tokens: int = DEFAULT_MAX_TOKENS):
    """Use chat completions for compatible servers, including the Deep Agents harness."""
    from langchain_openai import ChatOpenAI

    provider = get_provider()
    if provider in {"openai", "gcp", "ollama"}:
        config = endpoint()
        return ChatOpenAI(model=MODEL, **config.client_options, **config.request_options,
                          use_responses_api=False, temperature=temperature, max_tokens=max_tokens)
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
    if provider == "aws":
        from langchain_aws import ChatBedrockConverse

        return ChatBedrockConverse(
            model_id=MODEL,
            region_name=os.getenv("AWS_REGION", "us-east-1"),
            temperature=temperature,
            max_tokens=max_tokens,
        )
    raise ValueError(f"Unsupported LangChain provider {provider}")


# ── Raw LLM calls (for LangGraph nodes) ────────────────────────────────────

def call_llm(
    messages: list[dict],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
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


@observe(as_type="generation")
def traced_llm_call(
    messages: list[dict],
    *,
    images: list[str] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
) -> str:
    """Langfuse-traced LLM call — logs input, output, model, and token usage."""
    if images:
        messages = [*messages[:-1], {**messages[-1], "images": images}]
    langfuse.update_current_generation(
        input=vision_messages(messages),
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
    print("  Done! Open Langfuse -> Tracing to see results.")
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
