---
name: langfuse-adk
description: Guide for integrating Google ADK (Agent Development Kit) with Langfuse observability. Covers LlmAgent + LiteLlm + InMemoryRunner setup across providers (Ollama, Gemini, Azure, Bedrock), plain-function tool patterns, async event-loop wrapping, multimodal Content/Part/Blob, and known pitfalls. Use when adding Langfuse to a google-adk project or debugging trace issues.
allowed-tools: Read, Grep, Glob, Bash(pip *, python *), WebFetch(domain:langfuse.com,domain:google.github.io,domain:ai.google.dev)
---

# Google ADK + Langfuse Integration Guide

For core Langfuse SDK v4 usage (tracing, scores, sessions, prompts, cost tracking, pitfalls), see the **langfuse-setup** skill. This guide covers ADK-specific integration patterns.

---

## 1. How It Works

Google ADK (PyPI: `google-adk>=1.31.0,<2`) is a production-grade agent runner built around:

- **`LlmAgent`** — the agent definition (name, model, instruction, tools)
- **`LiteLlm`** — multi-provider model wrapper (Ollama, Gemini, Azure, Bedrock) routed by a prefix on the `model` string
- **`InMemoryRunner`** — async event-stream executor that iterates the agent loop

ADK **emits OpenTelemetry spans** for LiteLLM generations. Langfuse SDK v4 registers an in-process OTEL `TracerProvider` when `get_client()` is called, so those spans flow straight into Langfuse without any collector in between. The outer call (agent boundary) is wrapped with `@observe(name=..., as_type="agent")` so Langfuse has a clean root observation for the trace.

```
ADK agent (LiteLlm generations → OTEL spans)
  → Langfuse SDK (in-process TracerProvider)
  → Langfuse API (HTTP)
```

```python
from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()  # registers the in-process OTEL TracerProvider
```

ADK has **no native synchronous runner** — `InMemoryRunner.run_async()` returns an `AsyncIterator[Event]`. All sync lab code uses a helper (`run_adk_agent_sync`) that wraps the coroutine in `asyncio.run()`.

---

## 2. Model Setup by Provider

ADK wraps any LiteLLM-supported provider. The `model` argument **must include the provider prefix** — otherwise LiteLLM defaults to OpenAI routing and fails with auth errors.

### Ollama (local)

```python
from google.adk.models.lite_llm import LiteLlm

model = LiteLlm(
    model="ollama_chat/gemma4:e2b",      # prefix is mandatory
    api_base="http://localhost:11434",
)
```

### Google Gemini

```python
import os
from google.adk.models.lite_llm import LiteLlm

os.environ["GEMINI_API_KEY"] = "..."     # or read from .env
model = LiteLlm(model="gemini/gemini-2.0-flash")
```

### Azure OpenAI

```python
import os
from google.adk.models.lite_llm import LiteLlm

os.environ["AZURE_API_KEY"] = "..."
os.environ["AZURE_API_BASE"] = "https://<resource>.openai.azure.com"
os.environ["AZURE_API_VERSION"] = "2024-06-01"
model = LiteLlm(model="azure/gpt-4o")
```

### Amazon Bedrock

```python
from google.adk.models.lite_llm import LiteLlm

model = LiteLlm(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")
# Reads AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION_NAME from env
```

This repo exposes `get_adk_model()` in `labs/_lab_common.py` that resolves the right provider and prefix from the active `LLM_PROVIDER` + `*_MODEL` env vars.

---

## 3. Tools — The Critical Details

ADK takes **naked Python functions** as tools. Do **not** decorate with `@tool` (that's a smolagents convention — ADK can't introspect the wrapper and silently becomes a text-only agent).

### Google-style docstring is required

ADK reads the docstring's `Args:` block to build the tool's JSON parameter schema. Without it, parameters have no descriptions and the model may skip the tool or hallucinate arguments.

```python
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression like '15/100 * 2500'.

    Args:
        expression: A Python math expression to evaluate.

    Returns:
        The result of the calculation or an error message.
    """
    try:
        allowed = {"abs": abs, "round": round, "min": min, "max": max, "pow": pow}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"
```

Pattern:
1. First docstring line — concise description of what the tool does
2. `Args:` block — one line per parameter
3. Function returns a string — becomes the agent's observation
4. Type-hint every parameter: `str`, `int`, `float`, `bool`, `list`

### Tools that make LLM calls

Tools can call other LLMs for sub-tasks. Use `@observe(as_type="generation")` on the sub-call (via `traced_llm_call()`) for Langfuse tracking:

```python
def verify_claim(claim: str, evidence: str) -> str:
    """Verify a claim against evidence using an LLM.

    Args:
        claim: The claim to verify.
        evidence: The evidence to check against.
    """
    return traced_llm_call([
        {"role": "system", "content": "Verify this claim against the evidence."},
        {"role": "user", "content": f"Claim: {claim}\nEvidence: {evidence}"},
    ])
```

---

## 4. Agent Setup

```python
from google.adk.agents import LlmAgent

agent = LlmAgent(
    name="researcher",
    model=model,
    instruction="Answer user questions using search_facts and verify_claim tools.",
    tools=[search_facts, verify_claim],
)
```

| Parameter | Description | Typical value |
|-----------|-------------|---------------|
| `name` | Agent identifier | snake_case string |
| `model` | A `LiteLlm` instance | required |
| `instruction` | System prompt / agent instructions | required |
| `tools` | List of plain Python functions | list of callables |

ADK has no `max_steps` equivalent — the agent loops until the model produces a final response. Use carefully-crafted instructions and tool return values to guide termination.

---

## 5. Running the Agent (Sync Wrapper)

`InMemoryRunner.run_async()` returns `AsyncIterator[Event]`. You must iterate events and collect the final response yourself. This repo uses a helper:

```python
import asyncio
from google.adk.runners import InMemoryRunner
from google.genai import types

def run_adk_agent_sync(agent, text, *, app_name):
    runner = InMemoryRunner(agent=agent, app_name=app_name)

    async def _run():
        session = await runner.session_service.create_session(
            app_name=app_name, user_id="lab-user"
        )
        content = types.Content(role="user", parts=[types.Part(text=text)])
        out = ""
        async for ev in runner.run_async(
            user_id="lab-user",
            session_id=session.id,
            new_message=content,
        ):
            if ev.is_final_response() and ev.content and ev.content.parts:
                out = "".join(p.text for p in ev.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())
```

**Always create the session first** (`await runner.session_service.create_session(...)`) before calling `run_async`. Passing a nonexistent `session_id` raises `SessionNotFound`.

---

## 6. Tracing Patterns

### Custom trace hierarchy with @observe

On top of ADK's OTEL-emitted generation spans, wrap the outer call:

```python
@observe(name="adk-agent", as_type="agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-use", "framework": "google-adk"},
    )

    result = run_adk_agent_sync(agent, query, app_name="my-app")

    langfuse.update_current_span(output=result)
    return result
```

### Propagating context

```python
with propagate_attributes(
    tags=["tool-use", "google-adk"],
    metadata={"pattern": "tool-use"},
    user_id="alice",
    session_id="sess-1",
):
    answer = answer_query(query)
langfuse.flush()
```

### Trace tree structure

| Layer | Source | as_type | Method |
|-------|--------|---------|--------|
| **Root span** | `@observe(name=..., as_type="agent")` or `"chain"` | agent / chain | `update_current_span()`, `score_current_trace()` |
| **Agent loop** | Not directly traced by ADK (no event → span mapping yet) | — | — |
| **Tool calls** | Trace manually with `@observe(as_type="tool")` inside the tool body if desired | tool | Optional |
| **LLM generations** | Auto-traced by LiteLLM's OTEL passthrough | generation | Automatic |
| **Scores** | `create_score(...)` | — | Quality metrics |

> **Note:** Because ADK's event loop doesn't emit spans per step, the trace tree is flatter than smolagents/Pydantic AI. If you need per-tool spans, decorate the tool function body with `@observe(as_type="tool")`.

---

## 7. Multimodal (Images / OCR)

ADK multimodal input is a `types.Content` with mixed `Part` objects:

```python
from google.genai import types

def adk_image_content(prompt_text: str, img_bytes: bytes, mime_type: str = "image/jpeg") -> types.Content:
    return types.Content(
        role="user",
        parts=[
            types.Part(text=prompt_text),
            types.Part(inline_data=types.Blob(data=img_bytes, mime_type=mime_type)),
        ],
    )

content = adk_image_content("Extract fields from this invoice.", img_bytes)
# Pass via runner.run_async(new_message=content)
```

**Do not** use OpenAI-style `image_url` payloads — ADK silently drops to text-only calls. Supported `mime_type`: `image/jpeg`, `image/png`, `image/webp`.

---

## 8. Scoring Traces

```python
from labs._lab_common import score_trace

# NUMERIC score inside @observe-wrapped function
score_trace("tool-usage", 1.0 if tools_used else 0.0)
score_trace("tool-count", float(len(tools_used)))

# BOOLEAN score
score_trace(
    "routing-accuracy",
    is_correct,
    data_type="BOOLEAN",
    comment=f"Routed to '{route}', expected '{expected}'",
)
```

---

## 9. Pattern Tips

### Pipeline via tool orchestration

ADK has no native pipeline abstraction. Encode ordering in the `instruction` and in tool docstrings:

```python
agent = LlmAgent(
    name="feedback_pipeline",
    model=model,
    instruction=(
        "Process customer feedback in three steps: "
        "1) call extract_issues with the raw feedback. "
        "2) call classify_feedback with the feedback and extracted issues. "
        "3) call write_summary with all prior outputs."
    ),
    tools=[extract_issues, classify_feedback, write_summary],
)
```

### Routing via tool selection

Define handler tools with descriptive docstrings — the agent routes by selecting the appropriate tool based on the docstring's first line.

### A2A / MCP integration

ADK has experimental first-party MCP support (`MCPToolset`), but the labs use **plain functions calling `fastmcp.Client`** to stay consistent with the smolagents pattern and to avoid coupling to ADK's experimental API. Same applies to A2A — the A2A client is called directly from inside a plain tool function.

---

## 10. Known Pitfalls

### Calling `run_sync` raises AttributeError

ADK has no synchronous runner. Always wrap `run_async()` in `asyncio.run()` (or use `nest_asyncio` inside a Jupyter kernel).

### Missing LiteLlm provider prefix → OpenAI auth error

`LiteLlm(model="gemma4:e2b", api_base=...)` silently routes to OpenAI. Always prefix: `ollama_chat/`, `gemini/`, `azure/`, `bedrock/`.

### Applying `@tool` decorator breaks ADK introspection

`@tool` is a smolagents decorator. ADK takes naked functions — a decorated wrapper can't be introspected for parameter schema and the agent silently runs without the tool.

### Multimodal as OpenAI `image_url` → text-only call

Use `types.Content(parts=[Part(text=...), Part(inline_data=Blob(data=bytes, mime_type=...))])`. An OpenAI-style `{"type": "image_url", ...}` payload is silently ignored.

### Missing `Args:` block → bad tool schema

ADK reads Google-style docstrings. Without `Args:`, parameters have no descriptions and model tool-calling quality drops sharply.

### SessionNotFound at `run_async`

`await runner.session_service.create_session(...)` must run **before** `run_async`. Store the returned `session.id` and pass it in.

### Event generator must be drained inside the async context

Consuming only partial events (breaking early) can leave the runner in an undefined state. Always iterate until the stream ends or `ev.is_final_response()` matches, and return from the async function normally.
