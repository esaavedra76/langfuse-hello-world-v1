# Google ADK Framework Guide

Google's **Agent Development Kit** (ADK) is Google's production-grade agent framework that powers Gemini/Vertex AI agents. It centers on the `LlmAgent` abstraction: a model, an instruction prompt, and a set of plain Python functions that the model may call as tools. ADK's runner drives the reason-act-observe loop natively — you do not write the orchestration yourself.

This repo uses ADK **1.31.0+** with **LiteLlm** for multi-provider routing (Ollama / Azure OpenAI / Google GenAI / AWS Bedrock) and **Langfuse v4** for observability.

## Overview

Key building blocks in ADK:

| Concept | What it is |
|---|---|
| `google.adk.agents.LlmAgent` | The agent. You give it a name, model, instruction, and tools. |
| `google.adk.models.lite_llm.LiteLlm` | Thin adapter that routes ADK to any LiteLLM-supported provider. |
| `google.adk.runners.InMemoryRunner` | The runner that drives the agent loop (async generator of events). |
| `google.genai.types.Content / Part / Blob` | The input/output message shape (supports multimodal image parts). |
| Plain Python functions | Tools. The function signature and docstring ARE the tool schema. |

Why ADK?

- **Google-native**: first-class Gemini and Vertex AI integration.
- **Production-aware**: InMemoryRunner and production (Vertex/agent-engine) runners share one API.
- **Multimodal out of the box**: `types.Blob` lets you pass images alongside text.
- **Simple tool contract**: define a function, ADK derives the schema from its signature + docstring.

Why not ADK?

- The async event-generator API is less ergonomic than `agent.run(...)` in smolagents or `LlmAgent.run_sync` in Pydantic AI. We wrap it in `run_adk_agent_sync()` (see `labs/_lab_common.py`).
- No native retrieval/memory abstractions — compose your own, as in the RAG labs.

## Installation & Setup

```toml
# pyproject.toml
dependencies = [
    "google-adk>=1.31.0,<2",
    "litellm>=1.80.0",
    # ... plus langfuse, nest-asyncio, etc.
]
```

Install with `uv sync --extra google-adk --reinstall`. ADK cannot share a venv with Pydantic AI / LangGraph / smolagents — `google-adk` pins `opentelemetry-sdk<1.39` while the others require `>=1.39`. The `--reinstall` flag guarantees a clean switch; see the [README install section](../README.md#2-install-python-dependencies) for the full framework-switching workflow.

**Environment variables** (select one provider):

```bash
# Ollama (default in this repo)
export LLM_PROVIDER=ollama
export OLLAMA_MODEL=qwen3:4b
export OLLAMA_BASE_URL=http://localhost:11434

# GCP Gemini
export LLM_PROVIDER=gcp
export GEMINI_MODEL=gemini-2.5-flash
export GEMINI_API_KEY=...

# Azure OpenAI
export LLM_PROVIDER=azure
export AZURE_MODEL=gpt-4o-mini
export AZURE_API_KEY=...
export AZURE_API_BASE=https://...openai.azure.com
export AZURE_API_VERSION=2024-08-01-preview

# AWS Bedrock
export LLM_PROVIDER=aws
export BEDROCK_MODEL=anthropic.claude-3-5-sonnet-20240620-v1:0
# + AWS credentials resolved via boto3
```

## Configuring the Model

### Via the shared helper (recommended)

Every ADK lab calls `get_adk_model()` from `labs/_lab_common.py`. It resolves `LLM_PROVIDER` and returns a `LiteLlm` configured for that provider:

```python
from labs._lab_common import get_adk_model
model = get_adk_model()  # LiteLlm instance
```

### Manual construction

```python
from google.adk.models.lite_llm import LiteLlm

# Ollama
model = LiteLlm(model="ollama_chat/qwen3:4b", api_base="http://localhost:11434")

# GCP Gemini
model = LiteLlm(model="gemini/gemini-2.5-flash", api_key="...")

# Azure OpenAI
model = LiteLlm(
    model="azure/gpt-4o-mini",
    api_base="https://<resource>.openai.azure.com",
    api_key="...",
    api_version="2024-08-01-preview",
)

# AWS Bedrock
model = LiteLlm(model="bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0")
```

The `ollama_chat/` prefix is important — it routes through LiteLLM's chat endpoint with proper tool-calling support.

## Core Concepts

### Tools are plain Python functions

Unlike smolagents' `@tool` decorator or Pydantic AI's `@agent.tool`, ADK accepts **naked Python functions** as tools. The function signature + Google-style docstring ARE the tool schema.

```python
def search_facts(query: str) -> str:
    """Search the fact database for relevant information.

    Args:
        query: A keyword like 'python', 'docker', or 'rust'.

    Returns:
        Matching facts, one per line, or a not-found message.
    """
    ...
```

Requirements:

- **Type-annotated parameters** — ADK maps these to the tool's JSON schema.
- **Google-style `Args:` section** — used for parameter descriptions.
- **Return type of `str`** (usually) — return JSON-encoded strings for structured output.

No decorator; just pass the function into the `LlmAgent(tools=[...])` list.

### `LlmAgent`

```python
from google.adk.agents import LlmAgent

agent = LlmAgent(
    name="research_assistant",      # Used in session/trace metadata
    model=model,                    # LiteLlm instance
    instruction="You are ...",      # System prompt
    tools=[calculator, knowledge_lookup, text_analyzer],
)
```

### Running the agent

ADK's runner is async and event-based. Each call streams `Event` objects representing model responses, tool calls, and tool results. We consume until the final response event:

```python
import asyncio
from google.adk.runners import InMemoryRunner
from google.genai import types

async def run(agent, prompt: str, *, app_name: str = "lab") -> str:
    runner = InMemoryRunner(agent=agent, app_name=app_name)
    session = await runner.session_service.create_session(app_name=app_name, user_id="lab-user")
    content = types.Content(role="user", parts=[types.Part(text=prompt)])
    out = ""
    async for event in runner.run_async(
        user_id="lab-user",
        session_id=session.id,
        new_message=content,
    ):
        if event.is_final_response() and event.content and event.content.parts:
            out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
    return out

result = asyncio.run(run(agent, "Verify this claim: ..."))
```

In this repo, `run_adk_agent_sync(agent, prompt, app_name=...)` in `_lab_common.py` wraps exactly this boilerplate, and handles nested event loops (Jupyter) via `nest_asyncio`.

### Multimodal input

For OCR and other image tasks, pass a `types.Blob` in the content parts:

```python
from google.genai import types

content = types.Content(
    role="user",
    parts=[
        types.Part(text="Extract all structured data from this document."),
        types.Part(inline_data=types.Blob(data=img_bytes, mime_type="image/jpeg")),
    ],
)
```

`labs/_lab_common.py` exposes `adk_image_content(prompt_text, img_bytes)` as a shortcut; it's used throughout lab 01–04 OCR variants.

### Inspecting events

Every step the agent takes emits an event. To observe tool calls, iterate events without filtering to `is_final_response()`:

```python
async for event in runner.run_async(...):
    if event.content and event.content.parts:
        for part in event.content.parts:
            if part.function_call:
                print(f"Tool call: {part.function_call.name}({part.function_call.args})")
            if part.function_response:
                print(f"Tool result: {part.function_response.response}")
            if part.text:
                print(f"Model text: {part.text[:100]}")
```

## Langfuse Integration Deep Dive

### How it works

ADK does not have native Langfuse integration. We trace it the same way we trace any Python code:

1. Wrap the agent entry function with `@observe(name=..., as_type="agent")`.
2. Call `langfuse.update_current_span(input=..., output=..., metadata=...)` at the start and end of the function.
3. Wrap tool-internal LLM calls with `traced_llm_call()` — each becomes a generation span.
4. Use `propagate_attributes(tags=[...], metadata={...})` to tag the trace tree.

```python
from labs._lab_common import langfuse, observe, propagate_attributes, score_trace

@observe(name="react-agent", as_type="agent")
def check_claim(claim: str, expected: bool) -> dict:
    langfuse.update_current_span(
        input=claim,
        metadata={"pattern": "react", "framework": "google-adk"},
    )
    output = run_adk_agent_sync(agent, f"Verify: {claim}", app_name="lab06-react")
    langfuse.update_current_span(output=output)
    score_trace("verification-accuracy", output == expected, data_type="BOOLEAN")
    return {"output": output}
```

### Tracing LLM calls inside tools

When a tool itself calls an LLM (e.g. Lab 06's `verify_claim`, Lab 07's `compare_items`, Lab 08's `evaluate_relevance`), wrap that sub-call with `traced_llm_call`:

```python
def verify_claim(claim: str, evidence: str) -> str:
    """Verify a claim against evidence."""
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab06_verify_claim.txt")},
        {"role": "user", "content": f"Claim: {claim}\nEvidence: {evidence}"},
    ])
```

This produces a nested generation span under the tool call, visible in the Langfuse trace tree.

### Scoring traces

```python
# Boolean
score_trace("verification-accuracy", correct, data_type="BOOLEAN",
            comment=f"Verdict={verdict}, expected={expected}")

# Numeric
score_trace("rerank-precision", precision, comment=f"Expected: {expected_ids}")
```

### What you see in Langfuse

- **Root span**: `check_claim` (observed as `agent`).
- **Nested spans**: any LLM call made from within tools is a `generation` child.
- **Metadata**: pattern, framework, model, latency, pass/fail flags.
- **Scores**: attached to the trace, searchable/filterable.

## Pattern Examples from the Labs

### Lab 01 — Pipeline via Sequential LlmAgent Calls

ADK does not have a built-in pipeline construct like LangGraph's `StateGraph`. A pipeline in ADK is a sequence of single-turn calls, each to a dedicated specialist agent:

```python
summarizer = LlmAgent(name="summarizer", model=model, instruction=SUMMARIZE_PROMPT)
sentiment  = LlmAgent(name="sentiment",  model=model, instruction=SENTIMENT_PROMPT)
keywords   = LlmAgent(name="keywords",   model=model, instruction=KEYWORDS_PROMPT)

summary   = run_adk_agent_sync(summarizer, text, app_name="lab01-summary")
polarity  = run_adk_agent_sync(sentiment, text, app_name="lab01-sentiment")
keyw      = run_adk_agent_sync(keywords, text, app_name="lab01-keywords")
```

Each step becomes its own nested span in Langfuse via `@observe`-decorated callers.

### Lab 02 — Router via LlmAgent with a single classify tool

The router asks the LLM to call `route_to(category)` once. The returned category string determines which downstream specialist agent handles the full query.

### Lab 03 — Parallelization with `asyncio.gather`

`run_adk_agent_sync` runs one agent end-to-end. For true parallelism, drop to the coroutine level:

```python
async def _run_one(agent, prompt, app):
    runner = InMemoryRunner(agent=agent, app_name=app)
    session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
    content = types.Content(role="user", parts=[types.Part(text=prompt)])
    out = ""
    async for ev in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
        if ev.is_final_response() and ev.content and ev.content.parts:
            out = "".join(p.text for p in ev.content.parts if getattr(p, "text", None))
    return out

# Run three specialist evaluations in parallel
summary, sentiment, keywords = asyncio.run(asyncio.gather(
    _run_one(summary_agent, text, "lab03-summary"),
    _run_one(sentiment_agent, text, "lab03-sentiment"),
    _run_one(keyword_agent, text, "lab03-keywords"),
))
```

### Lab 04 — Evaluator-Optimizer Loop (multimodal OCR)

```python
extractor = LlmAgent(name="extractor", model=model, instruction=EXT_PROMPT)
evaluator = LlmAgent(name="evaluator", model=model, instruction=EVAL_PROMPT)
optimizer = LlmAgent(name="optimizer", model=model, instruction=OPT_PROMPT)

for i in range(MAX_ITERATIONS):
    extraction = run_adk_agent_sync(extractor, adk_image_content("Extract...", img_bytes), app_name="lab04-extractor")
    eval_result = run_adk_agent_sync(evaluator, f"Extraction:\n{extraction}", app_name="lab04-evaluator")
    if _parse_overall(eval_result) >= QUALITY_THRESHOLD:
        break
    extraction = run_adk_agent_sync(
        optimizer,
        adk_image_content(f"Previous:\n{extraction}\nFeedback:\n{eval_result}", img_bytes),
        app_name="lab04-optimizer",
    )
```

### Lab 05 — Tool Use via MCP-backed Functions

Tools are plain Python functions that proxy to an MCP server using `fastmcp.Client`:

```python
from fastmcp import Client
import asyncio

def calculator(expression: str) -> str:
    """Evaluate a math expression.

    Args:
        expression: Python-syntax math expression.
    """
    async def _do():
        async with Client(MCP_URL) as c:
            result = await c.call_tool("calculator", {"expression": expression})
            return "\n".join(x.text for x in result.content if hasattr(x, "text"))
    return asyncio.run(_do())

agent = LlmAgent(
    name="research_assistant",
    model=model,
    instruction="You are a research assistant. Use tools; never guess.",
    tools=[calculator, knowledge_lookup, text_analyzer],
)
```

ADK ships an experimental `MCPToolset` that can attach an MCP server directly — we avoid it in this repo for consistency across frameworks and to keep the tool signatures explicit.

### Lab 06 — ReAct (Native)

ADK's `LlmAgent` loop IS a ReAct loop. Just give it tools and a system prompt that describes the reason-act-observe cycle:

```python
agent = LlmAgent(
    name="react_agent",
    model=model,
    instruction=load_prompt("lab06_react_factcheck.txt"),
    tools=[search_facts, verify_claim],
)
output = run_adk_agent_sync(agent, f"Verify this claim: {claim}", app_name="lab06-react")
```

### Lab 07 — Planning Agent

The plan-then-execute pattern is just a system prompt that asks the model to output a plan first, then execute each step with tools. No special ADK construct is needed.

### Lab 08 — RAG Agent

Two tools — `search_documents` (BM25) and `evaluate_relevance` (LLM-scored). The agent loop handles the retrieve-evaluate-refine cycle naturally.

### Labs 12–14 — A2A Agents

The coordinator is an ADK `LlmAgent` with tools that call out to the remote A2A server via `A2AClient` (HTTP). Specialists register their Agent Cards on the server; the coordinator discovers them, routes subtasks, and synthesizes results.

## Production Notes

### Vertex AI / agent-engine

For production, swap `InMemoryRunner` for the Vertex AI agent-engine runner. The agent definition is unchanged — only the runner and session service differ. LiteLlm can be replaced with the Vertex AI Gemini model directly for lower latency.

### Session state

`InMemoryRunner.session_service.create_session(...)` gives you a per-request session. For persistent, multi-turn conversations use the Vertex session service backed by Firestore / CloudSQL.

### Error handling

ADK surfaces tool errors as function-response events with error payloads — the model sees the error text and can retry or change strategy. Catch at the Python layer only for infrastructure errors (network, credentials).

## Thinking Models

Some Ollama thinking models (e.g. `qwen3`) emit `<think>...</think>` tokens that cause tool-call parsing issues. We bypass this via `think: False` in Ollama options inside `traced_llm_call`. If you see garbled tool-call JSON, check that thinking is disabled.

## Tips & Best Practices

- **Keep tools small and stringly-typed.** Return a plain `str` (JSON-encoded if structured). Don't return Pydantic models — LiteLlm round-trips everything as JSON anyway.
- **Docstrings matter.** `Args:` is not optional — it becomes the parameter description in the tool schema. Without it, the model may guess wrong types.
- **Use unique `app_name` per logical call.** It shows up in Langfuse metadata and helps filter traces.
- **Always `await session_service.create_session(...)` — never reuse a session across unrelated tasks.** Session state leaks otherwise.
- **Prefer `get_adk_model()`** in labs — it centralizes provider switching.
- **For multimodal OCR, keep images under ~2 MB per request** — inline_data can bloat the request body.
- **Wrap sub-LLM calls from inside tools with `traced_llm_call`** so they appear as proper generation spans, not opaque tool output.
- **Use `run_adk_agent_sync` unless you explicitly need parallelism.** Dropping to `asyncio.gather` is only needed for Lab 03-style fan-out.

## Quick-Start: Your First ADK Agent in 5 Minutes

```python
import os, asyncio, sys
from dotenv import load_dotenv
load_dotenv()

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

# 1. Tool — a plain function with type hints and Google-style docstring
def add(a: int, b: int) -> str:
    """Add two integers.

    Args:
        a: First number.
        b: Second number.
    """
    return str(a + b)

# 2. Model
model = LiteLlm(
    model=f"ollama_chat/{os.getenv('OLLAMA_MODEL', 'qwen3:4b')}",
    api_base=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
)

# 3. Agent
agent = LlmAgent(
    name="math_tutor",
    model=model,
    instruction="You are a math tutor. Use the add tool for calculations.",
    tools=[add],
)

# 4. Run
async def main():
    runner = InMemoryRunner(agent=agent, app_name="quickstart")
    session = await runner.session_service.create_session(app_name="quickstart", user_id="me")
    content = types.Content(role="user", parts=[types.Part(text="What is 7 + 35?")])
    async for event in runner.run_async(user_id="me", session_id=session.id, new_message=content):
        if event.is_final_response() and event.content and event.content.parts:
            print("".join(p.text for p in event.content.parts if getattr(p, "text", None)))

asyncio.run(main())
```

## Common Pitfalls & Fixes

| Problem | Cause | Fix |
|---|---|---|
| `RuntimeError: This event loop is already running` | Calling `asyncio.run` inside Jupyter or another async context | Use `run_adk_agent_sync` — it falls back to `nest_asyncio` |
| Tool never gets called | Missing `Args:` section in docstring | Add Google-style `Args:` section with each parameter |
| `litellm.UnsupportedParamsError` for Ollama | Using `ollama/` prefix instead of `ollama_chat/` | Use `ollama_chat/<model>` for chat completions with tool use |
| Garbled tool-call JSON | Thinking model emitting `<think>...</think>` tokens | Ensure `think: False` in Ollama options (already default in `_lab_common`) |
| Empty final output | Filtered to `is_final_response()` but agent produced only tool events | Check `event.content.parts` — may include function_call/function_response only |
| `ValidationError: Content requires parts` | Passing empty string to `types.Content` | Always wrap text with `types.Part(text=...)` |

## Comparison with Other Frameworks

| Aspect | ADK | LangGraph | smolagents | Pydantic AI |
|---|---|---|---|---|
| Tool registration | Plain function | Graph node + typed state | `@tool` decorator | `@agent.tool` decorator |
| Loop driver | InMemoryRunner (async events) | StateGraph compile + invoke | `ToolCallingAgent.run` | `LlmAgent.run_sync` |
| Multi-agent | Separate `LlmAgent` instances | Same graph with branches | Separate agents | Separate agents |
| Multimodal | `types.Blob` in `Content.parts` | Custom input in state | Image URL in prompt | `ImageUrl` / `BinaryContent` |
| Best fit | Production (Vertex AI) | Stateful workflows | Rapid prototyping | Type-safe agents |

## See Also

- Upstream docs: https://google.github.io/adk-docs
- PyPI: https://pypi.org/project/google-adk/
- `labs/_lab_common.py` — `get_adk_model`, `run_adk_agent_sync`, `adk_image_content` helpers
- `docs/agentic-framework-comparison.md` — side-by-side comparison of all four frameworks
- `docs/agentic-architectures-reference.md` — which ADK primitives implement each pattern
