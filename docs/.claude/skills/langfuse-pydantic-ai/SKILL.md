---
name: langfuse-pydantic-ai
description: Guide for integrating Pydantic AI with Langfuse observability. Covers OTEL-native auto-tracing, provider setup (Ollama, Azure, GCP, OpenAI), structured output, tool definitions, scoring, and known pitfalls. Use when adding Langfuse to a Pydantic AI project or debugging trace issues.
allowed-tools: Read, Grep, Glob, Bash(pip *, python *), WebFetch(domain:langfuse.com,domain:ai.pydantic.dev)
---

# Pydantic AI + Langfuse Integration Guide

For core Langfuse SDK v4 usage (tracing, scores, sessions, prompts, cost tracking, pitfalls), see the **langfuse-setup** skill. This guide covers Pydantic AI-specific integration patterns.

---

## 1. How It Works

Pydantic AI and Langfuse SDK v4 both use the OpenTelemetry (OTEL) span API as their internal tracing format. When `get_client()` initializes the Langfuse SDK, it registers an **in-process OTEL `TracerProvider`**. Pydantic AI emits spans into that same provider for every agent run, LLM call, and tool invocation. The Langfuse SDK then converts these spans and sends them directly to the Langfuse server API over HTTP.

**No external OTEL infrastructure is needed** — no Collector, no Jaeger, no Zipkin. The entire pipeline is in-process:

```
Pydantic AI (OTEL spans) → Langfuse SDK (in-process TracerProvider) → Langfuse API (HTTP)
```

```python
from langfuse import get_client, observe, propagate_attributes
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel

langfuse = get_client()  # registers the in-process OTEL TracerProvider
```

No `Agent.instrument_all()` call is needed when Langfuse SDK v4 is active.

---

## 2. Model Setup by Provider

Pydantic AI uses a provider-based architecture. Create an `OpenAIChatModel` with the appropriate provider.

### Ollama (local)

```python
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

model = OpenAIChatModel("gemma4:e2b", provider=OllamaProvider())
```

`OllamaProvider()` reads `OLLAMA_BASE_URL` from env (defaults to `http://localhost:11434`).

### Azure OpenAI

```python
import os
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

model = OpenAIChatModel(
    "gpt-4o",  # your deployment name
    provider=OpenAIProvider(
        base_url=os.environ["AZURE_OPENAI_ENDPOINT"] + "/openai/",
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
    ),
)
```

### Google Gemini (OpenAI-compatible)

```python
import os
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

model = OpenAIChatModel(
    "gemini-2.5-flash",
    provider=OpenAIProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=os.environ["GEMINI_API_KEY"],
    ),
)
```

### OpenAI directly

```python
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

model = OpenAIChatModel("gpt-4o", provider=OpenAIProvider())
# reads OPENAI_API_KEY from env
```

---

## 3. Tracing Patterns

### Custom trace hierarchy with @observe

Pydantic AI auto-traces agent runs, but wrap calls in `@observe` for a custom root span:

```python
from langfuse import observe

@observe(name="my-pipeline")
def run_pipeline(feedback: str) -> dict:
    langfuse.update_current_span(
        input=feedback,
        metadata={"pattern": "pipeline-chain", "framework": "pydantic-ai"},
    )

    # Each agent.run_sync() is auto-traced as a child span
    issues = extract_agent.run_sync(feedback, model_settings=settings)
    classification = classify_agent.run_sync(
        f"Feedback: {feedback}\nIssues: {issues.output}",
        model_settings=settings,
    )

    langfuse.update_current_span(output=classification.output)
    return {"issues": issues.output, "classification": classification.output}
```

### Propagating context

```python
from langfuse import propagate_attributes

with propagate_attributes(
    tags=["pipeline", "pydantic-ai"],
    metadata={"pattern": "pipeline-chain"},
    user_id="alice",
    session_id="sess-1",
):
    result = run_pipeline("The checkout process kept crashing on mobile.")
langfuse.flush()
```

### Trace tree structure

| Layer | Source | as_type | Method |
|-------|--------|---------|--------|
| **Root trace** | `@observe(name="...", as_type="agent")` or `as_type="chain"` | agent/chain | Wrapper |
| **Agent span** | Auto-traced by OTEL | — | — |
| **Generation** | Auto-traced by OTEL | — | LLM calls auto-tracked |
| **Tool spans** | Auto-traced by OTEL | — | Tool invocations auto-tracked |
| **Metadata** | `update_current_span(metadata=...)` | — | Custom key-value |
| **Scores** | `create_score(...)` | — | Quality scores |

> **Note:** The manual `as_type` values (`"agent"`, `"chain"`) are only used on the `@observe` wrapper to classify the entry-point span. Use `as_type="agent"` for top-level entry functions (labs 05-14) and `as_type="chain"` for pipeline entry functions (labs 01-04). For barebone variants, `as_type="generation"` is used on `traced_llm_call()`. All internal spans (agent runs, LLM generations, tool invocations) are handled automatically by Pydantic AI's OTEL integration — no manual `as_type` annotation is needed for those.

---

## 4. Scoring Traces

```python
# Inside an @observe-decorated function
langfuse.score_current_trace(name="pipeline-completeness", value=1.0)

# Boolean score
langfuse.score_current_trace(
    name="classification-valid",
    value=True,
    data_type="BOOLEAN",
    comment="Format check passed",
)

# By trace ID (outside @observe)
langfuse.create_score(
    trace_id=trace_id,
    name="quality",
    value=0.9,
    data_type="NUMERIC",
)
```

---

## 5. Agents, Tools & Structured Output

### Creating agents

```python
from pydantic_ai import Agent

agent = Agent(model, system_prompt="You are a helpful assistant.")
```

### Model settings

Control generation parameters per-call:

```python
from pydantic_ai import ModelSettings

settings = ModelSettings(max_tokens=2048, temperature=0.7)
result = agent.run_sync(query, model_settings=settings)
```

### Structured output with Pydantic models

```python
from pydantic import BaseModel

class SentimentResult(BaseModel):
    sentiment: str      # "positive", "negative", "neutral"
    confidence: float   # 0.0 to 1.0
    reasoning: str

agent = Agent(model, system_prompt="Analyze sentiment.", result_type=SentimentResult)
result = agent.run_sync("Great product, love it!")
print(result.output.sentiment)    # "positive"
print(result.output.confidence)   # 0.95
```

Pydantic AI instructs the model to return JSON matching the schema and validates the response. If validation fails, it retries automatically.

### Stateless tools (@tool_plain)

```python
@agent.tool_plain
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression like '15/100 * 2500'."""
    allowed = {"abs": abs, "round": round, "min": min, "max": max, "pow": pow}
    result = eval(expression, {"__builtins__": {}}, allowed)
    return f"Result: {result}"
```

- **Docstrings are critical** — Pydantic AI sends the docstring to the model as the tool description
- **Type hints generate the schema** — annotations are converted to JSON schema
- **Return strings** — tool return values are fed back to the model as observation text

### Stateful tools with RunContext (@tool)

```python
from pydantic_ai import RunContext

agent = Agent(model, deps_type=MyDeps)

@agent.tool
def fetch_user(ctx: RunContext[MyDeps], user_id: str) -> str:
    """Fetch user details from the database."""
    return ctx.deps.database.get_user(user_id)
```

### Synchronous vs async execution

```python
# Synchronous — scripts and simple pipelines
result = agent.run_sync(query, model_settings=settings)

# Async — concurrent agent calls
import asyncio

async def parallel_analysis(review: str):
    sentiment_task = sentiment_agent.run(review, model_settings=settings)
    feature_task = feature_agent.run(review, model_settings=settings)
    sentiment_r, feature_r = await asyncio.gather(sentiment_task, feature_task)
```

### Inspecting agent messages

```python
result = agent.run_sync(query, model_settings=settings)

for msg in result.all_messages():
    if hasattr(msg, "parts"):
        for part in msg.parts:
            if hasattr(part, "tool_name"):
                print(f"Tool called: {part.tool_name}")
```

---

## 6. Known Pitfalls

### Ollama thinking models return empty responses

Ollama models with thinking mode (Gemma 4, Qwen 3.5) use the OpenAI-compatible endpoint via `OllamaProvider`, which doesn't support `think: false`. The model may exhaust tokens on reasoning before producing visible output.

**Fix:** Set `max_tokens` high enough (2048+):

```python
settings = ModelSettings(max_tokens=2048)
result = agent.run_sync(query, model_settings=settings)
```

This is not an issue with cloud providers (Azure, GCP, OpenAI) which handle thinking budgets internally.

### Tools can make their own LLM calls

Tools calling an LLM (e.g., for verification or classification) create nested generation spans in Langfuse. Use `@observe(as_type="generation")` on the sub-call function to track it properly.

### ReAct is built-in

Pydantic AI's agent loop naturally implements ReAct (Reasoning + Acting) when tools are present. The agent reasons, calls a tool, observes the result, and repeats. No manual loop implementation needed.
