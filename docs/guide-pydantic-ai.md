# Pydantic AI Framework Guide

## Overview

[Pydantic AI](https://pydantic.dev/docs/ai/overview/) is used across Labs 01–14. Built by the Pydantic team, it brings the same type-safety and validation philosophy to LLM agent development. Key reasons it was chosen:

- **Type-safe by design** -- Pydantic models validate agent inputs and outputs at runtime, catching schema mismatches early.
- **Transparent agent loop** -- The reasoning-action cycle is explicit and inspectable via `result.all_messages()`.
- **OpenTelemetry instrumentation** -- Pydantic AI can emit agent, model, and tool spans to Langfuse SDK v5.
- **Multi-provider support** -- First-class providers for Ollama, OpenAI, Azure, Google Gemini, and more.

This guide covers installation, model configuration, core concepts, Langfuse integration, and pattern examples drawn directly from the lab scripts.

---

## Installation & Setup

1. Use [the model guide](model-provider.md) to set the GPU endpoint and project keys. Install the locked environment with `uv sync --locked --extra google-adk`.
2. Run `uv run --no-sync scripts/check_provider.py pydantic`. Open the printed trace and check the output.
3. Run `uv run --no-sync labs/lab01_pipeline_chain/pydantic_ai_pipeline.py`. Follow a single customer's complaint through extraction, classification and recommended action. Identify which step first mentions urgency.
4. Repeat with `pydantic_ai_pipeline_barebone.py` from the same directory. Compare the inline prompt with the standard script. Both use the same model settings.

## Configuring the Model

From a script in the repository root, use the same adapter as the labs.

```python
from labs._lab_common import get_pydantic_model

model = get_pydantic_model()
```

The adapter reads the selected provider, URL, key and model ID. [Gemini](gcp-gemini-guide.md) is optional. Verify tools with `uv run --no-sync scripts/check_provider.py tools` before trying the tool labs.

## Core Concepts

### Creating Agents

An `Agent` wraps a model with a system prompt and optional tools:

```python
from pydantic_ai import Agent

agent = Agent(
    model,
    system_prompt="You are a helpful assistant that extracts key issues from text.",
)
```

**Loading prompts from files** -- the labs keep prompts in `.txt` files and load them at agent creation time:

```python
from prompt_loader import load_prompt

extract_agent = Agent(
    model,
    system_prompt=load_prompt("lab01_extract_issues.txt"),
)
```

This keeps prompt text out of Python code and makes it easy to iterate on prompts without touching logic.

### Model Settings

Control generation parameters via `ModelSettings`:

```python
from pydantic_ai import ModelSettings

settings = ModelSettings(max_tokens=2048, temperature=0.7)
result = agent.run_sync(query, model_settings=settings)
```

The shared module provides a convenience function:

```python
from labs._lab_common import pydantic_model_settings

# Returns ModelSettings(max_tokens=2048, temperature=0.7)
settings = pydantic_model_settings()

# Or override defaults:
settings = pydantic_model_settings(max_tokens=4096, temperature=0.3)
```

### Synchronous vs Async

Pydantic AI supports both execution modes:

**Synchronous** -- use `agent.run_sync()` in scripts and simple pipelines:

```python
result = agent.run_sync(query, model_settings=pydantic_model_settings())
print(result.output)  # the agent's text response
```

**Asynchronous** -- use `await agent.run()` when you need concurrency. Lab 03 (Parallelization) runs three agents in parallel:

```python
import asyncio

# Launch three agent tasks concurrently
sentiment_task = sentiment_agent.run(review, model_settings=settings)
feature_task = feature_agent.run(review, model_settings=settings)
recommend_task = recommend_agent.run(review, model_settings=settings)

# Await all three at once
sentiment_r, feature_r, recommend_r = await asyncio.gather(
    sentiment_task, feature_task, recommend_task,
)
```

This is the standard Python async pattern -- Pydantic AI's `agent.run()` returns an awaitable, and `asyncio.gather()` runs them concurrently.

### Structured Output

Use the `output_type` parameter to get validated Pydantic models back from the agent:

```python
from pydantic import BaseModel

class SentimentResult(BaseModel):
    sentiment: str      # "positive", "negative", "neutral"
    confidence: float   # 0.0 to 1.0
    reasoning: str

agent = Agent(
    model,
    system_prompt="Analyze the sentiment of the given text.",
    output_type=SentimentResult,
)

result = agent.run_sync("Great product, love it!")
print(result.output.sentiment)    # "positive"
print(result.output.confidence)   # 0.95
```

Pydantic AI will instruct the model to return JSON matching the schema and validate the response. If validation fails, it retries automatically.

### Tools

Tools let agents call Python functions during their reasoning loop. Pydantic AI offers two decorators:

#### `@agent.tool_plain` -- stateless tools

Used when the tool does not need access to the agent's run context. From Lab 05 (Tool Use):

```python
agent = Agent(
    model,
    system_prompt=load_prompt("lab05_research_assistant.txt"),
)

@agent.tool_plain
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Input should be a Python math
    expression like '15/100 * 2500' or '42 * 17'."""
    try:
        allowed = {"abs": abs, "round": round, "min": min, "max": max, "pow": pow}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"

@agent.tool_plain
def knowledge_lookup(topic: str) -> str:
    """Look up information about a technology topic. Available topics:
    python, rust, docker, kubernetes, langfuse."""
    topic = topic.lower().strip()
    if topic in KNOWLEDGE_BASE:
        return KNOWLEDGE_BASE[topic]
    return f"No information found for '{topic}'."

@agent.tool_plain
def text_analyzer(text: str, metric: str) -> str:
    """Analyze text. metric can be: 'words' (word count), 'chars'
    (character count), 'sentences' (sentence count), 'keywords'
    (extract key terms)."""
    metric = metric.lower()
    if metric == "words":
        return f"Word count: {len(text.split())}"
    elif metric == "chars":
        return f"Character count: {len(text)}"
    # ... etc.
```

Key points:
- **Docstrings are critical** -- Pydantic AI sends the docstring to the model as the tool description. A clear, specific docstring directly improves tool-calling accuracy.
- **Type hints generate the schema** -- The `expression: str` and `topic: str` annotations are converted into the JSON schema the model sees. Multi-parameter tools like `text_analyzer(text: str, metric: str)` produce a schema with both required fields.
- **Return strings** -- Tool return values are fed back to the model as observation text.

#### `@agent.tool` -- stateful tools with `RunContext`

Used when the tool needs access to dependency-injected context:

```python
from pydantic_ai import Agent, RunContext

agent = Agent(model, deps_type=MyDeps)

@agent.tool
def fetch_user(ctx: RunContext[MyDeps], user_id: str) -> str:
    """Fetch user details from the database."""
    db = ctx.deps.database
    return db.get_user(user_id)
```

The labs primarily use `@tool_plain` since tools are stateless, but `@tool` with `RunContext` is available when you need shared state across tool calls.

#### Tools in the ReAct pattern (Lab 06)

The ReAct agent uses two tools -- `search_facts` and `verify_claim`. The agent autonomously decides when to search for evidence and when to verify:

```python
@agent.tool_plain
def search_facts(query: str) -> str:
    """Search the fact database for relevant information. Input a keyword
    like 'python', 'docker', 'rust', etc."""
    query_lower = query.lower()
    results = []
    for key, fact in FACT_DATABASE.items():
        if any(word in key or word in fact.lower() for word in query_lower.split()):
            results.append(fact)
    return "\n".join(results) if results else "No matching facts found."

@agent.tool_plain
def verify_claim(claim: str, evidence: str) -> str:
    """Verify a specific claim against provided evidence. Returns VERIFIED:
    true/false with confidence and reason."""
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab06_verify_claim.txt")},
        {"role": "user", "content": f"Claim: {claim}\nEvidence: {evidence}"},
    ])
```

Notice that `verify_claim` itself calls an LLM (via `traced_llm_call`) -- tools can do anything, including making their own LLM calls.

---

## Langfuse Integration Deep Dive

### How It Works

The labs use Langfuse spans for workflow steps. To include Pydantic AI's own agent, model, and tool spans, initialize Langfuse and enable instrumentation before running your agents:

```python
from langfuse import get_client, observe, propagate_attributes
from pydantic_ai import Agent

langfuse = get_client()  # reads LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST
Agent.instrument_all()
```

[Langfuse Pydantic AI integration](https://langfuse.com/integrations/frameworks/pydantic-ai)

### Manual Tracing with `@observe`

While Pydantic AI auto-traces agent runs, you often want a **custom trace hierarchy** on top. The `@observe` decorator from Langfuse creates a parent span:

```python
from langfuse import observe

@observe(name="pipeline-chain")
def run_pipeline(feedback: str) -> dict:
    langfuse.update_current_span(
        input=feedback,
        metadata={"pattern": "pipeline-chain", "framework": "pydantic-ai"},
    )

    # Stage 1 - Each agent.run_sync() is auto-traced as a child span
    issues = extract_agent.run_sync(feedback, model_settings=pydantic_model_settings())

    # Stage 2
    classification = classify_agent.run_sync(
        f"Original feedback: {feedback}\n\nExtracted issues:\n{issues.output}",
        model_settings=pydantic_model_settings(),
    )

    # Stage 3
    summary = summarize_agent.run_sync(
        f"Feedback: {feedback}\nIssues: {issues.output}\nClassification: {classification.output}",
        model_settings=pydantic_model_settings(),
    )

    langfuse.update_current_span(output=summary.output)
    return {
        "issues": issues.output,
        "classification": classification.output,
        "summary": summary.output,
    }
```

In Langfuse, this produces:

![Pydantic AI Trace Tree](images/guide-pydantic-ai-trace-tree.svg)

### Propagating Context

Use `propagate_attributes` to attach tags, metadata, user IDs, and session IDs to the trace:

```python
from langfuse import propagate_attributes

with propagate_attributes(
    tags=["lab-01", "pipeline", "pydantic-ai"],
    metadata={"pattern": "pipeline-chain"},
):
    result = run_pipeline("The checkout process kept crashing on mobile.")
```

You can also propagate `user_id` and `session_id`:

```python
with propagate_attributes(
    tags=["lab-02", "router", "pydantic-ai"],
    user_id="alice",
    session_id="sess-1",
):
    result = route_and_handle(query, expected)
```

### Scoring Traces

Attach quality scores to traces for evaluation and monitoring:

```python
from labs._lab_common import score_trace, langfuse

# Using the shared helper (reads trace ID from context automatically):
score_trace(
    "pipeline-completeness",
    1.0,
    comment="All stages produced output",
)

# Boolean scores:
score_trace(
    "classification-valid",
    True,
    data_type="BOOLEAN",
    comment="Format check: sentiment and urgency present",
)

# Or directly via the Langfuse client:
langfuse.create_score(
    trace_id=langfuse.get_current_trace_id(),
    name="quality",
    value=0.9,
    data_type="NUMERIC",
)
```

The `score_trace` helper (from `_lab_common.py`) is a thin wrapper:

```python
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
```

### Inspecting Agent Messages

After a run, you can inspect every message and tool call:

```python
result = agent.run_sync(query, model_settings=pydantic_model_settings())

# Access the full conversation history
for msg in result.all_messages():
    if hasattr(msg, "parts"):
        for part in msg.parts:
            if hasattr(part, "tool_name"):
                print(f"Tool called: {part.tool_name}")
```

Lab 05 uses this to count tool calls for scoring:

```python
def _count_tool_calls(result) -> list[str]:
    """Extract tool names from the agent's message history."""
    names = []
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                names.append(part.tool_name)
    return names

tools_used = _count_tool_calls(result)
score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tools_used}")
```

### What Shows Up in Langfuse

When you open the Langfuse dashboard after running a lab script, you will see:

| Layer | Source | What it shows |
|-------|--------|---------------|
| **Root trace** | `@observe(name="...")` | Your custom pipeline/agent wrapper |
| **Agent span** | Auto-traced by OTEL | The Pydantic AI agent run |
| **Generation** | Auto-traced by OTEL | Each LLM call with model name, input/output, token counts |
| **Tool spans** | Auto-traced by OTEL | Each tool invocation with arguments and return value |
| **Metadata** | `langfuse.update_current_span(metadata=...)` | Custom key-value pairs |
| **Scores** | `score_trace(...)` or `langfuse.create_score(...)` | Numeric/boolean quality scores |
| **Tags** | `propagate_attributes(tags=...)` | Filterable labels on the trace |

> **Observation types:** The `@observe` wrapper now uses `as_type="agent"` for agent labs
> (05-14) and `as_type="chain"` for pipeline labs (01-04). Generation spans use
> `as_type="generation"`. Internal agent, tool, and LLM spans are auto-traced by OTEL.

---

## Pattern Examples from the Labs

### Pipeline Chain (Lab 01)

Three agents run sequentially -- each stage's output feeds into the next. This is the simplest agentic pattern.

```python
# labs/lab01_pipeline_chain/pydantic_ai_pipeline.py

model = get_pydantic_model()

extract_agent = Agent(model, system_prompt=load_prompt("lab01_extract_issues.txt"))
classify_agent = Agent(model, system_prompt=load_prompt("lab01_classify_feedback.txt"))
summarize_agent = Agent(model, system_prompt=load_prompt("lab01_summarize_actions.txt"))

@observe(name="pipeline-chain")
def run_pipeline(feedback: str) -> dict:
    # Stage 1 - Extract issues
    issues = extract_agent.run_sync(feedback, model_settings=pydantic_model_settings())

    # Stage 2 - Classify sentiment/urgency (receives Stage 1 output)
    classification = classify_agent.run_sync(
        f"Original feedback: {feedback}\n\nExtracted issues:\n{issues.output}",
        model_settings=pydantic_model_settings(),
    )

    # Stage 3 - Generate action summary (receives Stages 1+2 output)
    summary = summarize_agent.run_sync(
        f"Feedback: {feedback}\nIssues: {issues.output}\nClassification: {classification.output}",
        model_settings=pydantic_model_settings(),
    )

    return {"issues": issues.output, "classification": classification.output, "summary": summary.output}
```

**Key takeaway:** Each agent is a simple `Agent(model, system_prompt=...)`. The pipeline is plain Python function composition.

### Routing (Lab 02)

A router agent classifies the query, then a handler agent processes it.

```python
# labs/lab02_router/pydantic_ai_router.py

router_agent = Agent(model, system_prompt=load_prompt("lab02_router_classify.txt"))

technical_agent = Agent(model, system_prompt=load_prompt("lab02_handle_technical.txt"))
billing_agent = Agent(model, system_prompt=load_prompt("lab02_handle_billing.txt"))
general_agent = Agent(model, system_prompt=load_prompt("lab02_handle_general.txt"))

handlers = {
    "technical": technical_agent,
    "billing": billing_agent,
    "general": general_agent,
}

@observe(name="router")
def route_and_handle(query: str, expected: str) -> dict:
    # Step 1: Classify the query
    route_result = router_agent.run_sync(query, model_settings=pydantic_model_settings())
    route = route_result.output.strip().lower()

    # Normalise to a known category
    for cat in ["technical", "billing", "general"]:
        if cat in route:
            route = cat
            break
    else:
        route = "general"

    # Step 2: Dispatch to the appropriate handler
    handler = handlers.get(route, general_agent)
    response = handler.run_sync(query, model_settings=pydantic_model_settings())

    return {"route": route, "response": response.output}
```

**Key takeaway:** Routing is just an agent whose output drives a dictionary lookup. No special framework abstractions needed.

### Parallelization (Lab 03)

Three analysis agents run concurrently using `asyncio.gather`, then an aggregator combines results.

```python
# labs/lab03_parallelization/pydantic_ai_parallel.py

sentiment_agent = Agent(model, system_prompt=load_prompt("lab03_analyze_sentiment.txt"))
feature_agent = Agent(model, system_prompt=load_prompt("lab03_extract_features.txt"))
recommend_agent = Agent(model, system_prompt=load_prompt("lab03_recommend_improvements.txt"))
aggregator_agent = Agent(model, system_prompt=load_prompt("lab03_aggregate_summary.txt"))

settings = pydantic_model_settings()

@observe(name="parallel-analysis")
async def analyze_review(review: str) -> dict:
    # Run 3 analyses in parallel
    sentiment_task = sentiment_agent.run(review, model_settings=settings)
    feature_task = feature_agent.run(review, model_settings=settings)
    recommend_task = recommend_agent.run(review, model_settings=settings)
    sentiment_r, feature_r, recommend_r = await asyncio.gather(
        sentiment_task, feature_task, recommend_task,
    )

    # Sequential aggregation of parallel results
    combined_input = (
        f"Sentiment Analysis:\n{sentiment_r.output}\n\n"
        f"Feature Extraction:\n{feature_r.output}\n\n"
        f"Recommendations:\n{recommend_r.output}"
    )
    summary = await aggregator_agent.run(
        f"Review: {review}\n\nAnalysis results:\n{combined_input}",
        model_settings=settings,
    )
    return {"sentiment": sentiment_r.output, "features": feature_r.output,
            "recommendations": recommend_r.output, "summary": summary.output}

# Entry point uses asyncio.run() to bridge sync -> async
result = asyncio.run(analyze_review(review))
```

**Key takeaway:** `agent.run()` (async) + `asyncio.gather()` is all you need. No special parallel executor.

### Tool Use (Lab 05)

A research assistant agent with three tools. The agent autonomously decides which tools to call.

```python
# labs/lab05_tool_use/pydantic_ai_tools.py

agent = Agent(model, system_prompt=load_prompt("lab05_research_assistant.txt"))

@agent.tool_plain
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Input should be a Python math
    expression like '15/100 * 2500' or '42 * 17'."""
    allowed = {"abs": abs, "round": round, "min": min, "max": max, "pow": pow}
    result = eval(expression, {"__builtins__": {}}, allowed)
    return f"Result: {result}"

@agent.tool_plain
def knowledge_lookup(topic: str) -> str:
    """Look up information about a technology topic. Available topics:
    python, rust, docker, kubernetes, langfuse."""
    return KNOWLEDGE_BASE.get(topic.lower().strip(), "No information found.")

@agent.tool_plain
def text_analyzer(text: str, metric: str) -> str:
    """Analyze text. metric can be: 'words', 'chars', 'sentences', 'keywords'."""
    if metric == "words":
        return f"Word count: {len(text.split())}"
    # ...

# The agent decides which tools to call based on the query
result = agent.run_sync(
    "What is Python and how many characters are in its description?",
    model_settings=pydantic_model_settings(),
)
```

Given the query "What is Python and how many characters are in its description?", the agent will:
1. Call `knowledge_lookup("python")` to get the description.
2. Call `text_analyzer(description, "chars")` to count characters.
3. Compose a natural language answer from the results.

### ReAct Agent (Lab 06)

Pydantic AI's agent loop **naturally implements ReAct** (Reasoning + Acting). When an agent has tools, it repeatedly: reasons about what to do, calls a tool, observes the result, and continues until it has enough information to answer.

```python
# labs/lab06_react_agent/pydantic_ai_react.py

agent = Agent(model, system_prompt=load_prompt("lab06_react_factcheck.txt"))

@agent.tool_plain
def search_facts(query: str) -> str:
    """Search the fact database for relevant information."""
    # ... searches FACT_DATABASE ...

@agent.tool_plain
def verify_claim(claim: str, evidence: str) -> str:
    """Verify a specific claim against provided evidence."""
    # This tool itself makes an LLM call via traced_llm_call
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab06_verify_claim.txt")},
        {"role": "user", "content": f"Claim: {claim}\nEvidence: {evidence}"},
    ])

@observe(name="react-agent")
def check_claim(claim: str, expected: bool) -> dict:
    result = agent.run_sync(
        f"Verify this claim: {claim}",
        model_settings=pydantic_model_settings(),
    )

    tools_used = _count_tool_calls(result)
    # Agent typically: search_facts -> verify_claim -> (maybe search again) -> final answer
    return {"verdict": verdict, "output": result.output}
```

**Key takeaway:** You do not need to implement the ReAct loop yourself. Pydantic AI's built-in agent loop handles reasoning, tool calls, and observations automatically. The system prompt guides the agent's reasoning strategy; the framework handles the mechanics.

---

## Thinking and tool calls

Use `LLM_THINK=false` with a compatible llama.cpp server for these examples. Leave it blank for servers that reject template extensions. A reasoning model can spend the token budget before returning visible content. Inspect the finish reason, then adjust `LLM_MAX_TOKENS`. For tool failures, compare the tool's schema with the returned arguments and inspect any retries before accepting the final text.

## Tips & Best Practices

1. **Use `run_sync()` in scripts, `run()` in async apps.** Do not mix -- if you are inside an async function, use `await agent.run()`. In a plain script, use `agent.run_sync()`.

2. **Load prompts from files, not inline strings.** The labs use `load_prompt("lab01_extract_issues.txt")` to keep prompts separate from logic. This makes prompts easier to edit, version, and share across frameworks.

3. **Set `max_tokens` high for reasoning models.** The default 2048 in `pydantic_model_settings()` prevents empty responses. Increase further for complex multi-step tasks.

4. **Use `result.all_messages()` to inspect tool call history.** This is essential for debugging, scoring, and understanding what the agent actually did.

5. **Type hints on tool parameters improve model accuracy.** Pydantic AI converts Python type annotations into JSON schemas that the model sees. Specific types (`expression: str`, `metric: str`) and detailed docstrings help the model call tools correctly.

6. **Docstrings are tool descriptions.** The model only sees the function name, parameter schema, and docstring. A vague docstring means poor tool selection. Be specific about what the tool does and what inputs it expects.

7. **Tools can call other LLMs.** The `verify_claim` tool in Lab 06 makes its own `traced_llm_call`. This is a powerful pattern for decomposing complex reasoning into sub-tasks.

8. **Score early and often.** Use `score_trace()` to attach quality metrics to every trace. This builds evaluation datasets in Langfuse that you can use for regression testing and prompt optimization.

9. **Use `propagate_attributes` for filtering.** Tags like `["lab-01", "pipeline", "pydantic-ai"]` make it easy to filter traces in the Langfuse dashboard by lab, pattern, or framework.

10. **Flush before exiting.** Call `langfuse.flush()` at the end of your script to ensure all traces are sent to the server. The labs handle this in `print_footer()`.

---

## Quick-Start: Your First Agent in 5 Minutes

### Step 1 -- Bare minimum agent (no tools, no tracing)

This is the simplest possible Pydantic AI program. It creates an agent, sends it a prompt, and prints the response.

```python
from pydantic_ai import Agent

from labs._lab_common import get_pydantic_model
model = get_pydantic_model()

agent = Agent(model, system_prompt="You are a concise assistant.")
result = agent.run_sync("What are the three laws of thermodynamics?")
print(result.output)
```

### Step 2 -- Add structured output

Instead of free-text, get a validated Pydantic model back:

```python
from pydantic import BaseModel, Field
from pydantic_ai import Agent

class Answer(BaseModel):
    laws: list[str] = Field(description="Each law as one sentence")
    fun_fact: str = Field(description="A surprising related fact")

from labs._lab_common import get_pydantic_model
model = get_pydantic_model()
agent = Agent(model, system_prompt="You are a physics teacher.", output_type=Answer)

result = agent.run_sync("What are the three laws of thermodynamics?")
print(result.output.laws)      # ['First law: ...', 'Second law: ...', 'Third law: ...']
print(result.output.fun_fact)  # 'Entropy was coined by Rudolf Clausius in 1865.'
```

The `output_type` parameter tells Pydantic AI to instruct the model to return JSON matching the schema. The response is automatically validated -- if the model produces invalid JSON, the framework retries.

### Step 3 -- Add a tool

Give the agent the ability to call a Python function:

```python
from pydantic_ai import Agent

from labs._lab_common import get_pydantic_model
model = get_pydantic_model()
agent = Agent(model, system_prompt="You are a helpful assistant with a calculator.")

@agent.tool_plain
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Input should be a valid Python
    math expression like '2 ** 10' or '355 / 113'."""
    try:
        return f"Result: {eval(expression, {'__builtins__': {}})}"
    except Exception as e:
        return f"Error: {e}"

result = agent.run_sync("What is 2 to the power of 16?")
print(result.output)  # "2 to the power of 16 is 65,536."
```

The agent sees the function name, parameter types, and docstring. It decides autonomously whether to call the tool based on the query.

---

## Common Pitfalls & Fixes

### 1. Tool docstring missing or vague

The model only sees the function name, parameter schema, and docstring. A missing or vague docstring means the model does not know when or how to use the tool.

```python
# BAD -- the model has no idea what this tool does or what to pass
@agent.tool_plain
def lookup(q: str) -> str:
    return db.search(q)

# GOOD -- specific about purpose, input format, and available values
@agent.tool_plain
def knowledge_lookup(topic: str) -> str:
    """Look up information about a technology topic. Available topics:
    python, rust, docker, kubernetes, langfuse. Input should be a
    single lowercase topic name."""
    return db.search(topic)
```

If the model ignores your tool, the docstring is the first thing to fix.

### 2. output_type validation failure loops

When using `output_type`, the model may repeatedly produce invalid JSON. This usually means the schema is too complex or the field names are ambiguous.

```python
# BAD -- deeply nested, unclear field names
class Report(BaseModel):
    d: dict[str, list[dict[str, str]]]
    m: str

# GOOD -- flat, descriptive, with Field descriptions
from pydantic import Field

class Report(BaseModel):
    sentiment: str = Field(description="One of: positive, negative, neutral")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score 0-1")
    summary: str = Field(description="Two-sentence summary of the analysis")
```

Rules of thumb: keep schemas flat, use `Field(description=...)` on every field, and prefer `str` or `float` over complex nested types.

### 3. Forgetting model_settings for thinking models

Reasoning models use part of the token budget for internal reasoning. With a low `max_tokens`, the model exhausts its budget on thinking and returns an empty response.

```python
# BAD -- 256 tokens means thinking eats everything, output is empty
from pydantic_ai import ModelSettings
result = agent.run_sync(query, model_settings=ModelSettings(max_tokens=256))
# result.output == ""  -- empty!

# GOOD -- 2048+ gives enough room for thinking + visible output
result = agent.run_sync(query, model_settings=ModelSettings(max_tokens=2048))
```

The project's `pydantic_model_settings()` defaults to 2048 for this reason. For complex multi-step tasks, use 4096 or higher.

### 4. RunContext type mismatch

When using `@agent.tool` (stateful), the `deps_type` on the Agent must match the type parameter in `RunContext[T]`.

```python
from pydantic_ai import Agent, RunContext
from dataclasses import dataclass

@dataclass
class MyDeps:
    api_key: str

# BAD -- deps_type is MyDeps but RunContext says str
agent = Agent(model, deps_type=MyDeps)

@agent.tool
def fetch(ctx: RunContext[str], query: str) -> str:  # WRONG type
    ...

# GOOD -- types match
agent = Agent(model, deps_type=MyDeps)

@agent.tool
def fetch(ctx: RunContext[MyDeps], query: str) -> str:
    key = ctx.deps.api_key
    return do_fetch(query, key)
```

If the types do not match, you get a runtime error when the tool is called. Use `@agent.tool_plain` if you do not need context at all -- it avoids this issue entirely.

### 5. Async gather without await

A common mistake when using parallel agents: forgetting to `await` the `asyncio.gather()` call.

```python
# BAD -- missing await, results is a coroutine object, not actual results
async def analyze(text: str):
    task_a = agent_a.run(text)
    task_b = agent_b.run(text)
    results = asyncio.gather(task_a, task_b)  # oops -- no await
    print(results)  # <coroutine object gather at 0x...>

# GOOD -- await the gather
async def analyze(text: str):
    task_a = agent_a.run(text)
    task_b = agent_b.run(text)
    result_a, result_b = await asyncio.gather(task_a, task_b)
    print(result_a.output, result_b.output)
```

Also remember: do not call `agent.run_sync()` inside an async function. Use `await agent.run()` instead.

### 6. Empty tool return

If a tool returns `None` (implicitly or explicitly), the model receives no observation and may get confused or loop.

```python
# BAD -- returns None implicitly
@agent.tool_plain
def save_note(text: str):
    """Save a note to the database."""
    db.save(text)
    # no return statement -- model gets None

# GOOD -- always return a string describing what happened
@agent.tool_plain
def save_note(text: str) -> str:
    """Save a note to the database."""
    db.save(text)
    return f"Note saved successfully ({len(text)} characters)."
```

Always return a descriptive string from tools. The model uses the return value to decide what to do next.

---

## Step-by-Step Debugging

### Scenario: "My agent is calling the wrong tool"

You have an agent with two tools -- `knowledge_lookup` and `calculator` -- but the model keeps calling `calculator` when you ask a knowledge question. Here is how to diagnose and fix it.

#### Step 1 -- Print the full message history

```python
result = agent.run_sync("Tell me about Python's history")

for msg in result.all_messages():
    print(f"--- {type(msg).__name__} ---")
    if hasattr(msg, "parts"):
        for part in msg.parts:
            print(f"  {type(part).__name__}: ", end="")
            if hasattr(part, "tool_name"):
                print(f"tool={part.tool_name}, args={part.args}")
            elif hasattr(part, "content"):
                print(part.content[:100])
            else:
                print(vars(part))
```

This prints every message and tool call in order. You can see exactly what the model decided and why.

#### Step 2 -- Check which tools were called

```python
def extract_tool_calls(result) -> list[dict]:
    """Extract all tool calls with their names and arguments."""
    calls = []
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                calls.append({
                    "tool": part.tool_name,
                    "args": part.args if hasattr(part, "args") else None,
                })
    return calls

tool_calls = extract_tool_calls(result)
for call in tool_calls:
    print(f"Called: {call['tool']} with {call['args']}")
```

If you see `calculator` being called for a knowledge question, the model is confused about which tool to use.

#### Step 3 -- Check what schema the model sees

The model sees each tool as a JSON schema derived from the function signature and docstring. Print them:

```python
for tool in agent._function_tools.values():
    print(f"Tool: {tool.name}")
    print(f"  Description: {tool.description}")
    print(f"  Schema: {tool.parameters_json_schema}")
    print()
```

If two tools have similar or overlapping descriptions, the model may pick the wrong one.

#### Step 4 -- Fix it

There are two levers: the tool docstring and the system prompt.

**Fix the docstring** -- make it unambiguous:

```python
# Before (vague -- model confuses this with calculator)
@agent.tool_plain
def knowledge_lookup(topic: str) -> str:
    """Get info about a topic."""
    ...

# After (specific -- model knows exactly when to use this)
@agent.tool_plain
def knowledge_lookup(topic: str) -> str:
    """Look up factual information about a technology topic. Use this tool
    when the user asks about a technology, language, or framework. Do NOT
    use this for math calculations. Available topics: python, rust, docker,
    kubernetes, langfuse."""
    ...
```

**Fix the system prompt** -- add tool-selection guidance:

```python
agent = Agent(
    model,
    system_prompt="""You are a research assistant with access to tools.

    TOOL SELECTION RULES:
    - Use knowledge_lookup for factual questions about technologies
    - Use calculator ONLY for mathematical expressions
    - Use text_analyzer for word counts, character counts, etc.

    Always pick the most specific tool for the task.""",
)
```

---

## Error Handling Patterns

### 1. Catching agent-level exceptions

Wrap `run_sync` to catch the two most common Pydantic AI exceptions:

```python
from pydantic_ai import Agent, ModelRetry, UnexpectedModelBehavior

agent = Agent(model, system_prompt="You are a helpful assistant.")

def safe_run(query: str) -> str:
    try:
        result = agent.run_sync(query, model_settings=pydantic_model_settings())
        return result.output
    except ModelRetry as e:
        # The model failed validation and exhausted retries
        print(f"Model failed after retries: {e}")
        return "Sorry, I could not produce a valid response."
    except UnexpectedModelBehavior as e:
        # The model did something the framework did not expect
        print(f"Unexpected model behavior: {e}")
        return "Sorry, something went wrong."
    except Exception as e:
        # Network errors, provider outages, etc.
        print(f"Unexpected error: {type(e).__name__}: {e}")
        return "Sorry, the service is temporarily unavailable."
```

### 2. Graceful degradation when a tool fails

Tools should catch their own exceptions and return error strings instead of raising. This lets the agent recover by trying a different approach.

```python
@agent.tool_plain
def web_search(query: str) -> str:
    """Search the web for information about the given query."""
    try:
        results = external_api.search(query, timeout=5)
        if not results:
            return "No results found. Try a different query."
        return "\n".join(results[:3])
    except TimeoutError:
        return "Search timed out. Try a simpler or shorter query."
    except Exception as e:
        return f"Search failed: {e}. Try answering from your own knowledge."
```

The agent sees the error message and can adapt -- for example, by rephrasing the query or answering without the tool.

### 3. Timeout handling

For long-running agent tasks, use Python's built-in timeout mechanisms:

```python
import asyncio

async def run_with_timeout(query: str, timeout_seconds: float = 30.0) -> str:
    try:
        result = await asyncio.wait_for(
            agent.run(query, model_settings=pydantic_model_settings()),
            timeout=timeout_seconds,
        )
        return result.output
    except asyncio.TimeoutError:
        return f"Agent timed out after {timeout_seconds}s. Try a simpler query."

# For synchronous code, wrap in asyncio.run:
answer = asyncio.run(run_with_timeout("Complex multi-step question...", timeout_seconds=60))
```

For synchronous-only contexts where you cannot use asyncio, use `signal` on Unix or `threading.Timer` as a fallback.

---

## Provider-Specific Gotchas

Test `raw`, `tools` and `vision` separately with [the provider checker](model-provider.md#2-verify-the-route). A successful text reply alone tells you little about validated output or image support. The Pydantic adapter passes an explicit async client to `OpenAIProvider`. A model switch needs a fresh Python process.

## Advanced Patterns from the Labs

### 1. Chaining multiple agents (Lab 01 pattern)

The pipeline chain passes each agent's output as input to the next. This is the simplest form of agent composition.

```python
from pydantic_ai import Agent, ModelSettings

# Define specialized agents
extract_agent = Agent(model, system_prompt="Extract the key issues from this feedback.")
classify_agent = Agent(model, system_prompt="Classify sentiment and urgency.")
summarize_agent = Agent(model, system_prompt="Generate an action summary.")

settings = ModelSettings(max_tokens=2048, temperature=0.7)

def run_chain(text: str) -> dict:
    # Stage 1 -- extract
    issues = extract_agent.run_sync(text, model_settings=settings)

    # Stage 2 -- classify (receives stage 1 output)
    classification = classify_agent.run_sync(
        f"Original: {text}\n\nIssues:\n{issues.output}",
        model_settings=settings,
    )

    # Stage 3 -- summarize (receives stages 1+2 output)
    summary = summarize_agent.run_sync(
        f"Text: {text}\nIssues: {issues.output}\nClassification: {classification.output}",
        model_settings=settings,
    )

    return {
        "issues": issues.output,
        "classification": classification.output,
        "summary": summary.output,
    }
```

The key insight: each agent is a pure function of its input. The chain is plain Python string formatting. No framework-level chaining abstraction is needed.

### 2. Dynamic agent dispatch (Lab 02 pattern)

A router agent classifies the input, then a dictionary lookup selects the right handler agent.

```python
from pydantic_ai import Agent, ModelSettings

router = Agent(model, system_prompt="Classify the query as: technical, billing, or general. Reply with just the category.")
handlers = {
    "technical": Agent(model, system_prompt="You are a technical support expert."),
    "billing": Agent(model, system_prompt="You are a billing support specialist."),
    "general": Agent(model, system_prompt="You are a general support agent."),
}
settings = ModelSettings(max_tokens=2048, temperature=0.7)

def route_and_handle(query: str) -> dict:
    # Step 1: classify
    route_result = router.run_sync(query, model_settings=settings)
    category = route_result.output.strip().lower()

    # Normalize to known category
    matched = "general"
    for cat in handlers:
        if cat in category:
            matched = cat
            break

    # Step 2: dispatch
    handler = handlers[matched]
    response = handler.run_sync(query, model_settings=settings)

    return {"category": matched, "response": response.output}
```

This pattern scales easily -- add new categories by adding entries to the `handlers` dictionary and updating the router prompt.

### 3. Parallel agent execution (Lab 03 pattern)

Run multiple independent analyses concurrently and then aggregate.

```python
import asyncio
from pydantic_ai import Agent, ModelSettings

agent_a = Agent(model, system_prompt="Analyze sentiment of the review.")
agent_b = Agent(model, system_prompt="Extract mentioned features from the review.")
agent_c = Agent(model, system_prompt="Suggest improvements based on the review.")
aggregator = Agent(model, system_prompt="Combine these analyses into a summary.")

settings = ModelSettings(max_tokens=2048, temperature=0.7)

async def parallel_analyze(text: str) -> dict:
    # Launch all three concurrently
    result_a, result_b, result_c = await asyncio.gather(
        agent_a.run(text, model_settings=settings),
        agent_b.run(text, model_settings=settings),
        agent_c.run(text, model_settings=settings),
    )

    # Aggregate sequentially
    combined = (
        f"Sentiment:\n{result_a.output}\n\n"
        f"Features:\n{result_b.output}\n\n"
        f"Improvements:\n{result_c.output}"
    )
    summary = await aggregator.run(
        f"Review: {text}\n\nAnalyses:\n{combined}",
        model_settings=settings,
    )

    return {
        "sentiment": result_a.output,
        "features": result_b.output,
        "improvements": result_c.output,
        "summary": summary.output,
    }

# Run from synchronous code
result = asyncio.run(parallel_analyze("Great battery life but the screen is dim."))
```

Important notes for this pattern:
- Use `agent.run()` (async), not `agent.run_sync()`.
- Create the tasks *before* calling `asyncio.gather()` -- this is just how Python awaitables work with Pydantic AI, though you can also create them inline inside `gather()`.
- The aggregation step runs after all parallel tasks complete.

### 4. Tool inspection for scoring (Lab 05/06 pattern)

Extract tool call data from `result.all_messages()` to score agent behavior in Langfuse.

```python
from pydantic_ai import Agent, ModelSettings

agent = Agent(model, system_prompt="You are a research assistant.")

@agent.tool_plain
def calculator(expression: str) -> str:
    """Evaluate a math expression."""
    return str(eval(expression, {"__builtins__": {}}))

@agent.tool_plain
def knowledge_lookup(topic: str) -> str:
    """Look up a technology topic."""
    return f"Info about {topic}..."

def count_tool_calls(result) -> list[str]:
    """Extract tool names from agent message history."""
    names = []
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                names.append(part.tool_name)
    return names

def run_and_score(query: str):
    settings = ModelSettings(max_tokens=2048, temperature=0.7)
    result = agent.run_sync(query, model_settings=settings)

    tools_used = count_tool_calls(result)
    unique_tools = set(tools_used)

    # Score: did the agent use any tools?
    used_tools = len(tools_used) > 0
    print(f"Tools used: {tools_used}")
    print(f"Unique tools: {unique_tools}")
    print(f"Total tool calls: {len(tools_used)}")

    # In a real pipeline, send these to Langfuse:
    # score_trace("tool-usage", 1.0 if used_tools else 0.0)
    # score_trace("tool-count", float(len(tools_used)))

    return result.output
```

This pattern is used in Lab 05 to track whether the agent used the right tools, and in Lab 06 to measure how many search iterations the ReAct agent needed before reaching a verdict. The scores feed into Langfuse dashboards for monitoring agent quality over time.

---

## Further Reading

- **Pydantic AI docs:** <https://ai.pydantic.dev/>
- **Labs using Pydantic AI:** `labs/lab01_pipeline_chain/pydantic_ai_pipeline.py` through `labs/lab09_tool_calling_mcp/pydantic_ai_mcp.py`
- **Barebone variants** (self-contained, no shared modules): `*_barebone.py` in each lab directory
- **OCR variants** (document processing): `*_ocr.py` and `*_ocr_barebone.py` in labs 01-04, applying each pattern to OCR-extracted text
- **Labs guide:** `docs/labs-guide.md` -- covers all 11 labs across all 3 frameworks
- **MCP guide:** `docs/mcp-tool-calling-guide.md` -- Model Context Protocol and advanced tool calling patterns
- **Framework comparison:** `docs/agentic-framework-comparison.md` -- Pydantic AI vs LangGraph vs smolagents
- **Langfuse observability:** `docs/langfuse-agentic-observability-research.md`
- **Known issues:** `docs/known-issues-and-fixes.md` -- including notes from earlier releases
- **Shared module:** `labs/_lab_common.py` -- model configuration, tracing, scoring helpers
