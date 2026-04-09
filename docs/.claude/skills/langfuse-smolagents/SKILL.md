---
name: langfuse-smolagents
description: Guide for integrating smolagents with Langfuse observability. Covers OTEL-native auto-tracing, OpenAIServerModel setup (Ollama, Azure, GCP, OpenAI), @tool requirements, agent inspection, scoring, and known pitfalls. Use when adding Langfuse to a smolagents project or debugging trace issues.
allowed-tools: Read, Grep, Glob, Bash(pip *, python *), WebFetch(domain:langfuse.com,domain:huggingface.co)
---

# smolagents + Langfuse Integration Guide

For core Langfuse SDK v4 usage (tracing, scores, sessions, prompts, cost tracking, pitfalls), see the **langfuse-setup** skill. This guide covers smolagents-specific integration patterns.

---

## 1. How It Works

smolagents and Langfuse SDK v4 both use the OpenTelemetry (OTEL) span API as their internal tracing format. When `get_client()` initializes the Langfuse SDK, it registers an **in-process OTEL `TracerProvider`**. smolagents emits spans into that same provider for the agent loop, tool calls, and LLM generations. The Langfuse SDK then converts these spans and sends them directly to the Langfuse server API over HTTP.

**No external OTEL infrastructure is needed** — no Collector, no Jaeger, no Zipkin. The entire pipeline is in-process:

```
smolagents (OTEL spans) → Langfuse SDK (in-process TracerProvider) → Langfuse API (HTTP)
```

```python
from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()  # registers the in-process OTEL TracerProvider
```

---

## 2. Model Setup by Provider

smolagents wraps any OpenAI-compatible endpoint with `OpenAIServerModel`.

### Ollama (local)

```python
from smolagents import OpenAIServerModel

model = OpenAIServerModel(
    model_id="gemma4:e2b",
    api_base="http://localhost:11434/v1",
    api_key="ollama",
)
```

### OpenAI directly

```python
from smolagents import OpenAIServerModel

model = OpenAIServerModel(model_id="gpt-4o")  # reads OPENAI_API_KEY from env
```

### Google Gemini (OpenAI-compatible)

```python
import os
from smolagents import OpenAIServerModel

model = OpenAIServerModel(
    model_id="gemini-2.0-flash",
    api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.environ["GEMINI_API_KEY"],
)
```

### Azure OpenAI

```python
import os
from smolagents import OpenAIServerModel

model = OpenAIServerModel(
    model_id="gpt-4o",
    api_base=os.environ["AZURE_OPENAI_ENDPOINT"] + "/openai/",
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
)
```

---

## 3. Tools — The Critical Details

Every capability given to the agent is a plain Python function decorated with `@tool`.

### The Args: section is REQUIRED

**This is the #1 source of errors.** Without an `Args:` section in the docstring, smolagents raises `TypeError` when constructing the agent. Every parameter must have a description line.

```python
from smolagents import tool

@tool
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
1. First docstring line — concise description of what the tool does (agent reads this to decide when to use it)
2. `Args:` block — describes each parameter (smolagents builds JSON schema from this)
3. Function returns a string — becomes the agent's "observation"

### Tools that make LLM calls

Tools can call other LLMs for sub-tasks. Use `@observe(as_type="generation")` on the sub-call for Langfuse tracking:

```python
@tool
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

## 4. Agent Types

### ToolCallingAgent (recommended)

Uses the model's native function-calling capability. More reliable with smaller models.

```python
from smolagents import ToolCallingAgent

agent = ToolCallingAgent(
    tools=[calculator, knowledge_lookup],
    model=model,
    max_steps=6,
)
result = agent.run("What is 15% of 2500?")
```

| Parameter | Description | Typical value |
|-----------|-------------|---------------|
| `tools` | List of `@tool`-decorated functions | required |
| `model` | An `OpenAIServerModel` instance | required |
| `max_steps` | Maximum think-act-observe cycles | 3–12 |
| `system_prompt` | Custom system instructions | str or None |

### CodeAgent

Generates Python code instead of structured tool calls. More flexible but requires a stronger model. Use `ToolCallingAgent` for models under 10B parameters.

### Recommended max_steps by pattern

- Simple routing: 3
- Pipeline (3 stages): 6
- Multi-tool queries: 6
- ReAct fact-checking: 8
- Planning with research: 12

---

## 5. Tracing Patterns

### Custom trace hierarchy with @observe

On top of auto-traces, add your own root span:

```python
@observe(name="tool-use-agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-use", "framework": "smolagents"},
    )

    result = agent.run(query)

    tools_used = _get_tools_used(agent)
    langfuse.score_current_trace(name="tool-count", value=float(len(tools_used)))

    langfuse.update_current_span(
        output=str(result),
        metadata={"tools_called": tools_used, "tool_count": len(tools_used)},
    )
    return str(result)
```

### Propagating context

```python
with propagate_attributes(
    tags=["tool-use", "smolagents"],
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
| **Root span** | `@observe(name="...", as_type="agent")` or `as_type="chain"` | agent / chain | `update_current_span()`, `score_current_trace()` |
| **Agent loop** | Auto-traced by OTEL | — | — |
| **Tool calls** | Auto-traced by OTEL | — | — |
| **LLM generations** | Auto-traced by OTEL | — | Agent + tool sub-calls |
| **Scores** | `create_score(...)` | — | Quality metrics |

> **Note:** The manual `as_type` value on the `@observe` wrapper (`"agent"` for labs 05-14, `"chain"` for labs 01-04) classifies the entry-point observation for Langfuse UI filtering and grouping. OTEL handles all internal spans (agent loop, tool calls, LLM generations) automatically. In barebone variants, `as_type="generation"` is used on `traced_llm_call()` to mark explicit LLM call spans.

---

## 6. Inspecting Agent Steps

After a run, `agent.step_log` contains every reasoning and action step:

```python
def _get_tools_used(agent_obj) -> list[str]:
    """Extract tool names from the agent's step log."""
    names = []
    for step in agent_obj.step_log:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                names.append(tc.name)
    return names
```

Access reasoning text (useful for planning agents):

```python
for step in agent.step_log:
    if hasattr(step, "model_output") and step.model_output:
        print(step.model_output)
        break
```

---

## 7. Scoring Traces

```python
# Inside @observe
langfuse.score_current_trace(name="tool-usage", value=1.0 if tools_used else 0.0)
langfuse.score_current_trace(name="tool-count", value=float(len(tools_used)))

# Boolean score
langfuse.score_current_trace(
    name="routing-accuracy",
    value=is_correct,
    data_type="BOOLEAN",
    comment=f"Routed to '{route}', expected '{expected}'",
)

# Per-step scoring
for i, tool_name in enumerate(tools_used):
    langfuse.create_score(
        trace_id=langfuse.get_current_trace_id(),
        name=f"step-{i + 1}-complete",
        value=1.0,
        comment=tool_name,
    )
```

---

## 8. Pattern Tips

### Pipeline via tool orchestration

smolagents has no native pipeline abstraction. Encode ordering in tool docstrings and the user prompt:

```python
@tool
def extract_issues(feedback: str) -> str:
    """Extract key issues from feedback. Call this tool FIRST with the raw feedback.

    Args:
        feedback: The raw customer feedback text.
    """
    ...

@tool
def classify_feedback(feedback: str, issues: str) -> str:
    """Classify feedback sentiment. Call AFTER extract_issues with both inputs.

    Args:
        feedback: The original feedback.
        issues: The extracted issues from extract_issues.
    """
    ...
```

### Routing via tool selection

Define handler tools with descriptive docstrings. The agent naturally routes by selecting the appropriate tool:

```python
@tool
def handle_technical_issue(query: str) -> str:
    """Handle technical support: software bugs, API errors, integration issues.

    Args:
        query: The customer's technical query.
    """
    ...

@tool
def handle_billing_issue(query: str) -> str:
    """Handle billing: invoices, payments, refunds, pricing.

    Args:
        query: The customer's billing query.
    """
    ...
```

### ReAct is built-in

`ToolCallingAgent` IS a ReAct agent. It naturally follows think-act-observe cycles. Do not implement the loop manually — the framework handles it.

---

## 9. Known Pitfalls

### Missing Args: section causes TypeError

Every `@tool` function must have an `Args:` section in its docstring with a description for every parameter. This is the most common error.

### Ollama thinking models may return empty responses

smolagents uses the `/v1/chat/completions` endpoint, which doesn't support `think: false`. With thinking models, increase `max_steps` and use `ToolCallingAgent` (not `CodeAgent`) for resilience. This doesn't affect cloud providers.

### Tools must return strings

smolagents expects all tool functions to return strings. The returned string becomes the "observation" the agent uses for its next reasoning step.

### Tool docstrings drive selection accuracy

The agent only sees the function name, parameter schema, and docstring. Vague docstrings lead to poor tool selection. Be specific about what the tool does and what inputs it expects.
