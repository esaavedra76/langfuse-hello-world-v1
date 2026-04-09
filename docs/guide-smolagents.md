# smolagents Framework Guide

## Overview

[smolagents](https://huggingface.co/docs/smolagents/) is a lightweight agentic framework
created by **Hugging Face**. Its core is intentionally small (~1000 lines of code),
making it easy to read, understand, and extend. The framework is **agent-native**: the
central abstraction is `ToolCallingAgent`, which implements a ReAct loop by design --
the agent reasons about what to do, calls one or more tools, observes the results, and
repeats until it has an answer or exhausts its step budget.

Key characteristics:

- **Minimal surface area** -- two agent types (`ToolCallingAgent`, `CodeAgent`), one
  `@tool` decorator, and a model wrapper. That is the entire API.
- **Educational** -- reading the source is a realistic afternoon activity.
- **OpenAI-compatible** -- uses `OpenAIServerModel` to talk to any provider that
  exposes an OpenAI-compatible `/v1/chat/completions` endpoint (Ollama, Azure, GCP
  Gemini via OpenAI shim, vanilla OpenAI, etc.).
- **OTEL-native** -- when a Langfuse client is initialised (via environment variables),
  smolagents automatically produces OpenTelemetry spans for the agent loop, tool calls,
  and LLM generations.

This project uses **smolagents 1.22.0** with **Langfuse SDK 4.0.6**. All eleven labs
(lab01 through lab11) include a smolagents implementation.

---

## Installation & Setup

```bash
uv add "smolagents>=1.22.0,<2"
```

The project's `pyproject.toml` already includes it:

```toml
dependencies = [
    "langfuse>=4.0.6,<5",
    "openai>=2.30.0,<3",
    "smolagents>=1.22.0,<2",
    # ...
]
```

---

## Configuring the Model

smolagents wraps any OpenAI-compatible endpoint with `OpenAIServerModel`.

### With Ollama (local)

```python
from smolagents import OpenAIServerModel

model = OpenAIServerModel(
    model_id="gemma4:e2b",
    api_base="http://localhost:11434/v1",
    api_key="ollama",
)
```

### With OpenAI / other cloud providers

```python
model = OpenAIServerModel(model_id="gpt-4o")  # reads OPENAI_API_KEY from env
```

### With GCP Gemini (via OpenAI-compatible shim)

```python
import os

model = OpenAIServerModel(
    model_id="gemini-2.0-flash",
    api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.environ["GEMINI_API_KEY"],
)
```

### Using the shared module (recommended)

The project's `_lab_common.py` auto-detects the active provider from environment
variables:

```python
from labs._lab_common import get_smolagents_model

model = get_smolagents_model()  # returns a configured OpenAIServerModel
```

Under the hood, `get_smolagents_model()` reads the provider setting and constructs
the appropriate `OpenAIServerModel`:

```python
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
```

---

## Core Concepts

### Tools with the `@tool` Decorator

This is the single most important concept in smolagents. Every capability you give
the agent is defined as a plain Python function decorated with `@tool`.

**CRITICAL:** The `Args:` section in the docstring is **required**. Without it,
smolagents raises a `TypeError` when constructing the agent. Every parameter must
have a description line.

Here is the `calculator` tool from Lab 05 (`labs/lab05_tool_use/smolagents_tools.py`):

```python
from smolagents import tool

@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Use Python syntax like '15/100 * 2500' or '42 * 17'.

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

And the `knowledge_lookup` tool from the same lab:

```python
@tool
def knowledge_lookup(topic: str) -> str:
    """Look up information about a technology topic. Available topics: python, rust, docker, kubernetes, langfuse.

    Args:
        topic: The technology topic to look up.

    Returns:
        Information about the topic or available topics if not found.
    """
    topic = topic.lower().strip()
    if topic in KNOWLEDGE_BASE:
        return KNOWLEDGE_BASE[topic]
    return f"No information found for '{topic}'. Available: {', '.join(KNOWLEDGE_BASE.keys())}"
```

Notice the pattern:

1. The first docstring line is a concise description of **what the tool does** -- the
   agent reads this to decide when to use it.
2. The `Args:` block describes each parameter -- smolagents uses this to build the
   JSON schema for tool calling.
3. The function returns a string that becomes the tool's observation.

### `ToolCallingAgent`

This is the primary agent class. It uses the model's native function-calling /
tool-calling capability to select and invoke tools.

From Lab 05:

```python
from smolagents import ToolCallingAgent

agent = ToolCallingAgent(
    tools=[calculator, knowledge_lookup, text_analyzer],
    model=model,
    max_steps=6,
)

result = agent.run("What is Python and how many characters are in its description?")
```

Key constructor parameters:

| Parameter       | Description                                        | Typical value |
|-----------------|----------------------------------------------------|---------------|
| `tools`         | List of `@tool`-decorated functions                | required      |
| `model`         | An `OpenAIServerModel` instance                    | required      |
| `max_steps`     | Maximum think-act-observe cycles                   | 3--12         |
| `system_prompt` | Custom system instructions (optional)              | str or None   |

### `CodeAgent` vs `ToolCallingAgent`

smolagents offers two agent types:

- **`ToolCallingAgent`**: Uses function calling (tool use). The model selects a tool
  and provides arguments as structured JSON. More reliable with small models.
- **`CodeAgent`**: Generates Python code to execute. More flexible but requires a
  stronger model that can write correct code consistently.

All labs in this project use `ToolCallingAgent` because it works reliably with small
Ollama models (e.g. Qwen 3.5 4B, Gemma 4).

### Inspecting Agent Steps

After a run completes, the agent's `memory.steps` attribute contains every reasoning and
action step. This is essential for post-run analysis, scoring, and debugging.

From Lab 05:

```python
def _get_tools_used(agent_obj) -> list[str]:
    """Inspect the agent's step log to find which tools were called."""
    names = []
    for step in agent_obj.memory.steps:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                names.append(tc.name)
    return names
```

From Lab 06, a more detailed extraction:

```python
def _extract_steps(agent_obj) -> tuple[list[str], int]:
    """Extract tool names and count steps from the agent's log."""
    tools = []
    for step in agent_obj.memory.steps:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                tools.append(tc.name)
    return tools, len(agent_obj.memory.steps)
```

To also access the agent's reasoning text (useful for planning agents):

```python
# From Lab 07: extract the plan from the first reasoning step
plan_text = ""
for step in agent.memory.steps:
    if hasattr(step, "model_output") and step.model_output:
        plan_text = str(step.model_output)
        break
```

### System Prompts

You can pass custom system instructions to shape agent behaviour:

```python
agent = ToolCallingAgent(
    tools=[search_facts, verify_claim],
    model=model,
    max_steps=8,
    system_prompt="You are a fact-checking agent. For each claim: "
                  "1) Search for relevant facts, "
                  "2) Verify the claim against the evidence.",
)
```

Lab 06 and Lab 07 both load system prompts from external files for cleaner separation
of concerns:

```python
from prompt_loader import load_prompt

agent = ToolCallingAgent(
    tools=[research_topic, compare_items, write_summary],
    model=smolagents_model,
    max_steps=12,
    system_prompt=load_prompt("lab07_planning_smolagents.txt"),
)
```

---

## Langfuse Integration Deep Dive

### How It Works

smolagents is **OTEL-native**. When Langfuse is initialised (via `LANGFUSE_PUBLIC_KEY`,
`LANGFUSE_SECRET_KEY`, and `LANGFUSE_HOST` environment variables), the agent loop
automatically produces OpenTelemetry spans. No special wiring is needed -- the spans
appear in Langfuse as soon as the agent runs.

### Adding Custom Traces with `@observe`

On top of the automatic OTEL traces, you can add your own trace hierarchy using
Langfuse's `@observe` decorator. This gives you a root span that wraps the entire
operation, onto which you can attach scores, metadata, and inputs/outputs.

From Lab 05 (`labs/lab05_tool_use/smolagents_tools.py`):

```python
from langfuse import observe, propagate_attributes
from labs._lab_common import langfuse, score_trace

@observe(name="tool-use-agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-use", "framework": FRAMEWORK},
    )

    t0 = time.perf_counter()
    result = agent.run(query)
    elapsed = time.perf_counter() - t0

    tools_used = _get_tools_used(agent)
    used_tools = len(tools_used) > 0

    score_trace(
        "tool-usage", 1.0 if used_tools else 0.0,
        comment="Agent used tools" if used_tools else "No tools used",
    )
    score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tools_used}")

    langfuse.update_current_span(
        output=str(result),
        metadata={
            "tools_called": tools_used,
            "tool_count": len(tools_used),
            "tool_time_s": round(elapsed, 2),
        },
    )
    return str(result)
```

### Using `propagate_attributes` for Tags and Context

When calling the observed function, wrap the call with `propagate_attributes` to attach
tags and metadata to the trace:

```python
with propagate_attributes(
    tags=["lab-05", "tool-use", "smolagents"],
    metadata={"pattern": "tool-use"},
):
    answer = answer_query(query)
```

### Using `traced_llm_call` Inside Tools

When a tool needs to make its own LLM call (for verification, summarisation, or
classification), use the shared `traced_llm_call()` helper. This creates a Langfuse
generation span nested under the current trace, capturing input, output, model, and
token usage.

From Lab 06 (`labs/lab06_react_agent/smolagents_react.py`):

```python
from labs._lab_common import traced_llm_call

@tool
def verify_claim(claim: str, evidence: str) -> str:
    """Verify a specific claim against provided evidence using an LLM.
    Returns VERIFIED: true/false with confidence and reason.

    Args:
        claim: The claim to verify.
        evidence: The evidence to check the claim against.
    """
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab06_verify_claim.txt")},
        {"role": "user", "content": f"Claim: {claim}\nEvidence: {evidence}"},
    ])
```

The `traced_llm_call` function itself (from `_lab_common.py`):

```python
@observe(as_type="generation")
def traced_llm_call(
    messages: list[dict],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.7,
) -> str:
    """Langfuse-traced LLM call -- logs input, output, model, and token usage."""
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
        metadata={"provider": get_provider()},
    )
    content, usage = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content, usage_details=usage)
    return content
```

### What Shows Up in Langfuse

A typical smolagents trace in Langfuse looks like this:

![smolagents Trace Tree](images/guide-smolagents-trace-tree.svg)

- **Root span**: from the `@observe` wrapper -- uses `as_type="agent"` for agent labs
  (05-14) or `as_type="chain"` for pipeline labs (01-04). Carries input, output, metadata, scores.
- **Agent loop**: auto-traced child spans from smolagents' OTEL instrumentation.
- **Tool calls**: each tool invocation appears as a sub-span.
- **LLM generations**: both agent reasoning calls and sub-calls inside tools
  (auto-traced with `as_type="generation"` via OTEL).
- **Scores**: attached to the root trace via `score_trace()`.

### Scoring Traces

The shared `score_trace` helper attaches scores to the current Langfuse trace:

```python
from labs._lab_common import score_trace

# Numeric score
score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tools_used}")

# Boolean score
score_trace(
    "routing-accuracy",
    is_correct,
    data_type="BOOLEAN",
    comment=f"Routed to '{route}', expected '{expected}'",
)
```

---

## Pattern Examples from the Labs

### Pipeline via Tool Orchestration (Lab 01)

smolagents does not have a native pipeline abstraction. The pattern is to define each
stage as a `@tool` and instruct the agent (via the prompt) to call them in sequence.

**Source:** `labs/lab01_pipeline_chain/smolagents_pipeline.py`

Three pipeline stages as tools:

```python
@tool
def extract_issues(feedback: str) -> str:
    """Extract key issues from customer feedback text. Call this tool first with the raw feedback."""
    content = traced_llm_call([
        {"role": "system", "content": load_prompt("lab01_extract_issues_brief.txt")},
        {"role": "user", "content": feedback},
    ])
    return content


@tool
def classify_feedback(feedback: str, issues: str) -> str:
    """Classify feedback sentiment and urgency. Call this after extract_issues with both the original feedback and extracted issues."""
    content = traced_llm_call([
        {"role": "system", "content": load_prompt("lab01_classify_feedback.txt")},
        {"role": "user", "content": f"Feedback: {feedback}\nIssues: {issues}"},
    ])
    return content


@tool
def summarize_actions(feedback: str, issues: str, classification: str) -> str:
    """Generate an action summary with recommendations. Call this last after classify_feedback with all previous outputs."""
    content = traced_llm_call([
        {"role": "system", "content": load_prompt("lab01_summarize_actions_brief.txt")},
        {"role": "user", "content": f"Feedback: {feedback}\nIssues: {issues}\nClassification: {classification}"},
    ])
    return content
```

The agent and prompt that drives the pipeline:

```python
agent = ToolCallingAgent(
    tools=[extract_issues, classify_feedback, summarize_actions],
    model=model,
    max_steps=6,
)

result = agent.run(
    f"Process this customer feedback through the pipeline: "
    f"first call extract_issues, then classify_feedback, then summarize_actions. "
    f"Pass the original feedback and each previous output to the next tool. "
    f"Feedback: {feedback}"
)
```

**Key insight:** The ordering is enforced by descriptive docstrings ("Call this tool
first", "Call this after extract_issues") and by the user prompt. The agent's ReAct
loop respects these instructions, calling tools in the specified sequence.

### Router via Tool Selection (Lab 02)

Define handler tools with descriptive docstrings. The agent naturally routes by
selecting the appropriate tool based on the query content.

**Source:** `labs/lab02_router/smolagents_router.py`

```python
@tool
def handle_technical_issue(query: str) -> str:
    """Handle technical support queries: software bugs, API errors, integration issues.

    Args:
        query: The customer's technical support query.
    """
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab02_handle_technical.txt")},
        {"role": "user", "content": query},
    ])


@tool
def handle_billing_issue(query: str) -> str:
    """Handle billing queries: invoices, payments, refunds, pricing, billing address.

    Args:
        query: The customer's billing support query.
    """
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab02_handle_billing.txt")},
        {"role": "user", "content": query},
    ])


@tool
def handle_general_inquiry(query: str) -> str:
    """Handle general inquiries: account info, feature requests, other questions.

    Args:
        query: The customer's general inquiry.
    """
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab02_handle_general.txt")},
        {"role": "user", "content": query},
    ])
```

Detecting which route the agent chose:

```python
ROUTE_MAP = {
    "handle_technical_issue": "technical",
    "handle_billing_issue": "billing",
    "handle_general_inquiry": "general",
}

def _detect_route(agent_obj) -> str:
    """Inspect the agent's step log to find which tool was called."""
    for step in reversed(agent_obj.memory.steps):
        if hasattr(step, "tool_calls") and step.tool_calls:
            tool_name = step.tool_calls[0].name
            if tool_name in ROUTE_MAP:
                return ROUTE_MAP[tool_name]
    return "general"
```

The agent uses only `max_steps=3` because routing should be a single-step decision --
read the query, pick the right handler, done.

### Tool Use (Lab 05) -- smolagents' Sweet Spot

This is what smolagents does best: give the agent a set of tools and let it figure out
which ones to call and how to chain results.

**Source:** `labs/lab05_tool_use/smolagents_tools.py`

Three tools (`calculator`, `knowledge_lookup`, `text_analyzer`) and a
`ToolCallingAgent` with `max_steps=6`. The agent handles multi-part queries like
"Calculate 15% of 2500 and tell me about Docker" by calling `calculator` and
`knowledge_lookup` in sequence, then synthesising a final answer.

The observed wrapper captures tool usage metrics:

```python
@observe(name="tool-use-agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-use", "framework": FRAMEWORK},
    )

    result = agent.run(query)

    tools_used = _get_tools_used(agent)
    score_trace("tool-usage", 1.0 if tools_used else 0.0)
    score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tools_used}")

    langfuse.update_current_span(
        output=str(result),
        metadata={"tools_called": tools_used, "tool_count": len(tools_used)},
    )
    return str(result)
```

### ReAct Agent (Lab 06) -- Native Pattern

`ToolCallingAgent` IS a ReAct agent. It naturally follows the think-act-observe cycle.
Lab 06 uses this for fact verification: the agent searches for evidence, then verifies
claims against it.

**Source:** `labs/lab06_react_agent/smolagents_react.py`

```python
agent = ToolCallingAgent(
    tools=[search_facts, verify_claim],
    model=smolagents_model,
    max_steps=8,
    system_prompt=load_prompt("lab06_react_factcheck_smolagents.txt"),
)
```

The agent verifies claims like "Rust was created at Google and first released in 2013"
by:

1. **Think:** "I need to search for facts about Rust."
2. **Act:** Call `search_facts("rust")` -- returns evidence from the fact database.
3. **Observe:** "Rust was created by Graydon Hoare at Mozilla. Version 1.0 released in May 2015."
4. **Think:** "The claim says Google and 2013, but the evidence says Mozilla and 2015."
5. **Act:** Call `verify_claim(claim, evidence)` -- LLM-powered verification.
6. **Observe:** "VERIFIED: false. Rust was created at Mozilla, not Google."
7. **Final answer:** Returns the verdict.

The scoring tracks both accuracy and efficiency:

```python
score_trace("verification-accuracy", correct, data_type="BOOLEAN",
            comment=f"Verdict={verdict}, expected={expected}")
efficiency = max(0.0, 1.0 - (len(tools_used) - 2) * 0.2)
score_trace("efficiency", efficiency,
            comment=f"{len(tools_used)} tool calls, {step_count} steps")
```

### Planning via System Prompt (Lab 07)

Instruct the agent to plan first, then execute via tools. The planning behaviour is
driven entirely by the system prompt -- there is no special planning API.

**Source:** `labs/lab07_planning_agent/smolagents_planning.py`

Three tools for a research workflow:

```python
@tool
def research_topic(topic: str) -> str:
    """Look up information about a technology topic from the research database.

    Args:
        topic: The technology name to research (e.g. 'postgresql', 'fastapi').

    Returns:
        Information about the technology or a not-found message.
    """
    topic_lower = topic.lower().strip()
    for key, info in RESEARCH_DATABASE.items():
        if key in topic_lower or topic_lower in key:
            return info
    return f"No information found for '{topic}'."


@tool
def compare_items(item1_info: str, item2_info: str, dimension: str) -> str:
    """Compare two technologies on a specific dimension using an LLM.

    Args:
        item1_info: Description of the first technology.
        item2_info: Description of the second technology.
        dimension: The dimension to compare on (e.g. 'performance', 'ease of use').

    Returns:
        A concise comparison of the two technologies.
    """
    return traced_llm_call([
        {"role": "system", "content": f"Compare these two technologies on '{dimension}'. Be concise (2-3 sentences)."},
        {"role": "user", "content": f"Technology A: {item1_info}\n\nTechnology B: {item2_info}"},
    ])


@tool
def write_summary(topic: str, research_notes: str) -> str:
    """Write a structured summary from research notes using an LLM.

    Args:
        topic: The overall topic being summarized.
        research_notes: Collected research notes to synthesize.

    Returns:
        A clear, structured summary with bullet points.
    """
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab07_write_summary.txt")},
        {"role": "user", "content": f"Topic: {topic}\n\nResearch notes:\n{research_notes}"},
    ])
```

The agent gets a higher step budget (`max_steps=12`) because planning tasks involve
more tool calls -- research each item, compare on multiple dimensions, then summarise:

```python
agent = ToolCallingAgent(
    tools=[research_topic, compare_items, write_summary],
    model=smolagents_model,
    max_steps=12,
    system_prompt=load_prompt("lab07_planning_smolagents.txt"),
)
```

Per-step scoring tracks plan execution:

```python
tools_used = _get_tools_used(agent)
for i, tool_name in enumerate(tools_used):
    score_trace(f"step-{i + 1}-complete", 1.0, comment=tool_name)
score_trace("plan-completion", 1.0 if len(tools_used) > 0 else 0.0,
            comment=f"{len(tools_used)} tool steps completed")
```

---

## Thinking Model Workaround

smolagents uses the OpenAI-compatible chat completions endpoint (`/v1`), which does NOT support the `think` flag. When running with thinking models (Gemma 4, Qwen 3.5), the model's reasoning phase can consume tokens before producing visible output.

Mitigations:

- **Increase `max_steps`** -- give the agent more cycles to recover from empty steps.
- **Set a high `DEFAULT_MAX_TOKENS`** -- the project uses 2048 by default (see `_lab_common.py`).
- **Use `ToolCallingAgent`** (not `CodeAgent`) -- structured tool calling is more resilient.
- **Use `OLLAMA_THINK=false`** in `.env` -- this controls the native API used by `traced_llm_call()` inside tools. smolagents' own model calls go through `/v1` and are unaffected by this setting, but sub-calls inside tools (via `traced_llm_call`) respect it.
- **For LLM-as-a-Judge tasks**, use `gemma4:26b` (18 GB MoE, 256K context) — near-31B quality at 4B-class inference speed.

---

## Tips & Best Practices

1. **ALWAYS include `Args:` in `@tool` docstrings.** This is the number one source of
   errors. Without it, smolagents cannot build the tool schema and raises `TypeError`.

2. **Use `ToolCallingAgent` (not `CodeAgent`) with small models.** Function calling is
   more reliable than code generation when the model is under 10B parameters.

3. **Set `max_steps` high enough for the task.** Typical values:
   - Simple routing: 3
   - Pipeline (3 stages): 6
   - Multi-tool queries: 6
   - ReAct fact-checking: 8
   - Planning with research: 12

4. **Use `agent.memory.steps` to inspect what happened.** It is the single source of truth
   for which tools were called, in what order, and with what arguments.

5. **Use `traced_llm_call()` inside tools when you need sub-LLM-calls.** This keeps
   the call visible in Langfuse as a nested generation span.

6. **Write descriptive tool docstrings.** The agent reads the docstring to decide when
   to use a tool. Vague descriptions lead to poor tool selection.

7. **Encode pipeline ordering in docstrings and prompts.** Since smolagents has no
   native pipeline construct, use phrases like "Call this tool first" and
   "Call this after extract_issues" to guide sequencing.

8. **Use `propagate_attributes` for tags and metadata.** This ensures every trace in
   Langfuse is properly labelled for filtering and analysis.

9. **The agent IS a ReAct loop.** Do not try to manually implement think-act-observe
   cycles -- `ToolCallingAgent` does this automatically.

10. **Return strings from tools.** smolagents expects tool functions to return strings.
    The returned string becomes the "observation" the agent uses for its next reasoning
    step.

---

## Quick-Start: Your First Agent in 5 Minutes

### Example 1: One tool, one agent

This is the absolute minimum to get a smolagents agent running. No Langfuse, no
shared modules -- just `pip install smolagents` and go.

```python
from smolagents import OpenAIServerModel, ToolCallingAgent, tool

# 1. Define a tool -- the docstring with Args: is mandatory
@tool
def greet(name: str) -> str:
    """Generate a friendly greeting for the given name.

    Args:
        name: The person's name to greet.

    Returns:
        A greeting string.
    """
    return f"Hello, {name}! Welcome aboard."

# 2. Create a model (Ollama example -- swap model_id/api_base for your provider)
model = OpenAIServerModel(
    model_id="gemma4:e2b",
    api_base="http://localhost:11434/v1",
    api_key="ollama",
)

# 3. Create the agent
agent = ToolCallingAgent(tools=[greet], model=model, max_steps=3)

# 4. Run it
result = agent.run("Say hello to Alice")
print(result)  # "Hello, Alice! Welcome aboard."
```

That is it. Four steps: tool, model, agent, run.

### Example 2: Adding a second tool

The agent picks the right tool based on docstrings.

```python
@tool
def greet(name: str) -> str:
    """Generate a friendly greeting for the given name.

    Args:
        name: The person's name to greet.

    Returns:
        A greeting string.
    """
    return f"Hello, {name}! Welcome aboard."

@tool
def farewell(name: str) -> str:
    """Say goodbye to someone.

    Args:
        name: The person's name.

    Returns:
        A farewell message.
    """
    return f"Goodbye, {name}! See you next time."

agent = ToolCallingAgent(
    tools=[greet, farewell],
    model=model,
    max_steps=3,
)

print(agent.run("Say hi to Bob"))       # Uses greet
print(agent.run("Say goodbye to Bob"))  # Uses farewell
```

The agent reads both docstrings, picks the tool whose description matches the
intent, calls it, and returns the observation as the final answer.

---

## Common Pitfalls & Fixes

### 1. Missing `Args:` section in `@tool` docstring

This is the single most common error. smolagents parses the docstring to build the
JSON schema for tool calling. Without `Args:`, it cannot determine the parameter
types and raises an error at agent construction time.

**What you see:**

```
TypeError: Failed to parse the docstring of tool greet: ...
```

**Bad -- no `Args:` section:**

```python
@tool
def greet(name: str) -> str:
    """Generate a greeting for the given name."""
    return f"Hello, {name}!"
```

**Fixed -- `Args:` section present:**

```python
@tool
def greet(name: str) -> str:
    """Generate a greeting for the given name.

    Args:
        name: The person's name to greet.
    """
    return f"Hello, {name}!"
```

Every parameter in the function signature must have a corresponding line in `Args:`.

### 2. Tool returns non-string

smolagents expects tool functions to return `str`. If you return an `int`, `dict`,
or other type, the agent may fail to incorporate the observation or you get an
unexpected `TypeError`.

**Bad:**

```python
@tool
def count_words(text: str) -> str:
    """Count words in text.

    Args:
        text: The text to count words in.
    """
    return len(text.split())  # Returns int, not str!
```

**Fixed:**

```python
@tool
def count_words(text: str) -> str:
    """Count words in text.

    Args:
        text: The text to count words in.
    """
    return f"Word count: {len(text.split())}"
```

Rule of thumb: always return a human-readable string. If your result is structured
data, serialize it with `json.dumps()` or format it as readable text.

### 3. `max_steps` too low

The agent gives up before completing the task and returns a partial or empty answer.

**How to diagnose:**

```python
agent = ToolCallingAgent(tools=[...], model=model, max_steps=2)
result = agent.run("Research Python and Docker, then compare them")

# Check how many steps were used
print(f"Steps used: {len(agent.memory.steps)}")
# If steps used == max_steps, the agent likely ran out of budget
```

**Typical step budgets:**

| Task type             | Recommended `max_steps` |
|----------------------|------------------------|
| Single tool call      | 3                      |
| Pipeline (3 stages)   | 6                      |
| Multi-tool query      | 6                      |
| ReAct reasoning       | 8                      |
| Planning + research   | 12                     |

**Fix:** Increase `max_steps` and re-run. If the agent still struggles, check
whether the tools and docstrings are clear enough for it to make progress.

### 4. Vague tool docstrings

The agent picks the wrong tool because the descriptions are too similar or too vague.

**Bad:**

```python
@tool
def process(data: str) -> str:
    """Process the input.

    Args:
        data: The data.
    """
    ...

@tool
def handle(data: str) -> str:
    """Handle the input.

    Args:
        data: The data.
    """
    ...
```

**Fixed -- specific descriptions that distinguish the tools:**

```python
@tool
def extract_emails(text: str) -> str:
    """Extract all email addresses from the given text. Returns a comma-separated list.

    Args:
        text: The text to search for email addresses.
    """
    ...

@tool
def extract_phone_numbers(text: str) -> str:
    """Extract all phone numbers from the given text. Returns a comma-separated list.

    Args:
        text: The text to search for phone numbers.
    """
    ...
```

The first docstring line is the agent's primary signal for tool selection. Make it
specific and unique across all tools in the agent.

### 5. Using `CodeAgent` with small models

`CodeAgent` asks the model to write Python code. Small models (under 10B parameters)
frequently generate invalid syntax, missing imports, or logic errors.

**Symptom:** Agent errors out with `SyntaxError` or produces wrong results.

**Fix:** Switch to `ToolCallingAgent`. Function calling uses structured JSON,
which small models handle far more reliably.

```python
# Bad with small models:
# agent = CodeAgent(tools=[...], model=model)

# Good:
agent = ToolCallingAgent(tools=[...], model=model, max_steps=6)
```

All eleven labs in this project use `ToolCallingAgent` for exactly this reason.

### 6. Tool raises an unhandled exception

If a tool function raises an exception, the entire `agent.run()` can crash.

**Bad:**

```python
@tool
def divide(a: str, b: str) -> str:
    """Divide a by b.

    Args:
        a: Numerator.
        b: Denominator.
    """
    return str(float(a) / float(b))  # Crashes on b="0" or b="abc"
```

**Fixed -- wrap in try/except:**

```python
@tool
def divide(a: str, b: str) -> str:
    """Divide a by b.

    Args:
        a: Numerator.
        b: Denominator.
    """
    try:
        result = float(a) / float(b)
        return f"Result: {result}"
    except ZeroDivisionError:
        return "Error: Cannot divide by zero."
    except ValueError:
        return f"Error: '{a}' or '{b}' is not a valid number."
```

Return an error string instead of raising. The agent reads the error observation and
can adjust its approach or report the problem gracefully.

---

## Step-by-Step Debugging

**Scenario: "My agent is not using the right tool."**

### Step 1: Run the agent and capture the result

```python
from smolagents import OpenAIServerModel, ToolCallingAgent, tool

@tool
def search_docs(query: str) -> str:
    """Search the documentation for information.

    Args:
        query: The search query.
    """
    return f"Docs result for: {query}"

@tool
def search_faq(query: str) -> str:
    """Search the FAQ for common questions and answers.

    Args:
        query: The search query.
    """
    return f"FAQ result for: {query}"

model = OpenAIServerModel(
    model_id="gemma4:e2b",
    api_base="http://localhost:11434/v1",
    api_key="ollama",
)
agent = ToolCallingAgent(tools=[search_docs, search_faq], model=model, max_steps=4)

result = agent.run("What are the rate limits?")
```

### Step 2: Inspect `agent.memory.steps`

```python
for i, step in enumerate(agent.memory.steps):
    print(f"--- Step {i} ---")

    # Reasoning text (what the agent "thought")
    if hasattr(step, "model_output") and step.model_output:
        print(f"  Reasoning: {str(step.model_output)[:200]}")

    # Tool calls made in this step
    if hasattr(step, "tool_calls") and step.tool_calls:
        for tc in step.tool_calls:
            print(f"  Tool: {tc.name}")
            print(f"  Args: {tc.arguments}")
    else:
        print("  (no tool calls)")
```

**Sample output:**

```
--- Step 0 ---
  Reasoning: I should search the FAQ since rate limits are a common question.
  Tool: search_faq
  Args: {'query': 'rate limits'}
--- Step 1 ---
  Reasoning: The FAQ had the answer. I'll provide the final response.
  (no tool calls)
```

### Step 3: Check the tool descriptions the agent sees

```python
for t in agent.tools.values():
    print(f"Tool: {t.name}")
    print(f"  Description: {t.description}")
    print(f"  Inputs: {t.inputs}")
    print()
```

If two tools have nearly identical descriptions, the agent cannot distinguish them.

### Step 4: Fix the problem

Common fixes, in order of effort:

1. **Improve docstrings** -- make the first line clearly distinguish each tool.
2. **Add `system_prompt` guidance** -- tell the agent when to prefer which tool.
3. **Adjust `max_steps`** -- if the agent is running out of steps, give it more room.

```python
agent = ToolCallingAgent(
    tools=[search_docs, search_faq],
    model=model,
    max_steps=4,
    system_prompt=(
        "Use search_faq for common questions about pricing, rate limits, "
        "and account setup. Use search_docs for technical implementation details."
    ),
)
```

---

## Error Handling Patterns

### Pattern 1: Defensive tool bodies

Always return an error string instead of letting exceptions propagate.

```python
@tool
def fetch_data(url: str) -> str:
    """Fetch data from a URL.

    Args:
        url: The URL to fetch.

    Returns:
        The response body or an error message.
    """
    try:
        import urllib.request
        with urllib.request.urlopen(url, timeout=10) as resp:
            return resp.read().decode("utf-8")[:2000]
    except Exception as e:
        return f"Error fetching {url}: {type(e).__name__}: {e}"
```

The `calculator` tool in Lab 05 follows this exact pattern -- `eval()` is wrapped
in try/except, and errors are returned as strings.

### Pattern 2: Handling `agent.run()` failures

The agent can fail due to model timeouts, invalid JSON responses, or exhausting
`max_steps`. Wrap the call.

```python
def safe_run(agent, query: str, fallback: str = "Unable to process the request.") -> str:
    """Run the agent with error handling."""
    try:
        result = agent.run(query)
        if result is None or str(result).strip() == "":
            return fallback
        return str(result)
    except Exception as e:
        print(f"Agent failed: {type(e).__name__}: {e}")
        return fallback
```

### Pattern 3: Detecting max_steps exhaustion

When the agent uses all its steps without producing a final answer, you can detect
this and handle it.

```python
result = agent.run(query)
steps_used = len(agent.memory.steps)

if steps_used >= agent.max_steps:
    print(f"Warning: agent used all {agent.max_steps} steps -- answer may be incomplete")
    # Option 1: retry with higher max_steps
    # Option 2: return partial result with a caveat
    # Option 3: log for review
```

You can combine this with Langfuse scoring to track how often agents exhaust their
budget:

```python
exhausted = steps_used >= agent.max_steps
score_trace(
    "budget-exhausted",
    exhausted,
    data_type="BOOLEAN",
    comment=f"Used {steps_used}/{agent.max_steps} steps",
)
```

---

## @tool Decorator Deep Dive

### Docstring anatomy

smolagents parses the docstring to build the tool's JSON schema. Every section
matters.

```python
@tool
def analyze(text: str, mode: str) -> str:
    """Analyze text using the specified mode.          # <-- First line: tool description
                                                       #     Agent reads this to decide usage.
    Args:                                              # <-- REQUIRED. One line per parameter.
        text: The text to analyze.                     #     Format: "param_name: description"
        mode: Analysis mode: 'sentiment' or 'summary'. #     Be specific about allowed values.

    Returns:                                           # <-- Optional but recommended.
        The analysis result as a string.
    """
    ...
```

- **First line**: This is the tool's description shown to the model. Be concise but
  specific. It drives tool selection.
- **`Args:`**: One line per parameter, matching the function signature exactly.
  Missing a parameter here causes a `TypeError`.
- **`Returns:`**: Optional. Does not affect tool calling but helps document intent.

### Supported parameter types

smolagents maps Python type annotations to JSON schema types:

| Python type | JSON schema | Notes                              |
|------------|-------------|------------------------------------|
| `str`      | `string`    | The safest choice. Always works.   |
| `int`      | `integer`   | Works with most models.            |
| `float`    | `number`    | Works with most models.            |
| `bool`     | `boolean`   | Works with most models.            |

For complex inputs, use `str` and parse inside the function. Avoid `list`, `dict`,
or `Optional` types -- they may not serialize correctly to the tool schema.

```python
# Instead of taking a list, take a comma-separated string:
@tool
def search_multiple(topics: str) -> str:
    """Search for multiple topics. Separate topics with commas.

    Args:
        topics: Comma-separated list of topics to search.
    """
    topic_list = [t.strip() for t in topics.split(",")]
    results = [lookup(t) for t in topic_list]
    return "\n".join(results)
```

### Multiple tools: how the agent chooses

The agent receives all tool descriptions in its system prompt. It uses the first
line of each docstring to decide which tool to call. If descriptions overlap, the
agent may pick the wrong one.

Best practices:
- Each tool's first docstring line should be unique.
- List what the tool handles, not just what it does.
- Include example inputs when helpful: `"Available topics: python, rust, docker"`.

### Tools that call LLMs

A tool can make its own LLM call using `traced_llm_call` for nested Langfuse
traces. This is how Lab 06's `verify_claim` works.

```python
from labs._lab_common import traced_llm_call

@tool
def summarize(text: str) -> str:
    """Summarize the given text into 2-3 sentences using an LLM.

    Args:
        text: The text to summarize.

    Returns:
        A concise summary.
    """
    return traced_llm_call([
        {"role": "system", "content": "Summarize the following text in 2-3 sentences."},
        {"role": "user", "content": text},
    ])
```

In Langfuse, this appears as a generation span nested under the tool call span,
giving full visibility into what the sub-LLM produced and how many tokens it used.

### Tool composition: one tool calling another's logic

If two tools share logic, extract the shared part into a plain function (not
decorated with `@tool`) and call it from both.

```python
def _lookup(topic: str) -> str:
    """Shared lookup logic (not a tool)."""
    return DATABASE.get(topic.lower(), f"Not found: {topic}")

@tool
def quick_lookup(topic: str) -> str:
    """Quick lookup of a single topic.

    Args:
        topic: The topic to look up.
    """
    return _lookup(topic)

@tool
def detailed_lookup(topic: str) -> str:
    """Detailed lookup with context for a topic.

    Args:
        topic: The topic to look up in detail.
    """
    info = _lookup(topic)
    if info.startswith("Not found"):
        return info
    return f"Detailed info for {topic}:\n{info}\n\nSources: internal database."
```

Do not call one `@tool` function from another `@tool` function directly -- the
decorator adds wrapping logic that may interfere with nested invocations.

---

## Agent Memory & Step Inspection

### `agent.memory.steps` structure

After `agent.run()` completes, `agent.memory.steps` is a list of step objects. Each
step represents one iteration of the ReAct loop.

Key attributes on each step object:

| Attribute      | Type                | Description                                  |
|---------------|---------------------|----------------------------------------------|
| `model_output` | `str` or `None`     | The agent's reasoning text for this step     |
| `tool_calls`   | `list` or `None`    | Tool calls made in this step                 |

Each item in `tool_calls` has:

| Attribute   | Type   | Description                    |
|------------|--------|--------------------------------|
| `name`     | `str`  | The tool function name         |
| `arguments`| `dict` | The arguments passed to the tool |

### Extracting tool usage

The pattern used across all labs:

```python
def get_tools_used(agent_obj) -> list[str]:
    """Return a list of tool names called during the last run."""
    names = []
    for step in agent_obj.memory.steps:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                names.append(tc.name)
    return names
```

Usage:

```python
result = agent.run("Calculate 15% of 2500")
tools = get_tools_used(agent)
print(tools)  # ['calculator']
```

### Extracting reasoning

Get the agent's thinking from each step:

```python
def get_reasoning(agent_obj) -> list[str]:
    """Return the agent's reasoning text from each step."""
    thoughts = []
    for step in agent_obj.memory.steps:
        if hasattr(step, "model_output") and step.model_output:
            thoughts.append(str(step.model_output))
    return thoughts

for i, thought in enumerate(get_reasoning(agent)):
    print(f"Step {i}: {thought[:150]}...")
```

### Counting iterations

```python
total_steps = len(agent.memory.steps)
tools_used = get_tools_used(agent)
tool_calls = len(tools_used)

print(f"Total steps: {total_steps}")
print(f"Tool calls: {tool_calls}")
print(f"Reasoning-only steps: {total_steps - tool_calls}")
```

### Using steps for Langfuse scoring

This is the pattern from Lab 06 -- compute scores from step data and attach them
to the current Langfuse trace:

```python
from labs._lab_common import score_trace

result = agent.run(query)
tools_used = get_tools_used(agent)
step_count = len(agent.memory.steps)

# Score: did the agent use tools at all?
score_trace("tool-usage", 1.0 if tools_used else 0.0)

# Score: how many tools were called?
score_trace("tool-count", float(len(tools_used)), comment=f"Tools: {tools_used}")

# Score: efficiency (fewer steps = better, baseline is 2 tool calls)
efficiency = max(0.0, 1.0 - (len(tools_used) - 2) * 0.2)
score_trace("efficiency", efficiency,
            comment=f"{len(tools_used)} tool calls, {step_count} steps")

# Score: did the agent exhaust its step budget?
score_trace("budget-exhausted", step_count >= agent.max_steps,
            data_type="BOOLEAN",
            comment=f"Used {step_count}/{agent.max_steps} steps")
```

---

## Advanced Patterns from the Labs

### Pattern 1: Pipeline via docstring ordering (Lab 01)

smolagents has no native pipeline construct. Instead, encode the execution order
into tool docstrings and the user prompt.

**Source:** `labs/lab01_pipeline_chain/smolagents_pipeline.py`

The key is the docstring phrasing:

```python
@tool
def extract_issues(feedback: str) -> str:
    """Extract key issues from customer feedback text. Call this tool first with the raw feedback.
    ...
    """

@tool
def classify_feedback(feedback: str, issues: str) -> str:
    """Classify feedback sentiment and urgency. Call this after extract_issues with both the original feedback and extracted issues.
    ...
    """

@tool
def summarize_actions(feedback: str, issues: str, classification: str) -> str:
    """Generate an action summary with recommendations. Call this last after classify_feedback with all previous outputs.
    ...
    """
```

Combined with an explicit user prompt:

```python
result = agent.run(
    f"Process this customer feedback through the pipeline: "
    f"first call extract_issues, then classify_feedback, then summarize_actions. "
    f"Pass the original feedback and each previous output to the next tool. "
    f"Feedback: {feedback}"
)
```

**Why it works:** The agent reads "Call this tool first", "Call this after
extract_issues", and "Call this last" as sequencing instructions. The user prompt
reinforces the ordering. The ReAct loop naturally follows these instructions --
each step calls the next tool in sequence.

### Pattern 2: Router via tool selection (Lab 02)

Define one tool per route with a descriptive docstring. The agent acts as the router
by choosing which tool to call.

**Source:** `labs/lab02_router/smolagents_router.py`

```python
@tool
def handle_technical_issue(query: str) -> str:
    """Handle technical support queries: software bugs, API errors, integration issues.
    ...
    """

@tool
def handle_billing_issue(query: str) -> str:
    """Handle billing queries: invoices, payments, refunds, pricing, billing address.
    ...
    """

@tool
def handle_general_inquiry(query: str) -> str:
    """Handle general inquiries: account info, feature requests, other questions.
    ...
    """
```

Route detection after the run:

```python
ROUTE_MAP = {
    "handle_technical_issue": "technical",
    "handle_billing_issue": "billing",
    "handle_general_inquiry": "general",
}

def _detect_route(agent_obj) -> str:
    for step in reversed(agent_obj.memory.steps):
        if hasattr(step, "tool_calls") and step.tool_calls:
            tool_name = step.tool_calls[0].name
            if tool_name in ROUTE_MAP:
                return ROUTE_MAP[tool_name]
    return "general"
```

**Why `max_steps=3`:** Routing should be a single-step decision -- read the query,
pick a handler, done. A low step budget prevents the agent from overthinking.

### Pattern 3: Nested LLM calls (Lab 06)

The `verify_claim` tool in Lab 06 calls `traced_llm_call` to run a sub-LLM inside
a tool. This creates a nested generation span in Langfuse.

**Source:** `labs/lab06_react_agent/smolagents_react.py`

```python
@tool
def verify_claim(claim: str, evidence: str) -> str:
    """Verify a specific claim against provided evidence using an LLM.
    Returns VERIFIED: true/false with confidence and reason.

    Args:
        claim: The claim to verify.
        evidence: The evidence to check the claim against.
    """
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab06_verify_claim.txt")},
        {"role": "user", "content": f"Claim: {claim}\nEvidence: {evidence}"},
    ])
```

The flow is: agent reasoning -> tool call (`verify_claim`) -> sub-LLM call
(`traced_llm_call`) -> observation returned to agent. In Langfuse, you see the
agent span containing a tool span containing a generation span -- full traceability.

### Pattern 4: Plan extraction from first step (Lab 07)

When the system prompt instructs the agent to plan before acting, the plan appears
as `model_output` in the first step (before any tool calls).

**Source:** `labs/lab07_planning_agent/smolagents_planning.py`

```python
# After agent.run() completes:
plan_text = ""
for step in agent.memory.steps:
    if hasattr(step, "model_output") and step.model_output:
        plan_text = str(step.model_output)
        break  # First reasoning step contains the plan

# Log the plan to Langfuse for inspection
langfuse.update_current_span(
    metadata={"plan": plan_text[:500]},
)
```

This works because the system prompt says "First, create a plan..." -- the agent's
first action is to output its plan as reasoning text, then it begins executing
tool calls. You can use this pattern to score plan quality or to display the plan
separately from the final result.

---

## Further Reading

- [smolagents documentation](https://huggingface.co/docs/smolagents/)
- Labs using smolagents: `labs/lab01_pipeline_chain/smolagents_pipeline.py` through
  `labs/lab07_planning_agent/smolagents_planning.py`
- Barebone variants (self-contained, no shared modules): `*_barebone.py` in each lab directory
- OCR variants (document processing): `*_ocr.py` and `*_ocr_barebone.py` in labs 01-04, applying each pattern to OCR-extracted text
- Shared module: `labs/_lab_common.py` (model configuration, tracing, scoring)
- Labs guide: `docs/labs-guide.md`
- Framework comparison: `docs/agentic-framework-comparison.md`
