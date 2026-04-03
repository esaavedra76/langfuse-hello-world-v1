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

This project uses **smolagents 1.22.0** with **Langfuse SDK 4.0.6**. All seven labs
(lab01 through lab07) include a smolagents implementation.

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

- **Root span**: from the `@observe` wrapper -- carries input, output, metadata, scores.
- **Agent loop**: auto-traced child spans from smolagents' OTEL instrumentation.
- **Tool calls**: each tool invocation appears as a sub-span.
- **LLM generations**: both agent reasoning calls and sub-calls inside tools.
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

## Further Reading

- [smolagents documentation](https://huggingface.co/docs/smolagents/)
- Labs using smolagents: `labs/lab01_pipeline_chain/smolagents_pipeline.py` through
  `labs/lab07_planning_agent/smolagents_planning.py`
- Barebone variants (self-contained, no shared modules): `*_barebone.py` in each lab directory
- OCR variants (document processing): `*_ocr.py` and `*_ocr_barebone.py` in labs 01-04, applying each pattern to OCR-extracted text
- Shared module: `labs/_lab_common.py` (model configuration, tracing, scoring)
- Labs guide: `docs/labs-guide.md`
- Framework comparison: `docs/agentic-framework-comparison.md`
