---
name: langfuse-langgraph
description: Guide for integrating LangGraph with Langfuse observability. Covers manual @observe instrumentation per node, generation tracking, state management, graph patterns (sequential, conditional, cyclic), and known pitfalls. Use when adding Langfuse to a LangGraph project or debugging trace issues.
allowed-tools: Read, Grep, Glob, Bash(pip *, python *), WebFetch(domain:langfuse.com,domain:langchain-ai.github.io)
---

# LangGraph + Langfuse Integration Guide

For core Langfuse SDK v4 usage (tracing, scores, sessions, prompts, cost tracking, pitfalls), see the **langfuse-setup** skill. This guide covers LangGraph-specific integration patterns.

---

## 1. How It Works

LangGraph does **not** emit OpenTelemetry spans like Pydantic AI or smolagents do. There is no automatic tracing — you must manually decorate each graph node with `@observe` and explicitly log LLM calls as generation spans. The Langfuse SDK sends these spans directly to the Langfuse server API over HTTP (no external OTEL Collector needed).

```python
from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()
```

**Key distinction:** Although LangGraph depends on `langchain-core`, you do NOT need `langchain-openai`. LLM calls can go through the standard OpenAI SDK or any client, with manual Langfuse instrumentation via `@observe(as_type="generation")`.

---

## 2. Instrumenting Nodes

### Every node gets @observe

Each graph node should be decorated with `@observe()`. This creates a child span in Langfuse for every node execution, forming a tree that mirrors the graph's execution path.

```python
from langfuse import observe

@observe(name="extract-issues")
def extract_node(state: PipelineState) -> dict:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": EXTRACT_PROMPT},
            {"role": "user", "content": state["feedback"]},
        ],
    )
    content = response.choices[0].message.content
    langfuse.update_current_span(output=content)
    return {"issues": content}
```

### Tracking LLM calls as generations

For full observability (model name, token usage, cost), wrap LLM calls with `@observe(as_type="generation")`:

```python
@observe(as_type="generation")
def traced_llm_call(messages: list[dict], *, model: str = "gpt-4o") -> str:
    """LLM call with Langfuse generation tracking."""
    langfuse.update_current_generation(input=messages, model=model)
    response = client.chat.completions.create(model=model, messages=messages)
    content = response.choices[0].message.content or ""
    langfuse.update_current_generation(
        output=content,
        usage_details={
            "input": response.usage.prompt_tokens,
            "output": response.usage.completion_tokens,
        },
    )
    return content
```

Then use it in nodes:

```python
@observe(name="classify-feedback")
def classify_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": CLASSIFY_PROMPT},
        {"role": "user", "content": f"Feedback: {state['feedback']}\nIssues: {state['issues']}"},
    ])
    langfuse.update_current_span(output=content)
    return {"classification": content}
```

### Root trace for the full graph

Wrap `graph.invoke()` in `@observe` to create a root observation containing all node spans as children. Use `as_type="chain"` for pipeline wrappers or `as_type="agent"` for agentic entry points:

```python
@observe(name="pipeline-chain", as_type="chain")
def run_pipeline(feedback: str) -> dict:
    langfuse.update_current_span(
        input=feedback,
        metadata={"pattern": "pipeline-chain", "framework": "langgraph"},
    )
    result = pipeline.invoke(
        {"feedback": feedback, "issues": "", "classification": "", "summary": ""}
    )
    langfuse.update_current_span(output=result["summary"])
    return result
```

### Propagating context

```python
with propagate_attributes(
    tags=["pipeline", "langgraph"],
    metadata={"pattern": "pipeline-chain"},
    user_id="alice",
    session_id="sess-1",
):
    result = run_pipeline(feedback)
langfuse.flush()
```

### Trace tree structure

Each observation in the trace has a **type** that controls how Langfuse renders it. Use `as_type` to assign specialized types:

| Layer | Type | Decorator | Method |
|-------|------|-----------|--------|
| Entry point | `agent` or `chain` | `@observe(name="...", as_type="agent")` | `update_current_span()` |
| Node spans | span (default) | `@observe(name="...")` | `update_current_span()` |
| Tool execution | `tool` | `@observe(name="execute-tool", as_type="tool")` | `update_current_span()` |
| Retrieval | `retriever` | `@observe(name="retrieve", as_type="retriever")` | `update_current_span()` |
| Evaluation | `evaluator` | `@observe(name="evaluate", as_type="evaluator")` | `update_current_span()` |
| LLM calls | `generation` | `@observe(as_type="generation")` | `update_current_generation()` |
| Routing decisions | span | `@observe(name="should_continue")` | — |
| Scores | — | — | `create_score()` |

**Type usage across labs:**

- **`agent`** — top-level entry functions: `check_claim`, `execute_goal`, `run_a2a` (labs 05+)
- **`chain`** — pipeline wrappers: `run_pipeline`, `route_and_handle`, `analyze_review`, `eval_opt_loop` (labs 01-04)
- **`tool`** — `execute_tool()` functions (labs 05, 09)
- **`retriever`** — `retrieve_node()`, `graph_traverse_node()` (labs 08, 10, 11)
- **`evaluator`** — `evaluate_node()`, `judge_node()`, `rerank_node()` (labs 04, 08, 10, 14)
- **`generation`** — `traced_llm_call()` (all labs)
- **span (no `as_type`)** — routing/node functions: `should_continue`, `think`, `act`

---

## 3. State Management

### StateGraph and TypedDict

Every LangGraph graph starts with a state type:

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class PipelineState(TypedDict):
    feedback: str
    issues: str
    classification: str
    summary: str

graph = StateGraph(PipelineState)
```

Nodes receive the full state dict and return a **partial update** — only the keys that changed:

```python
def my_node(state: PipelineState) -> dict:
    return {"issues": "extracted issues here"}  # only updates 'issues'
```

**Important:** Initialize all state fields when calling `invoke()` to avoid `KeyError`:

```python
result = pipeline.invoke(
    {"feedback": user_input, "issues": "", "classification": "", "summary": ""}
)
```

---

## 4. Graph Patterns

### Sequential pipeline

```python
graph = StateGraph(PipelineState)
graph.add_node("extract", extract_node)
graph.add_node("classify", classify_node)
graph.add_node("summarize", summarize_node)
graph.add_edge(START, "extract")
graph.add_edge("extract", "classify")
graph.add_edge("classify", "summarize")
graph.add_edge("summarize", END)
pipeline = graph.compile()
```

### Conditional routing

```python
@observe(name="route_decision")
def route_decision(state: RouterState) -> str:
    result = state["route"]  # must match a key in the mapping
    langfuse.update_current_span(output=result, metadata={"route": result})
    return result

graph.add_conditional_edges(
    "classify",
    route_decision,
    {"technical": "technical", "billing": "billing", "general": "general"},
)
```

**Critical:** The routing function must return a string that exactly matches a key in the mapping dict. Always decorate with `@observe` so the routing decision is visible in Langfuse traces.

### Fan-out / fan-in (parallelization)

```python
# Fan-out from START
graph.add_edge(START, "sentiment")
graph.add_edge(START, "features")
graph.add_edge(START, "recommendations")

# Fan-in to aggregate
graph.add_edge("sentiment", "aggregate")
graph.add_edge("features", "aggregate")
graph.add_edge("recommendations", "aggregate")
graph.add_edge("aggregate", END)
```

Each parallel node should write to a different state key to avoid conflicts. In synchronous mode (`invoke()`), fan-out branches execute sequentially. For true concurrency, use `await app.ainvoke()` with async node functions.

### Cyclic graphs (evaluate-optimize loops)

```python
@observe(name="should_continue")
def should_continue(state: EvalOptState) -> str:
    if state["converged"] or state["iteration"] >= MAX_ITERATIONS:
        result = "done"
    else:
        result = "optimize"
    langfuse.update_current_span(
        output=result,
        metadata={"score": state["score"], "iteration": state["iteration"],
                  "converged": state["converged"]},
    )
    return result

graph.add_edge("generate", "evaluate")
graph.add_conditional_edges(
    "evaluate", should_continue,
    {"optimize": "optimize", "done": END},
)
graph.add_edge("optimize", "evaluate")  # loop back
```

Always include an `iteration` counter and max limit to prevent infinite loops. Always decorate routing functions with `@observe` so the decision and relevant state are visible in Langfuse.

### Dynamic node creation

Use a factory function for nodes that share structure but differ in config:

```python
def _make_handler(category: str):
    @observe(name=f"handle-{category}")
    def _node(state: RouterState) -> dict:
        content = traced_llm_call([
            {"role": "system", "content": HANDLER_PROMPTS[category]},
            {"role": "user", "content": state["query"]},
        ])
        return {"response": content}
    _node.__name__ = f"{category}_node"
    return _node

for cat in ["technical", "billing", "general"]:
    graph.add_node(cat, _make_handler(cat))
```

---

## 5. Scoring Traces

```python
# Inside an @observe-decorated function
langfuse.score_current_trace(name="pipeline-completeness", value=1.0)

# Per-iteration scoring in loops
langfuse.create_score(
    trace_id=langfuse.get_current_trace_id(),
    name=f"iteration-{iteration}-quality",
    value=score,
    comment=f"Iteration {iteration} evaluation",
)

# Boolean score
langfuse.score_current_trace(
    name="routing-accuracy",
    value=is_correct,
    data_type="BOOLEAN",
    comment=f"Routed to '{route}', expected '{expected}'",
)
```

---

## 6. Known Pitfalls

### No auto-tracing — manual instrumentation required

Unlike Pydantic AI and smolagents, LangGraph does not emit OTEL spans. Every node needs `@observe`, and every LLM call needs explicit generation tracking via `traced_llm_call()` (with `@observe(as_type="generation")` + `update_current_generation()`). Missing a decorator means missing data in Langfuse — you'll see spans but no generations (no system prompts, no input/output, no model name). This applies to both standard and barebone scripts.

### update_current_generation() silently fails on spans

If you use `@observe(name="...")` without `as_type="generation"` and call `update_current_generation()`, it does nothing and raises no error. For LLM calls, always use `@observe(as_type="generation")`.

### Conditional edge routing must return exact string matches

If your mapping is `{"optimize": "optimize", "done": END}`, your routing function must return `"optimize"` or `"done"` — any other value causes a runtime error.

### Fan-out is sequential in sync mode

`invoke()` runs fan-out branches one at a time. For true parallelism, use async node functions with `await app.ainvoke()`.

### langchain-openai is not required

LangGraph depends on `langchain-core` but you do not need `langchain-openai` or any LangChain model wrappers. Use the OpenAI SDK directly (or any client) with manual Langfuse instrumentation.
