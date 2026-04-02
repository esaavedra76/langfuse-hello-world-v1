# LangGraph Framework Guide

## Overview

LangGraph is a graph-based orchestration framework for building stateful, multi-step AI
applications. Built on top of `langchain-core`, it models workflows as directed graphs where
**nodes** are functions and **edges** define the flow between them. Unlike simple DAG
pipelines, LangGraph supports **cyclic graphs** -- enabling evaluate-optimize loops, ReAct
reasoning cycles, and plan-execute patterns that revisit nodes until a condition is met.

This project uses **LangGraph 1.1.4** with **Langfuse 4.0.6** for observability.

**Key distinction:** Although LangGraph depends on `langchain-core`, this project does **not**
install `langchain-openai`. All LLM calls go through the project's unified `llm_client.py`
(via `traced_llm_call()` and `call_llm()` in `labs/_lab_common.py`). This keeps the
dependency footprint small and routes every model call through the same Ollama / Azure /
GCP client that every other lab script uses.

## Installation & Setup

```bash
uv add "langgraph>=1.1.4,<2"
```

This installs `langchain-core` as a transitive dependency. We do **not** install
`langchain-openai` -- lab scripts use the project's `llm_client.py` via `traced_llm_call()`
for all LLM calls.

The project's `pyproject.toml` already includes the dependency:

```toml
dependencies = [
    "langgraph>=1.1.4,<2",
    # ...
]
```

## Core Concepts

### StateGraph and TypedDict

Every LangGraph graph starts with a **state type** -- a `TypedDict` that defines all the
data flowing through the graph. Nodes read from this state and return partial updates that
get merged back in.

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class MyState(TypedDict):
    query: str
    answer: str

graph = StateGraph(MyState)
```

Real example from Lab 01 (`labs/lab01_pipeline_chain/langgraph_pipeline.py`):

```python
class PipelineState(TypedDict):
    feedback: str
    issues: str
    classification: str
    summary: str
```

Real example from Lab 04 (`labs/lab04_evaluator_optimizer/langgraph_eval_opt.py`), showing
how state tracks loop control fields:

```python
class EvalOptState(TypedDict):
    question: str
    answer: str
    evaluation: str
    score: float
    iteration: int
    converged: bool
```

### Nodes

Nodes are plain Python functions that receive the full state dict and return a **partial
update** -- a dict containing only the keys that changed. LangGraph merges the returned
dict into the current state.

```python
def my_node(state: MyState) -> dict:
    return {"answer": "processed: " + state["query"]}
```

Add nodes to the graph with:

```python
graph.add_node("my_node", my_node)
```

### Edges

LangGraph provides several edge types for connecting nodes:

**Sequential edges** -- unconditional flow from one node to the next:

```python
graph.add_edge("a", "b")
```

**From START** -- designate the entry point:

```python
graph.add_edge(START, "first_node")
```

**To END** -- designate a terminal node:

```python
graph.add_edge("last_node", END)
```

**Conditional edges** -- route to different nodes based on a function's return value:

```python
graph.add_conditional_edges(
    "classify",
    route_fn,                # function that returns a string key
    {"tech": "tech_handler", "billing": "billing_handler"},
)
```

The routing function receives the current state and returns a string. That string must match
one of the keys in the mapping dict.

### Compiling and Invoking

After defining nodes and edges, compile the graph into a runnable app:

```python
graph = StateGraph(MyState)
# ... add nodes and edges ...
app = graph.compile()
result = app.invoke({"query": "hello", "answer": ""})
```

**Important:** Initialize all state fields when calling `invoke()`. Uninitialized fields
can cause `KeyError` in nodes that read them. The convention in this project is to pass
empty defaults:

```python
result = pipeline.invoke(
    {"feedback": feedback, "issues": "", "classification": "", "summary": ""}
)
```

## Making LLM Calls (Without langchain-openai)

This is a key architectural choice. Instead of using LangChain's `ChatOpenAI` or similar
wrappers, every LangGraph node in this project calls the LLM through the shared
`labs/_lab_common.py` module. This means:

- One unified LLM client for all frameworks (Pydantic AI, LangGraph, smolagents)
- No `langchain-openai` dependency
- Automatic Langfuse generation tracking via `@observe(as_type="generation")`
- Works with Ollama, Azure OpenAI, GCP Gemini, or plain OpenAI -- just change `.env`

### traced_llm_call() -- with Langfuse tracing

This is the primary function used in LangGraph nodes. It logs the model, input messages,
output content, and token usage to Langfuse as a generation span:

```python
from labs._lab_common import traced_llm_call

content = traced_llm_call([
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": state["query"]},
])
```

Under the hood (`labs/_lab_common.py`):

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

### call_llm() -- without tracing

For cases where you need the raw response and usage stats without Langfuse overhead:

```python
from labs._lab_common import call_llm

content, usage = call_llm([
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hello"},
])
# usage = {"input": 12, "output": 45}
```

Under the hood:

```python
def call_llm(
    messages: list[dict],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.7,
) -> tuple[str, dict]:
    """Call the LLM via the unified client. Returns (content, usage_dict)."""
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
```

## Langfuse Integration Deep Dive

### Strategy: @observe on Every Node

Each graph node is decorated with `@observe()`. This creates a child span in Langfuse for
every node execution, forming a tree of spans that mirrors the graph's execution path.

```python
from labs._lab_common import langfuse, observe, traced_llm_call

@observe(name="extract-issues")
def extract_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": EXTRACT_SYS},
        {"role": "user", "content": state["feedback"]},
    ])
    langfuse.update_current_span(output=content)
    return {"issues": content}
```

The `langfuse.update_current_span(output=content)` call records the node's output on its
span, making it visible in the Langfuse trace UI.

### Root Trace for the Full Graph

Wrap the `graph.invoke()` call in its own `@observe` function to create a root span that
contains all the node spans as children:

```python
@observe(name="pipeline-chain")
def run_pipeline(feedback: str) -> dict:
    langfuse.update_current_span(
        input=feedback,
        metadata={"pattern": "pipeline-chain", "framework": "langgraph"},
    )

    result = pipeline.invoke(
        {"feedback": feedback, "issues": "", "classification": "", "summary": ""}
    )

    score_trace("pipeline-completeness", 1.0, comment="All stages produced output")
    langfuse.update_current_span(output=result["summary"])
    return result
```

### What Shows Up in Langfuse

A typical trace tree looks like this:

```
pipeline-chain (root span)
  +-- extract-issues (span)
  |     +-- traced_llm_call (generation)
  +-- classify-feedback (span)
  |     +-- traced_llm_call (generation)
  +-- summarize-actions (span)
        +-- traced_llm_call (generation)
```

- **Root span** from `@observe` on the invoke wrapper function
- **Child spans** for each node (each `@observe`-decorated node function)
- **Generation spans** from `traced_llm_call()` within nodes -- these record model name,
  input messages, output text, and token usage
- **Scores** attached to the root trace via `score_trace()`

### Propagating Attributes (Tags & Metadata)

Use `propagate_attributes` as a context manager around the top-level call to attach tags
and metadata to the entire trace:

```python
from labs._lab_common import propagate_attributes

with propagate_attributes(
    tags=["lab-01", "pipeline", "langgraph"],
    metadata={"pattern": "pipeline-chain"},
):
    result = run_pipeline(feedback)
```

### Scoring and Metadata

Attach scores to the current trace for evaluation and filtering in Langfuse:

```python
from labs._lab_common import score_trace

# Numeric score
score_trace("pipeline-completeness", 1.0, comment="All stages produced output")

# Boolean score
score_trace("routing-accuracy", is_correct, data_type="BOOLEAN",
            comment=f"Routed to '{route}', expected '{expected}'")

# Metadata on the current span
langfuse.update_current_span(metadata={"route": selected_route, "correct": is_correct})
```

## Graph Patterns from the Labs

### Sequential Pipeline (Lab 01)

**Pattern:** Linear chain where each node's output feeds into the next.

**File:** `labs/lab01_pipeline_chain/langgraph_pipeline.py`

```
START -> extract -> classify -> summarize -> END
```

Graph construction:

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

Each node reads the accumulated state and adds its output. The classify node, for example,
reads both the original `feedback` and the `issues` extracted by the previous node:

```python
@observe(name="classify-feedback")
def classify_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": CLASSIFY_SYS},
        {"role": "user", "content": f"Original feedback: {state['feedback']}\n\n"
                                    f"Extracted issues:\n{state['issues']}"},
    ])
    langfuse.update_current_span(output=content)
    return {"classification": content}
```

### Conditional Routing (Lab 02)

**Pattern:** A classifier node inspects the input and routes to one of several specialized
handler nodes.

**File:** `labs/lab02_router/langgraph_router.py`

```
START -> classify -> (conditional) -> technical -> END
                                   -> billing   -> END
                                   -> general   -> END
```

The routing function reads the `route` field set by the classify node:

```python
def route_decision(state: RouterState) -> str:
    return state["route"]
```

Graph construction with `add_conditional_edges`:

```python
graph = StateGraph(RouterState)
graph.add_node("classify", classify_node)
for cat in CATEGORIES:
    graph.add_node(cat, _make_handler(cat))

graph.add_edge(START, "classify")
graph.add_conditional_edges(
    "classify",
    route_decision,
    {"technical": "technical", "billing": "billing", "general": "general"},
)
for cat in CATEGORIES:
    graph.add_edge(cat, END)

router = graph.compile()
```

The handler nodes are created dynamically with a factory function, each decorated with
its own `@observe` name:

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
```

### Fan-Out / Fan-In Parallelization (Lab 03)

**Pattern:** Multiple edges from START fan out to parallel analysis nodes, which all
converge (fan-in) to a single aggregator node.

**File:** `labs/lab03_parallelization/langgraph_parallel.py`

```
        +-- sentiment ------+
START --+-- features -------+-- aggregate -> END
        +-- recommendations-+
```

Graph construction:

```python
graph = StateGraph(AnalysisState)
graph.add_node("sentiment", sentiment_node)
graph.add_node("features", feature_node)
graph.add_node("recommendations", recommend_node)
graph.add_node("aggregate", aggregate_node)

# Fan-out from START
graph.add_edge(START, "sentiment")
graph.add_edge(START, "features")
graph.add_edge(START, "recommendations")

# Fan-in to aggregate
graph.add_edge("sentiment", "aggregate")
graph.add_edge("features", "aggregate")
graph.add_edge("recommendations", "aggregate")
graph.add_edge("aggregate", END)

analyzer = graph.compile()
```

Each parallel node writes to a different state key, so their outputs do not conflict:

```python
@observe(name="analyze-sentiment")
def sentiment_node(state: AnalysisState) -> dict:
    content = _llm_node(SENTIMENT_PROMPT, state["review"])
    langfuse.update_current_span(output=content)
    return {"sentiment": content}

@observe(name="extract-features")
def feature_node(state: AnalysisState) -> dict:
    content = _llm_node(FEATURE_PROMPT, state["review"])
    langfuse.update_current_span(output=content)
    return {"features": content}
```

The aggregator reads all three results and produces a unified summary:

```python
@observe(name="aggregate-results")
def aggregate_node(state: AnalysisState) -> dict:
    combined = (
        f"Sentiment Analysis:\n{state['sentiment']}\n\n"
        f"Feature Extraction:\n{state['features']}\n\n"
        f"Recommendations:\n{state['recommendations']}"
    )
    content = _llm_node(AGGREGATE_PROMPT,
        f"Review: {state['review']}\n\nAnalysis results:\n{combined}")
    langfuse.update_current_span(output=content)
    return {"summary": content}
```

**Note on parallelism:** In synchronous mode (`invoke()`), fan-out nodes execute
sequentially. For true concurrent execution, use `await app.ainvoke()` with async node
functions.

### Cyclic Graph: Evaluator-Optimizer Loop (Lab 04)

**Pattern:** Generate an answer, evaluate it, and if the quality score is below a threshold,
optimize and re-evaluate -- looping until the answer is good enough or a max iteration
count is reached.

**File:** `labs/lab04_evaluator_optimizer/langgraph_eval_opt.py`

```
START -> generate -> evaluate --(score >= threshold)--> END
                        ^    \
                        |     \--(score < threshold)
                        |              |
                        +-- optimize <-+
```

This is what makes LangGraph special -- explicit cycles in the graph. The
`add_conditional_edges` on the evaluate node can route back to optimize, which then routes
back to evaluate:

```python
def should_continue(state: EvalOptState) -> str:
    if state["converged"] or state["iteration"] >= MAX_ITERATIONS:
        return "done"
    return "optimize"

graph = StateGraph(EvalOptState)
graph.add_node("generate", generate_node)
graph.add_node("evaluate", evaluate_node)
graph.add_node("optimize", optimize_node)
graph.add_edge(START, "generate")
graph.add_edge("generate", "evaluate")
graph.add_conditional_edges(
    "evaluate", should_continue,
    {"optimize": "optimize", "done": END},
)
graph.add_edge("optimize", "evaluate")  # Loop back!
loop = graph.compile()
```

The state tracks iteration count and convergence status:

```python
@observe(name="evaluate")
def evaluate_node(state: EvalOptState) -> dict:
    eval_text = traced_llm_call([
        {"role": "system", "content": SYS_EVAL},
        {"role": "user", "content": f"Question: {state['question']}\n\n"
                                    f"Answer: {state['answer']}"},
    ])
    overall = _parse_overall(eval_text)
    it = state["iteration"]
    score_trace(f"iteration-{it}-quality", overall, comment=f"Iteration {it} evaluation")
    return {
        "evaluation": eval_text, "score": overall,
        "iteration": it + 1, "converged": overall >= QUALITY_THRESHOLD,
    }
```

### ReAct Loop (Lab 06)

**Pattern:** The agent alternates between thinking (reasoning about what to do) and acting
(executing a tool or concluding). After each act, a conditional edge decides whether to
loop back to think or terminate.

**File:** `labs/lab06_react_agent/langgraph_react.py`

```
START -> think -> act --(has verdict or max iterations)--> END
                  |
                  +--("think" again)-> think
```

State uses lists for the thought/action/observation history:

```python
class ReActState(TypedDict):
    claim: str
    thoughts: list
    actions: list
    observations: list
    iteration: int
    verdict: str
```

Graph construction:

```python
graph = StateGraph(ReActState)
graph.add_node("think", think_node)
graph.add_node("act", act_node)
graph.add_edge(START, "think")
graph.add_edge("think", "act")
graph.add_conditional_edges(
    "act", should_continue,
    {"think": "think", END: END},
)
react_agent = graph.compile()
```

The conditional edge function:

```python
def should_continue(state: ReActState) -> str:
    return END if state.get("verdict") or state["iteration"] >= MAX_ITERATIONS else "think"
```

The think node parses the LLM output to extract an action (search, verify, or conclude):

```python
@observe(name="think")
def think_node(state: ReActState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": load_prompt("lab06_react_think.txt")},
        {"role": "user", "content": f"Claim: {state['claim']}\n\n"
                                    f"History:\n{_format_history(state)}"},
    ])
    # Parse "Action: search(query)" or "Action: conclude(true/false)"
    m = re.search(r"Action:\s*(\w+)\((.+?)\)", content, re.DOTALL)
    a_type = m.group(1).lower() if m else "conclude"
    a_arg = m.group(2).strip().strip("'\"") if m else "false"

    result: dict = {
        "thoughts": list(state["thoughts"]) + [thought],
        "actions": list(state["actions"]) + [f"{a_type}({a_arg})"],
    }
    if a_type == "conclude":
        result["verdict"] = "true" if "true" in a_arg.lower() else "false"
    return result
```

The act node dispatches to a tool function or the LLM based on the action type:

```python
@observe(name="act")
def act_node(state: ReActState) -> dict:
    last = state["actions"][-1] if state["actions"] else ""
    m = re.match(r"(\w+)\((.+)\)", last)
    a_type, a_arg = (m.group(1), m.group(2)) if m else ("", "")

    if a_type == "search":
        obs = search_facts(a_arg)
    elif a_type == "verify":
        obs = traced_llm_call([
            {"role": "system", "content": load_prompt("lab06_verify_claim.txt")},
            {"role": "user", "content": f"Claim: {state['claim']}\nEvidence: {a_arg}"},
        ])
    else:
        obs = f"Concluded: {state.get('verdict', 'unknown')}"
    return {"observations": list(state["observations"]) + [obs],
            "iteration": state["iteration"] + 1}
```

### Plan-Execute Loop (Lab 07)

**Pattern:** An LLM creates a plan (list of steps), then a loop executes each step one at
a time. When all steps are done, a summarizer produces the final output.

**File:** `labs/lab07_planning_agent/langgraph_planning.py`

```
START -> plan -> execute --(more steps)--> execute (loop)
                    |
                    +--(all done)--> summarize -> END
```

```python
def should_continue(state: PlanState) -> str:
    return "summarize" if state["current_step"] >= len(state["plan"]) else "execute"

graph = StateGraph(PlanState)
graph.add_node("plan", plan_node)
graph.add_node("execute", execute_node)
graph.add_node("summarize", summarize_node)
graph.add_edge(START, "plan")
graph.add_edge("plan", "execute")
graph.add_conditional_edges(
    "execute", should_continue,
    {"execute": "execute", "summarize": "summarize"},
)
graph.add_edge("summarize", END)
planner = graph.compile()
```

The execute node tracks progress with a `current_step` index and dispatches to different
tool functions based on the plan step's content:

```python
@observe(name="execute-step")
def execute_node(state: PlanState) -> dict:
    idx = state["current_step"]
    step = state["plan"][idx]
    langfuse.update_current_span(input=step, metadata={"step_index": idx})
    result = _dispatch_step(step, state)
    score_trace(f"step-{idx + 1}-complete", 1.0, comment=step)
    langfuse.update_current_span(output=result)
    return {"current_step": idx + 1, "step_results": state["step_results"] + [result]}
```

The dispatch function parses structured tool calls from the plan steps:

```python
def _dispatch_step(step: str, state: PlanState) -> str:
    m = re.search(r"RESEARCH\(([^)]+)\)", step, re.IGNORECASE)
    if m:
        return research_topic(m.group(1).strip().strip("'\""))

    m = re.search(r"COMPARE\(([^,]+),\s*([^,]+),\s*([^)]+)\)", step, re.IGNORECASE)
    if m:
        info1 = research_topic(m.group(1).strip().strip("'\""))
        info2 = research_topic(m.group(2).strip().strip("'\""))
        return compare_items(info1, info2, m.group(3).strip().strip("'\""))

    # Fallback: let LLM execute the step
    context = "\n".join(state["step_results"][-3:]) if state["step_results"] else "(none)"
    return traced_llm_call([
        {"role": "system", "content": "Execute this research step. Be concise."},
        {"role": "user", "content": f"Goal: {state['goal']}\nStep: {step}\n"
                                    f"Previous results:\n{context}"},
    ])
```

## Tips & Best Practices

1. **Initialize all state fields in `invoke()`.**
   Pass empty defaults for every key in your TypedDict to avoid `KeyError` exceptions:
   ```python
   result = graph.invoke({
       "query": user_input, "route": "", "response": "",
   })
   ```

2. **Use `@observe` on every node for comprehensive Langfuse traces.**
   This creates a clean span tree that mirrors the graph execution. Add
   `langfuse.update_current_span(output=...)` to record each node's output.

3. **Use `traced_llm_call()` for automatic generation tracking.**
   Every LLM call inside a node gets logged as a generation span with model name, input
   messages, output text, and token usage -- without any extra code.

4. **Conditional edge routing functions must return strings that match the mapping keys.**
   If your mapping is `{"optimize": "optimize", "done": END}`, your routing function must
   return either `"optimize"` or `"done"` -- no other values.

5. **Fan-out nodes execute sequentially in sync mode.**
   `invoke()` runs fan-out branches one at a time. For true parallelism, use async node
   functions with `await app.ainvoke()`.

6. **Keep node functions focused -- one responsibility per node.**
   A node should do one thing: call the LLM, parse a result, execute a tool, or aggregate
   data. Split complex logic across multiple nodes connected by edges.

7. **Use `propagate_attributes()` for trace-level tags and metadata.**
   Wrap your top-level call in `propagate_attributes(tags=[...], metadata={...})` to make
   traces filterable in the Langfuse UI.

8. **Track loop iterations in state.**
   For cyclic graphs, always include an `iteration` counter and a maximum iteration limit
   to prevent infinite loops:
   ```python
   MAX_ITERATIONS = 3
   def should_continue(state) -> str:
       if state["converged"] or state["iteration"] >= MAX_ITERATIONS:
           return "done"
       return "optimize"
   ```

9. **Use `score_trace()` to attach evaluation scores.**
   Numeric scores for quality metrics, boolean scores for correctness checks -- these show
   up in Langfuse dashboards for monitoring and comparison.

10. **Dynamic node creation works well for similar handlers.**
    Use a factory function (like Lab 02's `_make_handler()`) to generate multiple nodes
    that share the same structure but differ in configuration.

## Further Reading

- LangGraph documentation: https://langchain-ai.github.io/langgraph/
- Labs using LangGraph: `labs/lab01_pipeline_chain/langgraph_pipeline.py` through
  `labs/lab07_planning_agent/langgraph_planning.py`
- Labs guide: `docs/labs-guide.md`
- Langfuse observability research: `docs/langfuse-agentic-observability-research.md`
- Agentic framework comparison: `docs/agentic-framework-comparison.md`
