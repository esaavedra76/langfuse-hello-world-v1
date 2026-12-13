# LangGraph Framework Guide

## Overview

LangGraph is a graph-based orchestration framework for building stateful, multi-step AI
applications. Built on top of `langchain-core`, it models workflows as directed graphs where
**nodes** are functions and **edges** define the flow between them. Unlike simple DAG
pipelines, LangGraph supports **cyclic graphs** -- enabling evaluate-optimize loops, ReAct
reasoning cycles, and plan-execute patterns that revisit nodes until a condition is met.

This project uses **LangGraph 1.3.3** with **Langfuse 5.3.0** for observability. The [durable approval exercise](labs-guide.md#durable-approval-with-langgraph) also uses the SQLite checkpointer.

The standard LangGraph labs use `traced_llm_call()` from `labs/_lab_common.py`. Lab 15 also uses LangChain chat models via `get_langchain_chat_model()`.

## Installation & Setup

1. Use [the model guide](model-provider.md) to set the GPU endpoint and project keys. Install the locked environment with `uv sync --locked --extra google-adk`.
2. Run `uv run --no-sync scripts/check_provider.py raw`. Open the printed trace and check the output.
3. Run `uv run --no-sync labs/lab01_pipeline_chain/langgraph_pipeline.py`. Follow a single customer's complaint through extraction, classification and recommended action. Identify which step first mentions urgency.
4. Repeat with `langgraph_pipeline_barebone.py` from the same directory. Compare the inline prompt with the standard script. Both use the same model settings.

## Configuring the Model

From a script in the repository root, use the same adapter as the labs.

```python
from labs._lab_common import traced_llm_call

answer = traced_llm_call([{"role": "user", "content": "What is a trace?"}])
```

The adapter reads the selected provider, URL, key and model ID. [Gemini](gcp-gemini-guide.md) is optional. Verify tools with `uv run --no-sync scripts/check_provider.py tools` before trying the tool labs.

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
- Reads the [selected model and endpoint](model-provider.md) from the environment.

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

![LangGraph Trace Tree](images/guide-langgraph-trace-tree.svg)

- **Root span** from `@observe` on the invoke wrapper function -- uses `as_type="agent"`
  for agent labs (05-14) or `as_type="chain"` for pipeline labs (01-04)
- **Child spans** for each node (each `@observe`-decorated node function) -- default span type
- **Tool execution spans** with `as_type="tool"` for tool/MCP calls (labs 05, 09)
- **Retrieval spans** with `as_type="retriever"` for vector search steps (labs 08, 10, 11)
- **Evaluation spans** with `as_type="evaluator"` for judging/scoring steps (labs 04, 08, 10, 14)
- **Generation spans** from `traced_llm_call()` within nodes with `as_type="generation"` --
  these record model name, input messages, output text, and token usage
- **Routing decisions** as default spans (e.g., `should_continue`)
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

![Sequential Pipeline](images/guide-langgraph-sequential.svg)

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

![Conditional Routing](images/guide-langgraph-conditional.svg)

The routing function reads the `route` field set by the classify node and logs the
decision to Langfuse:

```python
@observe(name="route_decision")
def route_decision(state: RouterState) -> str:
    result = state["route"]
    langfuse.update_current_span(output=result, metadata={"route": result})
    return result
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

![Fan-Out / Fan-In](images/guide-langgraph-fanout.svg)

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

![Cyclic Evaluator-Optimizer](images/guide-langgraph-cycle.svg)

This is what makes LangGraph special -- explicit cycles in the graph. The
`add_conditional_edges` on the evaluate node can route back to optimize, which then routes
back to evaluate:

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

![ReAct Loop](images/guide-langgraph-react.svg)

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

The conditional edge function logs the routing decision to Langfuse:

```python
@observe(name="should_continue")
def should_continue(state: ReActState) -> str:
    result = END if state.get("verdict") or state["iteration"] >= MAX_ITERATIONS else "think"
    langfuse.update_current_span(
        output=result,
        metadata={"verdict": state.get("verdict"), "iteration": state["iteration"]},
    )
    return result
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

![Plan-Execute Loop](images/guide-langgraph-plan-execute.svg)

```python
@observe(name="should_continue")
def should_continue(state: PlanState) -> str:
    result = "summarize" if state["current_step"] >= len(state["plan"]) else "execute"
    langfuse.update_current_span(
        output=result,
        metadata={"current_step": state["current_step"], "total_steps": len(state["plan"])},
    )
    return result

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

8. **Track loop iterations in state and trace routing decisions.**
   For cyclic graphs, always include an `iteration` counter and a maximum iteration limit
   to prevent infinite loops. Decorate routing functions with `@observe` so the decision
   is visible in Langfuse:
   ```python
   MAX_ITERATIONS = 3

   @observe(name="should_continue")
   def should_continue(state) -> str:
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
   ```

9. **Use `score_trace()` to attach evaluation scores.**
   Numeric scores for quality metrics, boolean scores for correctness checks -- these show
   up in Langfuse dashboards for monitoring and comparison.

10. **Dynamic node creation works well for similar handlers.**
    Use a factory function (like Lab 02's `_make_handler()`) to generate multiple nodes
    that share the same structure but differ in configuration.

## Quick-Start: Your First Graph in 5 Minutes

### Example 1: Minimal 2-node graph (no LLM)

This graph does nothing useful -- it just shows the skeleton. Two nodes, linear flow,
hardcoded data.

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class MyState(TypedDict):
    text: str
    result: str

def node_a(state: MyState) -> dict:
    return {"text": state["text"].upper()}

def node_b(state: MyState) -> dict:
    return {"result": f"Processed: {state['text']}"}

graph = StateGraph(MyState)
graph.add_node("node_a", node_a)
graph.add_node("node_b", node_b)
graph.add_edge(START, "node_a")
graph.add_edge("node_a", "node_b")
graph.add_edge("node_b", END)

app = graph.compile()
result = app.invoke({"text": "hello world", "result": ""})
print(result)
# {'text': 'HELLO WORLD', 'result': 'Processed: HELLO WORLD'}
```

Key takeaway: every node receives the **full** state dict, returns a **partial** update dict,
and LangGraph merges the update into the state before the next node runs.

### Example 2: Add an LLM call to one node

Now make `node_b` call the LLM using this project's `traced_llm_call()`:

```python
from labs._lab_common import traced_llm_call, observe

class MyState(TypedDict):
    text: str
    summary: str

def node_a(state: MyState) -> dict:
    return {"text": state["text"].strip()}

@observe(name="summarize")
def node_b(state: MyState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": "Summarize in one sentence."},
        {"role": "user", "content": state["text"]},
    ])
    return {"summary": content}

graph = StateGraph(MyState)
graph.add_node("clean", node_a)
graph.add_node("summarize", node_b)
graph.add_edge(START, "clean")
graph.add_edge("clean", "summarize")
graph.add_edge("summarize", END)

app = graph.compile()
result = app.invoke({"text": "LangGraph is a framework for ...", "summary": ""})
print(result["summary"])
```

That is the full pattern: define state, write node functions, wire them with edges, compile,
invoke. Every lab in this project follows the same structure at larger scale.


## Common Pitfalls & Fixes

### 1. KeyError from uninitialized state

**Problem:** A node reads a state key that was never set because `invoke()` did not include it.

```python
class MyState(TypedDict):
    query: str
    answer: str

def answer_node(state: MyState) -> dict:
    return {"answer": "Re: " + state["query"]}

# BUG: missing "answer" key
result = app.invoke({"query": "hello"})
# KeyError: 'answer'  (raised in a downstream node that reads state["answer"])
```

**Fix:** Always initialize every key in the `invoke()` call.

```python
result = app.invoke({"query": "hello", "answer": ""})
```

This is the convention used in every lab script. See Lab 02:
`router.invoke({"query": query, "route": "", "response": ""})`.

### 2. Conditional edge returns unknown key

**Problem:** The routing function returns a string that is not in the mapping dict.

```python
def route_fn(state) -> str:
    return "premium"   # not in the mapping!

graph.add_conditional_edges(
    "classify", route_fn,
    {"technical": "technical", "billing": "billing", "general": "general"},
)

# ValueError: Expected one of ['technical', 'billing', 'general'],
#   got 'premium'
```

**Fix:** Either add the missing key to the mapping, or normalize the routing function to
always return a valid key.

```python
def route_fn(state) -> str:
    route = state["route"]
    if route not in ("technical", "billing", "general"):
        return "general"   # fallback to a known key
    return route
```

Lab 02's `classify_node` does exactly this -- it checks each category and defaults to
`"general"` if no match is found.

### 3. Infinite loops in cyclic graphs

**Problem:** A cyclic graph never terminates because the exit condition is never met and
there is no iteration guard.

```python
def should_continue(state) -> str:
    if state["converged"]:
        return "done"
    return "optimize"   # loops forever if converged never becomes True
```

This manifests as the script hanging, burning tokens indefinitely, or eventually hitting
a system-level timeout.

**Fix:** Always include a `MAX_ITERATIONS` guard and `@observe` for traceability.

```python
MAX_ITERATIONS = 3

@observe(name="should_continue")
def should_continue(state) -> str:
    if state["converged"] or state["iteration"] >= MAX_ITERATIONS:
        result = "done"
    else:
        result = "optimize"
    langfuse.update_current_span(
        output=result,
        metadata={"iteration": state["iteration"], "converged": state["converged"]},
    )
    return result
```

Every cyclic graph in this project (Labs 04, 06, 07) includes this pattern. Lab 04 uses
`MAX_ITERATIONS = 3`, Lab 06 uses `MAX_ITERATIONS = 5`.

### 4. Mutating state dict in-place

**Problem:** A node mutates a list in the state dict instead of returning a new list.
This causes subtle bugs because LangGraph's state merging logic may not detect the change,
and parallel nodes could corrupt shared references.

```python
# BUG: in-place mutation
def add_thought(state: ReActState) -> dict:
    state["thoughts"].append("new thought")   # mutates the existing list
    return {"thoughts": state["thoughts"]}    # returns the same object
```

**Fix:** Always create a new list.

```python
# CORRECT: return a new list
def add_thought(state: ReActState) -> dict:
    return {"thoughts": list(state["thoughts"]) + ["new thought"]}
```

Lab 06's `think_node` demonstrates this:
`"thoughts": list(state["thoughts"]) + [thought]`. The `list()` call creates a copy,
and `+` produces a new list object.

### 5. Fan-out executes sequentially

**Problem:** You set up fan-out edges from START to three parallel nodes, but they run
one after another instead of concurrently.

```python
graph.add_edge(START, "sentiment")
graph.add_edge(START, "features")
graph.add_edge(START, "recommendations")

# This runs sentiment, then features, then recommendations -- not in parallel
result = app.invoke({"review": "...", "sentiment": "", "features": "",
                     "recommendations": "", "summary": ""})
```

**Why:** `invoke()` is synchronous. LangGraph respects the fan-out topology but executes
each branch sequentially in the same thread.

**Fix:** Use `ainvoke()` with async node functions for true concurrent execution.

```python
import asyncio

async def sentiment_node(state: AnalysisState) -> dict:
    content = traced_llm_call([...])  # or use an async LLM call
    return {"sentiment": content}

# ... define other async nodes ...

result = asyncio.run(app.ainvoke({...}))
```

Note: this project uses synchronous `invoke()` in all labs because `traced_llm_call()` is
synchronous. The sequential execution is acceptable for the lab workloads.

### 6. Node returns None

**Problem:** A node function forgets to return a dict. Python implicitly returns `None`,
which causes an error when LangGraph tries to merge it into the state.

```python
def classify_node(state: RouterState) -> dict:
    content = traced_llm_call([...])
    route = content.strip().lower()
    # BUG: forgot the return statement!

# TypeError: expected dict, got NoneType
```

**Fix:** Always return a dict, even if it is empty.

```python
def classify_node(state: RouterState) -> dict:
    content = traced_llm_call([...])
    route = content.strip().lower()
    return {"route": route}   # don't forget this
```

A good habit: write the `return {}` line first, then fill in the keys.


## Step-by-Step Debugging

### Scenario: "My conditional edge is routing to the wrong node."

This is the most common LangGraph debugging scenario. Here is a systematic approach.

#### Step 1: Add print statements in the routing function

```python
def route_decision(state: RouterState) -> str:
    route = state["route"]
    print(f"[DEBUG route_decision] state['route'] = {route!r}")
    print(f"[DEBUG route_decision] full state keys: {list(state.keys())}")
    return route
```

Run the script. If `route` is empty or unexpected, the problem is in the upstream node that
was supposed to set `state["route"]`.

#### Step 2: Inspect state at each node via @observe metadata

Add `langfuse.update_current_span()` calls to record the state at entry and exit of each
node. This creates a permanent audit trail in Langfuse.

```python
@observe(name="classify-route")
def classify_node(state: RouterState) -> dict:
    # Log input state
    langfuse.update_current_span(
        input=state["query"],
        metadata={"state_at_entry": dict(state)},
    )

    content = traced_llm_call([...])
    route = content.strip().lower()

    # Log what we're returning
    result = {"route": route}
    langfuse.update_current_span(
        output=route,
        metadata={"raw_llm_output": content, "parsed_route": route},
    )
    return result
```

After running, open the trace in Langfuse and expand each span's metadata to see the exact
state values at each step.

#### Step 3: Check the graph structure

Verify that the edges exist and point where you expect:

```python
app = graph.compile()

# Print all nodes
print("Nodes:", list(app.get_graph().nodes))

# Print all edges -- shows source, target, and condition info
for edge in app.get_graph().edges:
    print(f"  {edge}")

# Visual check: draw the graph (requires pygraphviz or mermaid)
print(app.get_graph().draw_mermaid())
```

The `draw_mermaid()` output can be pasted into any Mermaid renderer to see the graph
visually. This catches wiring mistakes like connecting a node to END instead of the next
processing node.

#### Step 4: Common root causes

| Symptom | Cause | Fix |
|---------|-------|-----|
| Route is always `""` | Upstream node did not set the route key | Check the classify node's return dict |
| Route is `"Technical"` but mapping has `"technical"` | Case mismatch | Add `.lower()` in the routing function |
| Route matches but wrong node runs | Mapping dict maps to wrong node name | Check the string values in `add_conditional_edges` |
| Route is correct first time but wrong on retry | Previous route value persists in state | Ensure the classify node always overwrites the route |

#### Putting it all together

```python
# Debug wrapper you can drop into any routing function
@observe(name="route_decision")
def route_decision(state: RouterState) -> str:
    route = state["route"]
    valid = {"technical", "billing", "general"}
    if route not in valid:
        print(f"[WARN] Invalid route {route!r}, defaulting to 'general'")
        print(f"[WARN] Full state: {state}")
        route = "general"
    print(f"[DEBUG] Routing to: {route!r}")
    langfuse.update_current_span(output=route, metadata={"route": route})
    return route
```


## Error Handling Patterns

### 1. Wrapping LLM calls in try/except within nodes

LLM calls can fail (network errors, rate limits, malformed responses). Wrap them to avoid
crashing the entire graph.

```python
@observe(name="generate")
def generate_node(state: MyState) -> dict:
    try:
        content = traced_llm_call([
            {"role": "system", "content": "Generate an answer."},
            {"role": "user", "content": state["question"]},
        ])
        return {"answer": content, "error": None}
    except Exception as e:
        return {"answer": "", "error": f"LLM call failed: {e}"}
```

### 2. Adding error state fields

Add an `error` field to your TypedDict so any node can signal failure without crashing.

```python
class RobustState(TypedDict):
    query: str
    result: str
    error: str  # empty string means no error

# Initialize with no error
result = app.invoke({"query": "hello", "result": "", "error": ""})

# Check after execution
if result["error"]:
    print(f"Pipeline failed: {result['error']}")
else:
    print(f"Success: {result['result']}")
```

### 3. Error routing: conditional edge to an error handler node

Use the error field to route to a dedicated error-handling node.

```python
class PipelineState(TypedDict):
    query: str
    result: str
    error: str

def error_check(state: PipelineState) -> str:
    if state["error"]:
        return "handle_error"
    return "next_step"

@observe(name="handle-error")
def error_handler(state: PipelineState) -> dict:
    langfuse.update_current_span(
        metadata={"error": state["error"]},
    )
    score_trace("pipeline-error", 0.0, comment=state["error"])
    return {"result": f"Error occurred: {state['error']}"}

graph = StateGraph(PipelineState)
graph.add_node("process", process_node)
graph.add_node("next_step", next_step_node)
graph.add_node("handle_error", error_handler)
graph.add_edge(START, "process")
graph.add_conditional_edges(
    "process", error_check,
    {"next_step": "next_step", "handle_error": "handle_error"},
)
graph.add_edge("next_step", END)
graph.add_edge("handle_error", END)
```

### 4. Retry logic within a node

For transient failures, retry a few times before giving up.

```python
import time

MAX_RETRIES = 3
RETRY_DELAY = 1.0  # seconds

@observe(name="resilient-llm-call")
def resilient_node(state: MyState) -> dict:
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            content = traced_llm_call([
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": state["query"]},
            ])
            return {"answer": content, "error": ""}
        except Exception as e:
            last_error = e
            print(f"  Attempt {attempt}/{MAX_RETRIES} failed: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)  # linear backoff

    return {"answer": "", "error": f"All {MAX_RETRIES} attempts failed: {last_error}"}
```


## State Management Deep Dive

### 1. State accumulation -- how state grows across nodes

State starts as the dict you pass to `invoke()` and grows as each node returns partial
updates. LangGraph **merges** each node's return dict into the current state using simple
dict update semantics (`state.update(node_return_value)`).

```
invoke({"query": "hello", "route": "", "response": ""})
                        |
           state = {"query": "hello", "route": "", "response": ""}
                        |
                  classify_node
                  returns {"route": "technical"}
                        |
           state = {"query": "hello", "route": "technical", "response": ""}
                        |
                  technical_node
                  returns {"response": "Here is your answer..."}
                        |
           state = {"query": "hello", "route": "technical",
                    "response": "Here is your answer..."}
                        |
                       END
```

Only the keys present in the returned dict are updated. Keys not mentioned are left
unchanged. This is why nodes can be focused -- they only need to return what they changed.

### 2. List accumulation patterns

Lists need special care because Python's `list.append()` mutates in-place.

**Wrong -- in-place mutation:**

```python
def think_node(state: ReActState) -> dict:
    state["thoughts"].append("new thought")    # mutates shared reference
    return {"thoughts": state["thoughts"]}     # same object, may not trigger update
```

**Right -- create a new list:**

```python
def think_node(state: ReActState) -> dict:
    return {"thoughts": list(state["thoughts"]) + ["new thought"]}
```

**Also right -- spread operator style:**

```python
def think_node(state: ReActState) -> dict:
    return {"thoughts": [*state["thoughts"], "new thought"]}
```

Lab 06 uses the `list() + [item]` pattern consistently across `think_node` and `act_node`.
Lab 07 uses the same pattern in `execute_node`:
`{"step_results": state["step_results"] + [result]}`.

### 3. Optional vs required fields

By default, all keys in a `TypedDict` are required. Use `total=False` to make all fields
optional, or use inheritance to mix required and optional fields.

```python
class RequiredFields(TypedDict):
    query: str

class MyState(RequiredFields, total=False):
    answer: str       # optional
    error: str        # optional
    score: float      # optional
```

With this pattern, nodes can safely use `state.get("answer", "")` instead of
`state["answer"]`, avoiding `KeyError` even if the field was not initialized.

However, the convention in this project is to initialize all fields in `invoke()` and keep
`total=True` (the default). This makes the state contract explicit and catches mistakes
early.

### 4. State cleanup -- when to remove intermediate fields before END

In complex graphs, state accumulates intermediate data (debug info, raw LLM outputs,
iteration counters) that the caller does not need. You can add a cleanup node before END
to strip these fields.

```python
def cleanup_node(state: PipelineState) -> dict:
    """Remove intermediate fields, keep only the final outputs."""
    return {
        "evaluation": "",     # clear verbose eval text
        "iteration": 0,       # reset counter
    }

graph.add_node("cleanup", cleanup_node)
graph.add_edge("summarize", "cleanup")
graph.add_edge("cleanup", END)
```

Alternatively, just ignore the extra fields at the call site:

```python
result = app.invoke({...})
# Only use what you need
final_answer = result["summary"]
```

This project takes the second approach -- the `invoke()` wrapper functions (e.g.,
`refine_answer()` in Lab 04) extract only the relevant keys from the full state and return
a clean dict to the caller.


## Advanced Patterns from the Labs

### 1. Dynamic node creation with factory (Lab 02)

When multiple nodes share the same structure but differ only in configuration, use a factory
function to generate them. This avoids copy-pasting node functions.

From `labs/lab02_router/langgraph_router.py`:

```python
CATEGORIES = ["technical", "billing", "general"]

HANDLER_PROMPTS = {
    "technical": load_prompt("lab02_handle_technical.txt"),
    "billing": load_prompt("lab02_handle_billing.txt"),
    "general": load_prompt("lab02_handle_general.txt"),
}

def _make_handler(category: str):
    @observe(name=f"handle-{category}")
    def _node(state: RouterState) -> dict:
        content = traced_llm_call([
            {"role": "system", "content": HANDLER_PROMPTS[category]},
            {"role": "user", "content": state["query"]},
        ])
        return {"response": content}
    _node.__name__ = f"{category}_node"   # needed for LangGraph's node registry
    return _node

# Register all handler nodes dynamically
for cat in CATEGORIES:
    graph.add_node(cat, _make_handler(cat))
```

The key details:

- The factory captures `category` in a closure, so each generated function uses its own
  prompt and `@observe` name.
- Setting `__name__` is important -- LangGraph uses the function name internally, and
  without it all handlers would show the same name `_node`.
- Adding categories is just a matter of extending the `CATEGORIES` list and adding a
  corresponding prompt file.

### 2. Convergence detection (Lab 04)

Lab 04's evaluator-optimizer loop exits when the quality score crosses a threshold. This
is a reusable pattern for any "iterate until good enough" workflow.

From `labs/lab04_evaluator_optimizer/langgraph_eval_opt.py`:

```python
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.95

def _parse_overall(text: str) -> float:
    """Extract numeric score from LLM evaluation text."""
    for line in text.split("\n"):
        if "overall" in line.lower():
            try:
                return float(line.split(":")[-1].strip())
            except ValueError:
                pass
    return 0.5   # safe default if parsing fails

@observe(name="evaluate")
def evaluate_node(state: EvalOptState) -> dict:
    eval_text = traced_llm_call([...])
    overall = _parse_overall(eval_text)
    it = state["iteration"]
    score_trace(f"iteration-{it}-quality", overall,
                comment=f"Iteration {it} evaluation")
    return {
        "evaluation": eval_text,
        "score": overall,
        "iteration": it + 1,
        "converged": overall >= QUALITY_THRESHOLD,
    }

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
```

The pattern has four parts: (1) a parser that extracts a numeric signal from the LLM
output, (2) a state field (`converged`) that records whether the threshold was met,
(3) a routing function that checks both convergence and the iteration guard, and
(4) `@observe` tracing so the routing decision is visible in Langfuse.

### 3. Action dispatch in ReAct (Lab 06)

Lab 06's ReAct agent parses structured action strings from LLM output and dispatches them
to different functions. This is a mini command-interpreter pattern.

From `labs/lab06_react_agent/langgraph_react.py`:

```python
# In think_node: parse "Action: search(query)" from LLM output
m = re.search(r"Action:\s*(\w+)\((.+?)\)", content, re.DOTALL)
a_type = m.group(1).lower() if m else "conclude"
a_arg = m.group(2).strip().strip("'\"") if m else "false"

# In act_node: dispatch based on action type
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

    return {
        "observations": list(state["observations"]) + [obs],
        "iteration": state["iteration"] + 1,
    }
```

Reusable elements of this pattern:

- **Regex-based parsing** with a fallback (`"conclude"`) when the LLM output does not
  match the expected format.
- **Action history as a list** -- each cycle appends to `actions` and `observations`,
  building a full audit trail.
- **Separation of think and act** -- the think node decides *what* to do (and parses
  it into a structured action), the act node *executes* it. This makes each node testable
  independently.

### 4. Step tracking with scoring (Lab 07)

Lab 07's planning agent scores each step as it completes, creating a progress trace in
Langfuse.

From `labs/lab07_planning_agent/langgraph_planning.py`:

```python
@observe(name="execute-step")
def execute_node(state: PlanState) -> dict:
    idx = state["current_step"]
    step = state["plan"][idx]
    langfuse.update_current_span(input=step, metadata={"step_index": idx})

    result = _dispatch_step(step, state)

    # Score each step completion individually
    score_trace(f"step-{idx + 1}-complete", 1.0, comment=step)
    langfuse.update_current_span(output=result)

    return {
        "current_step": idx + 1,
        "step_results": state["step_results"] + [result],
    }

# After all steps, score overall plan completion
@observe(name="summarize-results")
def summarize_node(state: PlanState) -> dict:
    # ...
    completion = len(state["step_results"]) / max(len(state["plan"]), 1)
    score_trace("plan-completion", completion,
                comment=f"{len(state['step_results'])}/{len(state['plan'])} steps")
    # ...
```

This pattern gives you two levels of visibility in Langfuse:

- **Per-step scores** (`step-1-complete`, `step-2-complete`, ...) let you see which
  individual steps succeeded. If a step fails, the score is never recorded, making gaps
  visible in the dashboard.
- **Aggregate completion score** (`plan-completion`) gives a single 0.0-1.0 metric for
  the entire plan execution.

The `current_step` index also serves as the loop control variable -- the routing function
`should_continue` compares it against `len(state["plan"])` to decide whether to loop back
to execute or proceed to summarize.


## Further Reading

- LangGraph documentation: https://langchain-ai.github.io/langgraph/
- Labs using LangGraph: `labs/lab01_pipeline_chain/langgraph_pipeline.py` through
  `labs/lab07_planning_agent/langgraph_planning.py`
- Barebone variants (self-contained, no shared modules): `*_barebone.py` in each lab directory
- OCR variants (document processing): `*_ocr.py` and `*_ocr_barebone.py` in labs 01-04, applying each pattern to OCR-extracted text
- Labs guide: `docs/labs-guide.md`
- Langfuse observability research: `docs/langfuse-agentic-observability-research.md`
- Agentic framework comparison: `docs/agentic-framework-comparison.md`
