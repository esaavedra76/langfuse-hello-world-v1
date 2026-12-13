# Langfuse Observability for Agentic AI Systems - Deep Research

> **Research Date**: March 2026
> **Langfuse SDK Version**: Python SDK v4 (OpenTelemetry-native)
> These research examples use the previous SDK. For the current workshop, follow [First steps](first-steps.md) and the [version matrix](framework-upgrade.md).
> **Server Version**: Self-hosted v3.163.0
> For current SDK examples and versions, see the [framework upgrade guide](framework-upgrade.md).

---

## Table of Contents

1. [Tracing Primitives](#1-tracing-primitives)
2. [Python SDK v4 Patterns](#2-python-sdk-v4-patterns)
3. [Agent-Specific Tracing](#3-agent-specific-tracing)
4. [Multi-Agent Tracing](#4-multi-agent-tracing)
5. [Evaluation in Langfuse](#5-evaluation-in-langfuse)
6. [Cost Tracking](#6-cost-tracking)
7. [Session Management](#7-session-management)
8. [Prompt Management](#8-prompt-management)
9. [Best Practices](#9-best-practices)
10. [Framework Integrations](#10-framework-integrations)

---

## 1. Tracing Primitives

### Data Model Hierarchy

Langfuse organizes application data into three hierarchical levels:

![Langfuse Data Model Hierarchy](images/langfuse-data-model-hierarchy.svg)

**Key relationships:**
- One session contains many traces (1:n)
- One trace contains many observations (1:n)
- Observations can nest within other observations (tree structure)
- A trace is the container for a single request or operation

### Observation Types

| Type | Purpose | Key Fields |
|------|---------|------------|
| **Span** | Generic operations (non-LLM work) | name, input, output, metadata, timing |
| **Generation** | LLM calls | model, input, output, usage_details, cost_details, model_parameters |
| **Event** | Point-in-time actions | name, input, metadata, timestamp |

### Trace Attributes

Traces can be enriched with:
- **`user_id`** - End-user identification
- **`session_id`** - Groups traces into sessions
- **`tags`** - Flexible categorization labels (list of strings)
- **`metadata`** - Custom key-value JSON storage
- **`version`** - Application version tracking
- **`release`** - Release identifier
- **`environment`** - Production, staging, development contexts

All trace attributes (`user_id`, `session_id`, `tags`, `metadata`, etc.) are **propagated to all child observations** automatically.

### OpenTelemetry Foundation (SDK v4)

The SDK v4 is built natively on OpenTelemetry:
- **OTel Traces** map directly to Langfuse traces (same ID)
- **OTel Spans** map to Langfuse observations (typed as span, generation, or event)
- **Context propagation** automatically maintains parent-child relationships
- Trace IDs follow **W3C Trace Context** standards: 32-character trace IDs and 16-character observation IDs

### Scores

Scores are data objects that store evaluation results. They can be attached to:
- Individual **traces**
- Specific **observations** within traces
- Full **sessions** (without trace linkage)

Three score data types:
- **Numeric** - Float values for continuous measurements
- **Categorical** - String values for discrete categories
- **Boolean** - Binary 0/1 values

---

## 2. Python SDK v4 Patterns

### Installation and Setup

```bash
pip install langfuse
```

```python
# Environment variables
import os
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-..."
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-..."
os.environ["LANGFUSE_BASE_URL"] = "http://localhost:3000"  # Self-hosted
```

```python
from langfuse import get_client

langfuse = get_client()

if langfuse.auth_check():
    print("Langfuse client is authenticated and ready!")
```

### Method 1: `@observe()` Decorator

The decorator automatically captures inputs, outputs, timings, and errors.

```python
from langfuse import observe

@observe()
def my_data_processing_function(data, parameter):
    return {"processed_data": data, "status": "ok"}

@observe(name="llm-call", as_type="generation")
async def my_async_llm_call(prompt_text):
    return "LLM response"
```

**Key Parameters:**
- `name` - Custom span name (defaults to function name)
- `as_type` - Observation type (see below)
- `capture_input` - Enable/disable input capture (default: True)
- `capture_output` - Enable/disable output capture (default: True)

**Observation Types (`as_type` values):**

![Langfuse Observation Types](images/langfuse-observation-types.svg)

| Type | Description |
|------|-------------|
| `"span"` | General-purpose observation (default). Used for any traced function that does not fit a more specific type. |
| `"generation"` | LLM call. Captures model, tokens, cost, and prompt/completion. Used for direct model invocations. |
| `"agent"` | Top-level agent runner. Marks the entry point of an autonomous agent loop (labs 05-14). |
| `"tool"` | Tool or MCP execution. Wraps individual tool calls, including MCP server invocations (labs 05, 09). |
| `"retriever"` | Document retrieval. Covers vector search, graph traversal, and any knowledge-base lookup (labs 08, 10, 11). |
| `"evaluator"` | Evaluation or judging step. Used for LLM-as-a-Judge, reranking, and quality scoring (labs 04, 08, 10, 14). |
| `"chain"` | Pipeline orchestration entry point. Marks the top-level function of a sequential or branching pipeline (labs 01-04). |
| `"embedding"` | Embedding computation. Supported by the SDK but not yet used in project labs. |

**Automatic Nesting:** When decorated functions call other decorated functions, the inner call becomes a child observation automatically:

```python
@observe()
def step_one(data):
    return process(data)

@observe()
def step_two(data):
    return transform(data)

@observe()
def main_pipeline(data):
    intermediate = step_one(data)     # child span
    result = step_two(intermediate)    # child span
    return result                       # root trace
```

**Setting Trace Metadata with `propagate_attributes()`:**

```python
from langfuse import observe, propagate_attributes

@observe()
def my_llm_pipeline(user_id: str, session_id: str):
    with propagate_attributes(
        user_id=user_id,
        session_id=session_id,
        metadata={"pipeline": "main"},
        version="1.0",
        trace_name="user-pipeline",
        tags=["production", "agent"]
    ):
        result = call_llm()
        return result
```

### Method 2: Context Managers (`start_as_current_observation()`)

Creates spans and sets them as the active OpenTelemetry context. Child observations inherit automatically.

```python
from langfuse import get_client, propagate_attributes

langfuse = get_client()

with langfuse.start_as_current_observation(
    as_type="span",
    name="user-request-pipeline",
    input={"user_query": "Tell me a joke"},
) as root_span:
    with propagate_attributes(user_id="user_123", session_id="session_abc"):

        # Nested generation
        with langfuse.start_as_current_observation(
            as_type="generation",
            name="joke-generation",
            model="gpt-4o",
        ) as generation:
            generation.update(output="Why did the span cross the road?")

    root_span.update(output={"final_joke": "..."})
```

### Method 3: Manual Observations (`start_observation()`)

For explicit lifecycle control. **Must call `.end()` explicitly.**

```python
from langfuse import get_client

langfuse = get_client()

span = langfuse.start_observation(name="manual-span")
span.update(input="Data for side task")

child = span.start_observation(name="child-span", as_type="generation")
child.update(output="LLM response", usage_details={"input": 10, "output": 50})
child.end()

span.end()
```

### Updating Observations

```python
with langfuse.start_as_current_observation(
    as_type="generation", name="llm-call", model="gpt-4o"
) as gen:
    gen.update(input={"prompt": "Why is the sky blue?"})
    response_text = "Rayleigh scattering..."
    gen.update(
        output=response_text,
        usage_details={"input_tokens": 5, "output_tokens": 50},
        metadata={"confidence": 0.9}
    )

# Or update without direct reference:
with langfuse.start_as_current_observation(as_type="span", name="processing"):
    langfuse.update_current_span(metadata={"step1_complete": True})
    langfuse.update_current_span(output={"result": "final_data"})
```

### Override Trace Input/Output

For LLM-as-a-Judge or A/B testing, override the default trace I/O:

```python
with langfuse.start_as_current_observation(
    as_type="span", name="complex-pipeline"
) as root_span:
    # ... processing ...
    root_span.set_trace_io(
        input={"original_query": "User's actual question"},
        output={"final_answer": "Complete response", "confidence": 0.95}
    )
```

### Getting Trace and Observation IDs

```python
with langfuse.start_as_current_observation(as_type="span", name="my-op") as current_op:
    trace_id = langfuse.get_current_trace_id()
    observation_id = langfuse.get_current_observation_id()
    # Or directly:
    print(current_op.trace_id, current_op.id)
```

### Deterministic Trace IDs

```python
external_request_id = "req_12345"
deterministic_trace_id = langfuse.create_trace_id(seed=external_request_id)
```

### Flushing and Shutdown

SDKs buffer spans asynchronously. In short-lived processes:

```python
langfuse.flush()     # Send buffered data immediately
langfuse.shutdown()  # Flushes and waits for background threads
```

### Important Limitations

- **ThreadPoolExecutors/ProcessPoolExecutors**: The `@observe` decorator does not work correctly as `contextvars` are not copied to new threads/processes.
- **Fix for threads**: Use `ThreadingInstrumentor`:
  ```python
  from opentelemetry.instrumentation.threading import ThreadingInstrumentor
  ThreadingInstrumentor().instrument()
  ```

---

## 3. Agent-Specific Tracing

### Agent Architecture in Langfuse's Model

Langfuse recognizes that an AI agent typically consists of 5 parts:
1. **Coordinator** - Main LLM with general-purpose capabilities (brain)
2. **Planning Module** - Divides tasks into smaller steps
3. **Action Module** - Executes external tool calls
4. **Memory Module** - Stores and recalls past interactions
5. **Profile Module** - Describes agent behavior and constraints

### What Gets Traced for Agents

Langfuse captures all of these as a typed **trace tree**:
- Individual LLM calls and completions
- Tool call sequences and their results
- Reasoning steps and intermediate outputs
- Control flow decisions between states
- Planning phase breakdowns
- Cost and latency metrics per step

### Tracing a Custom Agent (Full Pattern)

```python
from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()

@observe(as_type="generation")
def call_llm(messages, model="gpt-4o"):
    """LLM call - automatically traced as a generation"""
    response = client.chat.completions.create(model=model, messages=messages)
    return response.choices[0].message

@observe()
def execute_tool(tool_name, tool_args):
    """Tool execution - traced as a span"""
    if tool_name == "search":
        return search_database(tool_args["query"])
    elif tool_name == "calculate":
        return calculator(tool_args["expression"])

@observe()
def planning_step(task):
    """Planning phase - traced as a span"""
    messages = [
        {"role": "system", "content": "Break this task into steps..."},
        {"role": "user", "content": task}
    ]
    return call_llm(messages)

@observe()
def agent_loop(user_input):
    """Main agent loop - becomes the root trace"""
    with propagate_attributes(
        user_id="user_123",
        session_id="session_abc",
        tags=["agent", "v1"],
        metadata={"agent_type": "react"}
    ):
        # Step 1: Plan
        plan = planning_step(user_input)

        # Step 2: Execute tools in a loop
        max_iterations = 5
        for i in range(max_iterations):
            response = call_llm([
                {"role": "system", "content": "You are a helpful agent..."},
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": str(plan)},
            ])

            if hasattr(response, 'tool_calls') and response.tool_calls:
                for tool_call in response.tool_calls:
                    result = execute_tool(
                        tool_call.function.name,
                        tool_call.function.arguments
                    )
            else:
                return response.content

        return "Max iterations reached"
```

### Tracing Tool Calls Explicitly

```python
@observe()
def execute_tool_with_details(tool_name, tool_args):
    """Each tool call appears as a child span in the trace tree"""
    with langfuse.start_as_current_observation(
        as_type="span",
        name=f"tool:{tool_name}",
        input={"tool_name": tool_name, "args": tool_args}
    ) as tool_span:
        result = run_tool(tool_name, tool_args)
        tool_span.update(output={"result": result})
        return result
```

### Tracing Agent Reasoning/Planning Steps

```python
@observe()
def reasoning_step(context, step_number):
    """Each reasoning step is a distinct span"""
    with langfuse.start_as_current_observation(
        as_type="span",
        name=f"reasoning-step-{step_number}",
        input={"context": context}
    ) as step_span:
        thought = call_llm([
            {"role": "system", "content": "Think step by step..."},
            {"role": "user", "content": context}
        ])
        step_span.update(
            output={"thought": thought},
            metadata={"step": step_number}
        )
        return thought
```

---

## 4. Multi-Agent Tracing

### Multi-Agent Architecture Patterns

Langfuse supports two primary architectural patterns:

1. **Single-Agent Setup**: One agent autonomously solves the entire task
2. **Multi-Agent Setup**: Multiple specialized agents collaborate, routing work through different states

### Tracing Multi-Agent Interactions

```python
from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()

@observe()
def researcher_agent(query):
    """Researcher agent - child span"""
    return call_llm([
        {"role": "system", "content": "You are a research specialist..."},
        {"role": "user", "content": query}
    ])

@observe()
def writer_agent(research_results):
    """Writer agent - child span"""
    return call_llm([
        {"role": "system", "content": "You are a writing specialist..."},
        {"role": "user", "content": f"Write based on: {research_results}"}
    ])

@observe()
def reviewer_agent(draft):
    """Reviewer agent - child span"""
    return call_llm([
        {"role": "system", "content": "You are a review specialist..."},
        {"role": "user", "content": f"Review: {draft}"}
    ])

@observe()
def multi_agent_pipeline(user_request):
    """Orchestrator - becomes the root trace"""
    with propagate_attributes(
        tags=["multi-agent", "research-pipeline"],
        metadata={"pipeline": "research-write-review"}
    ):
        # Agent 1: Research
        research = researcher_agent(user_request)

        # Agent 2: Write
        draft = writer_agent(research)

        # Agent 3: Review
        review = reviewer_agent(draft)

        return {"research": research, "draft": draft, "review": review}
```

### Distributed Multi-Agent Tracing (Across Services)

For agents running in separate services, use trace context propagation:

```python
# Service A (Orchestrator)
from langfuse import get_client, propagate_attributes

langfuse = get_client()

with langfuse.start_as_current_observation(
    as_type="span", name="orchestrator"
) as span:
    trace_id = langfuse.get_current_trace_id()
    observation_id = langfuse.get_current_observation_id()

    # Pass trace_id and observation_id to Service B via HTTP/gRPC
    result = call_service_b(
        payload={"task": "research"},
        trace_context={"trace_id": trace_id, "parent_span_id": observation_id}
    )
```

```python
# Service B (Agent Service)
from langfuse import get_client

langfuse = get_client()

def handle_request(payload, trace_context):
    with langfuse.start_as_current_observation(
        as_type="span",
        name="agent-service-b",
        trace_context={
            "trace_id": trace_context["trace_id"],
            "parent_span_id": trace_context["parent_span_id"],
        },
    ):
        # This observation joins the existing trace tree
        result = process_task(payload["task"])
        return result
```

Langfuse reconstructs the full trace tree from matching trace and span IDs, even when services export spans independently.

### Cross-Service Attribute Propagation via Baggage

```python
from langfuse import get_client, propagate_attributes
import requests

langfuse = get_client()

with langfuse.start_as_current_observation(as_type="span", name="api-request"):
    with propagate_attributes(
        user_id="user_123",
        session_id="session_abc",
        as_baggage=True,  # Propagates via HTTP headers
    ):
        # Attributes automatically added to outbound HTTP headers
        requests.get("https://service-b.example.com/api")
```

**Security warning**: Baggage propagation adds attributes to all outbound HTTP headers. Only use for non-sensitive values.

### A2A Server Independent Tracing

When an A2A (Agent-to-Agent) server runs as a standalone service, it creates its own Langfuse traces independently of the calling client. The server uses `propagate_attributes()` with dedicated tags to make its traces distinguishable in the Langfuse UI.

![A2A Server Tracing](images/a2a-server-tracing.svg)

```python
# a2a_server/server.py
from langfuse import observe, propagate_attributes

@observe(as_type="agent")
async def handle_a2a_task(task):
    with propagate_attributes(tags=["a2a-server"]):
        # Each A2A task creates its own trace with these observations:
        #   "a2a-task"   (agent)     — top-level task handler
        #   "search-kb"  (retriever) — knowledge base lookup
        #   "call-ollama" (generation) — LLM inference
        results = await search_kb(task.query)
        response = await call_ollama(results, task.query)
        return response
```

**Key characteristics of A2A server tracing:**
- The server produces **independent traces** (not children of the client's trace) because it runs in a separate process
- All traces are tagged with `["a2a-server"]` via `propagate_attributes()`, making them filterable in the Langfuse dashboard
- Observation types follow the same conventions: `"agent"` for the task handler, `"retriever"` for knowledge-base search, `"generation"` for LLM calls

### OpenAI Agents SDK: Multi-Agent Handoffs

```python
from agents import Agent, Runner, function_tool
from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor
from langfuse import get_client

OpenAIAgentsInstrumentor().instrument()
langfuse = get_client()

@function_tool
def get_weather(city: str) -> str:
    return f"The weather in {city} is sunny."

weather_agent = Agent(
    name="Weather Agent",
    instructions="You help with weather queries.",
    tools=[get_weather]
)

general_agent = Agent(
    name="General Agent",
    instructions="Route weather queries to the weather agent.",
    handoffs=[weather_agent]
)

# Grouping multiple agent runs under one trace
from agents import trace
async def run():
    with trace("Multi-agent workflow"):
        first = await Runner.run(general_agent, "What's the weather in Paris?")
        second = await Runner.run(general_agent, f"Summarize: {first.final_output}")
```

---

## 5. Evaluation in Langfuse

### Three Evaluation Strategies for Agents

#### Strategy 1: Final Response Evaluation (Black-Box)
Evaluates only user input and final answer, ignoring intermediate steps. Simplest but provides limited debugging insight.

#### Strategy 2: Trajectory Evaluation (Glass-Box)
Compares full tool call sequences, reasoning steps, and decisions against expected behavior. Catches inefficient paths and unnecessary operations.

#### Strategy 3: Single-Step Evaluation (White-Box)
Unit tests for individual agent decisions. Validates search queries, API parameters, or tool selections are correct without running the entire agent.

### Three-Phase Evaluation Progression

- **Phase 1 (Early Dev)**: Manual trace inspection in Langfuse UI
- **Phase 2 (First Users)**: User feedback + LLM-as-a-Judge online evaluators
- **Phase 3 (Scale)**: Offline benchmark datasets + CI/CD integration

### Creating Scores via SDK

```python
from langfuse import get_client

langfuse = get_client()

# Numeric score
langfuse.create_score(
    name="correctness",
    value=0.9,
    trace_id="trace_id_here",
    observation_id="observation_id_here",  # optional
    data_type="NUMERIC",
    comment="Factually correct"
)

# Categorical score
langfuse.create_score(
    name="accuracy",
    value="partially correct",
    trace_id="trace_id_here",
    data_type="CATEGORICAL",
    comment="Some factual errors"
)

# Boolean score
langfuse.create_score(
    name="helpfulness",
    value=1,  # 0 or 1
    trace_id="trace_id_here",
    data_type="BOOLEAN",
    comment="Helpful answer"
)

# Session-level score
langfuse.create_score(
    name="session_quality",
    value=0.85,
    session_id="session_id_here",
    data_type="NUMERIC"
)
```

**Scoring within context:**

```python
with langfuse.start_as_current_observation(as_type="span", name="request") as span:
    # ... agent execution ...

    # Score the trace
    span.score_trace(
        name="user-feedback",
        value=1,
        data_type="NUMERIC",
        comment="Correct answer"
    )

    # Score this specific observation
    span.score(
        name="step-quality",
        value=0.9,
        data_type="NUMERIC"
    )
```

### LLM-as-a-Judge

Configure in the Langfuse UI or via API:

1. **Managed Evaluators**: Pre-built templates (hallucination, toxicity, helpfulness) maintained by Langfuse and RAGAS
2. **Custom Evaluators**: Write your own prompt with `{{variables}}` like `input`, `output`, `ground_truth`

**Evaluation targets:**
- **Observations** (recommended for production): Individual LLM calls or retrievals
- **Traces** (legacy): Complete workflow executions
- **Experiments**: Controlled test datasets

**Debugging evaluators**: All LLM-as-a-Judge executions create visible traces when filtering by environment `langfuse-llm-as-a-judge`.

### Datasets and Experiments

#### Creating Datasets

```python
from langfuse import get_client

langfuse = get_client()

langfuse.create_dataset(
    name="agent-eval-dataset",
    description="Evaluation dataset for agent testing",
    metadata={"date": "2026-03-31", "type": "benchmark"}
)

# Add items
langfuse.create_dataset_item(
    dataset_name="agent-eval-dataset",
    input={"text": "What is the capital of France?"},
    expected_output={"text": "Paris"}
)
```

#### Running Experiments with Local Data

```python
from langfuse import get_client, Evaluation
from langfuse.openai import OpenAI

langfuse = get_client()

def my_agent_task(*, item, **kwargs):
    question = item["input"]
    response = OpenAI().chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": question}]
    )
    return response.choices[0].message.content

def accuracy_evaluator(*, input, output, expected_output, **kwargs):
    if expected_output and expected_output.lower() in output.lower():
        return Evaluation(name="accuracy", value=1.0, comment="Correct")
    return Evaluation(name="accuracy", value=0.0, comment="Incorrect")

local_data = [
    {"input": "What is the capital of France?", "expected_output": "Paris"},
    {"input": "What is 2+2?", "expected_output": "4"},
]

result = langfuse.run_experiment(
    name="Agent Accuracy Test",
    description="Testing basic agent accuracy",
    data=local_data,
    task=my_agent_task,
    evaluators=[accuracy_evaluator],
    max_concurrency=5,
    metadata={"model": "gpt-4o", "version": "v1"}
)

print(result.format())
```

#### Running Experiments with Langfuse Datasets

```python
dataset = langfuse.get_dataset("agent-eval-dataset")

result = dataset.run_experiment(
    name="production-model-test",
    description="Monthly evaluation",
    task=my_agent_task,
    evaluators=[accuracy_evaluator],
    max_concurrency=10
)
```

#### Run-Level Evaluators (Aggregate Metrics)

```python
from langfuse import Evaluation

def average_accuracy(*, item_results, **kwargs):
    accuracies = [
        eval.value for result in item_results
        for eval in result.evaluations
        if eval.name == "accuracy"
    ]
    if not accuracies:
        return Evaluation(name="avg_accuracy", value=None)
    avg = sum(accuracies) / len(accuracies)
    return Evaluation(name="avg_accuracy", value=avg)

result = langfuse.run_experiment(
    name="Comprehensive Test",
    data=test_data,
    task=my_agent_task,
    evaluators=[accuracy_evaluator],
    run_evaluators=[average_accuracy]
)
```

#### CI/CD Integration with Pytest

```python
import pytest
from langfuse import get_client, Evaluation

def test_agent_accuracy(langfuse_client):
    result = langfuse_client.run_experiment(
        name="CI Test",
        data=test_data,
        task=agent_task,
        evaluators=[accuracy_evaluator],
        run_evaluators=[average_accuracy_evaluator]
    )

    avg_accuracy = next(
        eval.value for eval in result.run_evaluations
        if eval.name == "avg_accuracy"
    )
    assert avg_accuracy >= 0.8, f"Accuracy {avg_accuracy} below threshold"
```

#### Low-Level Dataset Iteration

```python
from datetime import datetime

dataset = langfuse.get_dataset("agent-eval-dataset")
run_name = f"experiment-{datetime.now().isoformat()}"

for item in dataset.items:
    with item.run(
        run_name=run_name,
        run_description="Manual experiment",
        run_metadata={"model": "llama3"},
    ) as root_span:
        output = my_agent(item.input)
        root_span.score_trace(
            name="eval",
            value=my_eval_fn(item.input, output, item.expected_output),
            comment="Evaluation reasoning"
        )

langfuse.flush()
```

---

## 6. Cost Tracking

### How Cost Tracking Works

Langfuse tracks usage and costs on observations of type **generation** and **embedding** only.

**Priority hierarchy**: Ingested usage and cost take precedence over inferred values.

### Usage Types

Flexible, provider-specific units:
- Basic: `input`, `output`
- Advanced: `cached_tokens`, `audio_tokens`, `image_tokens`, `cache_read_input_tokens`

### Ingesting Usage Data

```python
# Within a generation context
with langfuse.start_as_current_observation(
    as_type="generation",
    name="llm-call",
    model="gpt-4o"
) as gen:
    response = call_llm(prompt)
    gen.update(
        output=response.content,
        usage_details={
            "input": response.usage.prompt_tokens,
            "output": response.usage.completion_tokens,
            "cache_read_input_tokens": getattr(response.usage, 'cache_read_input_tokens', 0)
        }
    )
```

### OpenAI-Compatible Usage Schema

Langfuse recognizes OpenAI's format and maps automatically:
- `prompt_tokens` -> `input`
- `completion_tokens` -> `output`
- `prompt_tokens_details` -> flattened with `input_` prefix

```python
gen.update(usage_details={
    "prompt_tokens": 10,
    "completion_tokens": 25,
    "prompt_tokens_details": {"cached_tokens": 5}
})
```

### Explicit Cost Ingestion

When you know exact costs (e.g., from provider billing):

```python
gen.update(cost_details={
    "input": 0.001,      # USD
    "output": 0.002,
    "cache_read_input_tokens": 0.0005
})
```

### Automatic Cost Calculation

For supported models, Langfuse auto-calculates cost when:
1. Usage is ingested or inferred
2. A matching model definition with prices exists

**Built-in support**: OpenAI and Anthropic models out of the box.

### Custom Model Definitions

For self-hosted or fine-tuned models:

- **Via UI**: Project Settings > Models
- **Via API**:
  ```
  POST /api/public/models
  GET  /api/public/models
  ```

Model matching uses **regex patterns** on the `model` field. User-defined models override Langfuse defaults.

### Pricing Tiers

Langfuse supports conditional pricing (e.g., Claude charges different rates based on input token volume):
- Priority ordering (0 = default)
- Regex pattern conditions on usage keys
- Comparison operators (gt, gte, lt, lte, eq, neq)
- Threshold values

### Reasoning Model Limitations

Models like OpenAI's o1 with hidden reasoning steps cannot have costs inferred from tokenization. They require **explicit token count ingestion**.

### Sampling for Cost Reduction

```python
langfuse = Langfuse(sample_rate=0.2)  # Only 20% of traces sent
# Or: LANGFUSE_SAMPLE_RATE="0.2"
```

---

## 7. Session Management

### Overview

Sessions group multiple traces from the same user interaction. Common use case: a chat thread where each message is a separate trace.

### Session ID Requirements

- US-ASCII character string
- Less than 200 characters
- IDs exceeding the limit are automatically dropped

### Setting Session IDs

**With `propagate_attributes()`:**

```python
from langfuse import get_client, propagate_attributes

langfuse = get_client()

with propagate_attributes(session_id="chat-thread-001"):
    # All child traces/observations inherit the session ID
    response_1 = agent_call("Hello")
    response_2 = agent_call("Follow up question")
```

**With `@observe()` decorator:**

```python
from langfuse import observe, propagate_attributes

@observe()
def handle_message(user_input, session_id, user_id):
    with propagate_attributes(
        session_id=session_id,
        user_id=user_id
    ):
        return agent.run(user_input)
```

**With context managers:**

```python
with langfuse.start_as_current_observation(as_type="span", name="chat-turn"):
    with propagate_attributes(session_id="session-123"):
        result = process_message(user_input)
```

### Session Features

- **Session replay**: View complete interaction history in the UI
- **Public sharing**: Generate shareable links
- **Bookmarking**: Quick access to important sessions
- **Session-level scores**: Score the entire conversation
- **Annotation**: UI-based annotation and scoring

### Session-Level Scores

```python
langfuse.create_score(
    name="conversation_quality",
    value=0.85,
    session_id="chat-thread-001",
    data_type="NUMERIC",
    comment="Good overall conversation flow"
)
```

---

## 8. Prompt Management

### Core Concept

Centralized storage, versioning, and retrieval of prompts. Prompts are **cached client-side** by the SDK, so retrieving them adds zero latency.

### Creating Prompts

```python
from langfuse import get_client

langfuse = get_client()

# Text prompt
langfuse.create_prompt(
    name="agent-system-prompt",
    type="text",
    prompt="You are a {{role}} agent. Your task is to {{task}}.",
    labels=["production"],
    config={"model": "gpt-4o", "temperature": 0.7}
)

# Chat prompt
langfuse.create_prompt(
    name="agent-chat-prompt",
    type="chat",
    prompt=[
        {"role": "system", "content": "You are a {{role}} agent."},
        {"role": "user", "content": "{{user_input}}"},
    ],
    labels=["production"],
    config={
        "model": "gpt-4o",
        "temperature": 0,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search the knowledge base",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}
                }
            }
        ]
    }
)
```

### Fetching and Using Prompts

```python
# Fetch prompt (defaults to "production" label)
prompt = langfuse.get_prompt("agent-system-prompt")

# Compile with variables
compiled = prompt.compile(role="research", task="find relevant papers")

# Access config
config = prompt.config
model = config.get("model")
temperature = config.get("temperature")
tools = config.get("tools", [])

# Use with OpenAI
import openai
response = openai.chat.completions.create(
    model=model,
    temperature=temperature,
    tools=tools,
    messages=[{"role": "system", "content": compiled}]
)
```

### Version Control

- **Versions**: Immutable history of every prompt change (1, 2, 3...)
- **Labels**: Pointers to specific versions. Use for:
  - Environments: `production`, `staging`
  - A/B tests: `variant-a`, `variant-b`
  - Tenants: `tenant-1`, `tenant-2`

```python
# Fetch specific version or label
prompt = langfuse.get_prompt("agent-system-prompt", label="staging")
prompt = langfuse.get_prompt("agent-system-prompt", version=3)
```

### Config for Agent Tools

The config is versioned together with the prompt, enabling:
- Add/modify/remove tools without deploying code changes
- Switch models per prompt version
- Update schemas or tune behavior without touching application code

```python
# Example: Prompt config with tool definitions
config = {
    "model": "gpt-4o",
    "temperature": 0,
    "response_format": {
        "type": "json_schema",
        "json_schema": {
            "name": "extraction",
            "schema": {"type": "object", "properties": {"entities": {"type": "array"}}}
        }
    },
    "tools": [
        {"type": "function", "function": {"name": "search", "description": "Search docs"}}
    ]
}
```

### Linking Prompts to Traces

When using prompts from Langfuse, traces are automatically linked to prompt versions, enabling performance analysis by prompt version in the UI.

---

## 9. Best Practices

### 1. Shift from Logs to Structured Traces

Move away from reactive log-based monitoring toward proactive, structured tracing with typed observation data (tool calls, retriever steps, guardrail checks). Each node in the trace tree should have a clear type and structured data.

### 2. Progressive Evaluation Strategy

| Phase | Method | When |
|-------|--------|------|
| Phase 1 | Manual trace inspection | Early development |
| Phase 2 | User feedback + LLM-as-a-Judge | First users / production |
| Phase 3 | Offline datasets + CI/CD experiments | Scaling |

### 3. Systematic Edge Case Collection

Use production traces to identify edge cases, add them to datasets, and prevent regression through automated testing. Build datasets incrementally from real failures.

### 4. Real-Time Cost Monitoring

Track autonomous API and LLM call chains in real-time. Agents that autonomously chain multiple LLM and API calls can incur unpredictable costs. Set up monitoring and alerts for cost anomalies.

### 5. Framework-Agnostic Tracing via OpenTelemetry

Leverage OpenTelemetry standards to maintain vendor flexibility across agent frameworks. The industry is converging on OTEL as the standard for agent telemetry.

### 6. Use Sessions for Conversational Agents

Group all traces in a conversation thread under a single session ID. This enables session replay and conversation-level evaluation.

### 7. Tag and Classify Traces

Use tags to classify traces by:
- Agent type (`react`, `plan-and-execute`, `crew`)
- Environment (`production`, `staging`, `dev`)
- Feature area (`search`, `writing`, `analysis`)
- A/B test variants

### 8. Evaluate at Multiple Levels

- **Final response** (black-box): Did the agent get the right answer?
- **Trajectory** (glass-box): Did the agent follow the right steps?
- **Single step** (white-box): Was each individual decision correct?

### 9. Use Prompt Management for Agent Instructions

Store agent system prompts and tool definitions in Langfuse prompt management. This enables:
- Non-technical team members to update agent behavior
- Version tracking and rollback
- Performance comparison across prompt versions

### 10. Data Masking for Sensitive Information

```python
import re
from langfuse import Langfuse

def pii_masker(data, **kwargs):
    if isinstance(data, str):
        return re.sub(
            r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
            "[EMAIL_REDACTED]",
            data
        )
    elif isinstance(data, dict):
        return {k: pii_masker(data=v) for k, v in data.items()}
    elif isinstance(data, list):
        return [pii_masker(data=item) for item in data]
    return data

langfuse = Langfuse(mask=pii_masker)
```

### 11. Flush in Short-Lived Processes

Always call `langfuse.flush()` or `langfuse.shutdown()` at the end of short-lived processes (serverless functions, scripts, tests) to prevent data loss.

### 12. Debug Mode for Development

```python
langfuse = Langfuse(debug=True)
# Or: LANGFUSE_DEBUG="True"
```

---

## 10. Framework Integrations

### LangChain / LangGraph

**Setup:**
```python
pip install langfuse langchain langchain_openai langgraph
```

```python
from langfuse import get_client
from langfuse.langchain import CallbackHandler

langfuse = get_client()
langfuse_handler = CallbackHandler()
```

**Usage with chains/agents:**
```python
# Pass handler via config
response = chain.invoke(
    {"input": "user question"},
    config={"callbacks": [langfuse_handler]}
)

# With metadata
response = chain.invoke(
    {"input": "user question"},
    config={
        "callbacks": [langfuse_handler],
        "metadata": {
            "langfuse_user_id": "user-123",
            "langfuse_session_id": "session-456",
            "langfuse_tags": ["langchain", "agent"]
        }
    }
)
```

**LangGraph agent tracing:**
```python
from langfuse.langchain import CallbackHandler

langfuse_handler = CallbackHandler()

for s in graph.stream(
    {"messages": [HumanMessage(content="What is Langfuse?")]},
    config={"callbacks": [langfuse_handler]}
):
    print(s)
```

**Interop with Langfuse SDK:**
```python
from langfuse import observe, get_client, propagate_attributes
from langfuse.langchain import CallbackHandler

@observe()
def process_with_langchain(user_input: str):
    langfuse = get_client()
    with propagate_attributes(
        session_id="session-1234",
        user_id="user-5678",
    ):
        langfuse_handler = CallbackHandler()
        chain = prompt | llm
        result = chain.invoke(
            {"input": user_input},
            config={"callbacks": [langfuse_handler]}
        )
    return result
```

**What gets captured automatically:**
- LLM calls, model inputs/outputs, token usage
- Tool execution (function calls and results)
- Retriever operations (documents retrieved)
- Nested spans for multi-step processes

### LlamaIndex

**Setup:**
```python
pip install langfuse openinference-instrumentation-llama-index llama-index
```

```python
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
from langfuse import get_client

LlamaIndexInstrumentor().instrument()
langfuse = get_client()
```

**Usage:**
```python
from llama_index.llms.openai import OpenAI

llm = OpenAI(model="gpt-4o")

with langfuse.start_as_current_observation(as_type="span", name="llama-index-trace"):
    response = llm.complete("Hello, world!")

langfuse.flush()
```

### OpenAI Agents SDK

**Setup:**
```python
pip install openai-agents langfuse openinference-instrumentation-openai-agents
```

```python
from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor
from langfuse import get_client

OpenAIAgentsInstrumentor().instrument()
langfuse = get_client()
```

**Usage:**
```python
from agents import Agent, Runner, function_tool, trace

@function_tool
def get_weather(city: str) -> str:
    return f"The weather in {city} is sunny."

agent = Agent(
    name="Weather Agent",
    instructions="Help with weather queries.",
    tools=[get_weather]
)

# Single run
result = await Runner.run(agent, "Weather in Paris?")

# Grouped runs under one trace
with trace("Multi-step workflow"):
    r1 = await Runner.run(agent, "Weather in Paris?")
    r2 = await Runner.run(agent, f"Compare with: {r1.final_output}")
```

**What gets traced:**
- Agent execution spans
- Tool invocation spans (function name, args, return values)
- LLM call spans (including token counts)
- Handoff operations (when agents delegate to other agents)

### Pydantic AI

**Setup:**
```python
pip install langfuse pydantic-ai
```

```python
from pydantic_ai.agent import Agent

Agent.instrument_all()  # Enable automatic tracing for all agents
```

**Usage:**
```python
from pydantic_ai import Agent, RunContext

agent = Agent(
    'openai:gpt-4o',
    deps_type=int,
    system_prompt='Use the roulette_wheel function...',
    instrument=True  # Per-agent instrumentation
)

@agent.tool
async def roulette_wheel(ctx: RunContext[int], square: int) -> str:
    return 'winner' if square == ctx.deps else 'loser'

result = await agent.run('Put my money on square eighteen', deps=18)
```

### CrewAI

**Setup:**
```python
pip install langfuse crewai openinference-instrumentation-crewai
```

```python
from openinference.instrumentation.crewai import CrewAIInstrumentor
from langfuse import get_client

CrewAIInstrumentor().instrument(skip_dep_check=True)
langfuse = get_client()
```

**Usage:**
```python
from crewai import Agent, Task, Crew

coder = Agent(
    role='Software developer',
    goal='Write clear, concise code',
    backstory='An expert coder.'
)

task = Task(
    description="Write HTML for a Hello World page",
    expected_output="HTML code",
    agent=coder
)

crew = Crew(agents=[coder], tasks=[task])

with langfuse.start_as_current_observation(as_type="span", name="crewai-trace"):
    result = crew.kickoff()

langfuse.flush()
```

### Hugging Face smolagents

Uses OpenTelemetry via `SmolagentsInstrumentor`. Same pattern as other OTEL-based integrations.

### Google ADK (Agent Development Kit)

ADK (PyPI: `google-adk>=1.31.0,<2`) exposes `LlmAgent`, `LiteLlm` (for multi-provider routing), and `InMemoryRunner` for async event-loop execution. Langfuse integration is layered via `@observe` wrappers rather than a dedicated instrumentor — the runner's event stream is iterated from within an `@observe(as_type="agent")`-decorated function, so Langfuse captures the outer span while LiteLLM's OTEL passthrough covers individual generations.

```python
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types
from langfuse import get_client, observe
import asyncio

langfuse = get_client()

model = LiteLlm(model="ollama_chat/gemma4:e2b", api_base="http://localhost:11434")
agent = LlmAgent(name="researcher", model=model, instruction="Answer via tools.", tools=[search])

@observe(name="adk-agent", as_type="agent")
def run(prompt: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name="demo")
    async def _run():
        session = await runner.session_service.create_session(app_name="demo", user_id="u1")
        content = types.Content(role="user", parts=[types.Part(text=prompt)])
        out = ""
        async for ev in runner.run_async(user_id="u1", session_id=session.id, new_message=content):
            if ev.is_final_response() and ev.content and ev.content.parts:
                out = "".join(p.text for p in ev.content.parts if getattr(p, "text", None))
        return out
    return asyncio.run(_run())
```

Tools are plain Python functions with Google-style docstrings (no decorator). Multimodal: build a `Content` with mixed `Part(text=...)` and `Part(inline_data=Blob(data=bytes, mime_type=...))` parts.

### Strands Agents SDK (AWS)

Model-agnostic framework supporting Anthropic, OpenAI, Bedrock, and Ollama with first-class OpenTelemetry tracing that exports directly to Langfuse.

### MCP (Model Context Protocol) Tracing

```
# Client and server traces can be linked by propagating trace context
# through MCP's _meta field using W3C Trace Context format
```

Steps:
1. Extract OTel trace context on the client side
2. Inject context into MCP tool call metadata via `_meta` field
3. Extract and restore context on the server side
4. Server operations inherit client's trace context

### Generic OpenTelemetry (Any Language/Framework)

Any OTEL-instrumented service can export to Langfuse:

```bash
OTEL_EXPORTER_OTLP_ENDPOINT="http://localhost:3000/api/public/otel"
# Authentication via Basic Auth with base64-encoded API keys
```

---

## Appendix A: Environment Variables Reference

| Variable | Description |
|----------|-------------|
| `LANGFUSE_SECRET_KEY` | Project secret key |
| `LANGFUSE_PUBLIC_KEY` | Project public key |
| `LANGFUSE_BASE_URL` | Server URL (e.g., `http://localhost:3000`) |
| `LANGFUSE_DEBUG` | Enable debug logging (`True`/`False`) |
| `LANGFUSE_SAMPLE_RATE` | Sampling rate (`0.0` to `1.0`) |
| `LANGFUSE_OBSERVE_DECORATOR_IO_CAPTURE_ENABLED` | Enable/disable I/O capture for decorators |

## Appendix B: Key Source Links

- [Langfuse Observability Overview](https://langfuse.com/docs/observability/overview)
- [SDK Instrumentation Guide](https://langfuse.com/docs/observability/sdk/instrumentation)
- [Python SDK Decorators](https://langfuse.com/docs/sdk/python/decorators)
- [Agent Observability Blog](https://langfuse.com/blog/2024-07-ai-agent-observability-with-langfuse)
- [Sessions](https://langfuse.com/docs/observability/features/sessions)
- [Token & Cost Tracking](https://langfuse.com/docs/observability/features/token-and-cost-tracking)
- [Prompt Management](https://langfuse.com/docs/prompt-management/overview)
- [Evaluation Overview](https://langfuse.com/docs/evaluation/overview)
- [Experiments via SDK](https://langfuse.com/docs/evaluation/experiments/experiments-via-sdk)
- [Scores via SDK](https://langfuse.com/docs/evaluation/evaluation-methods/scores-via-sdk)
- [LLM-as-a-Judge](https://langfuse.com/docs/evaluation/evaluation-methods/llm-as-a-judge)
- [LangChain Integration](https://langfuse.com/integrations/frameworks/langchain)
- [LlamaIndex Integration](https://langfuse.com/integrations/frameworks/llamaindex)
- [OpenAI Agents Integration](https://langfuse.com/integrations/frameworks/openai-agents)
- [Pydantic AI Integration](https://langfuse.com/integrations/frameworks/pydantic-ai)
- [CrewAI Integration](https://langfuse.com/integrations/frameworks/crewai)
- [OpenTelemetry Integration](https://langfuse.com/integrations/native/opentelemetry)
- [MCP Tracing](https://langfuse.com/docs/observability/features/mcp-tracing)
- [Advanced SDK Features](https://langfuse.com/docs/observability/sdk/advanced-features)
- [Advanced Python SDK Usage](https://langfuse.com/docs/observability/sdk/python/advanced-usage)
- [LangGraph Agents Cookbook](https://langfuse.com/guides/cookbook/example_langgraph_agents)
- [OpenAI Agents Evaluation Cookbook](https://langfuse.com/guides/cookbook/example_evaluating_openai_agents)
- [Pydantic AI Agent Evaluation Cookbook](https://langfuse.com/guides/cookbook/example_pydantic_ai_mcp_agent_evaluation)
- [Cresta: Multi-Service Tracing with Langfuse](https://cresta.com/blog/observability-for-ai-agents-tracing-multi-service-llm-pipelines-with-langfuse)
- [OpenAI Cookbook: Evaluating Agents with Langfuse](https://cookbook.openai.com/examples/agents_sdk/evaluate_agents)
