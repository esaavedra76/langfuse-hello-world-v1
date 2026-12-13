# Agentic Architecture Labs

[Start with the guided workshop](first-steps.md). Labs 01–14 compare four frameworks. [Lab 15](#lab-15-deep-agent) combines planning, a virtual filesystem and delegation. The [durable approval exercise](#durable-approval-with-langgraph) shows how to resume a paused workflow.

## Overview

These labs build on demos 01-07 by implementing real agentic patterns -- pipeline chains, routers, parallelization, evaluator-optimizer loops, tool use, ReAct agents, planning agents, RAG, RAG with reranking, GraphRAG, advanced tool calling with MCP, and A2A (Agent-to-Agent) multi-agent communication. Each of Labs 01–14 provides four independent implementations (Pydantic AI, LangGraph, smolagents, Google ADK) so you can compare how different frameworks approach the same pattern and how each surfaces in Langfuse traces.

> **See also:** [Implementation Notes](implementation-notes.md) for compatibility constraints, workarounds, and non-obvious issues (e.g., Pydantic AI + Vertex AI, multimodal provider differences, smolagents API changes).

Standard lab scripts share `labs/_lab_common.py` for provider configuration, Langfuse initialization, tracing helpers, scoring, and display utilities.

### Barebone Variants

Each lab also includes **barebone** versions (`*_barebone.py`) that inline all code — no shared modules, no external prompt files, no utility imports. Every barebone script inlines its own:

- LLM client setup (direct `requests.post` to Ollama `/api/chat` or framework-native model config)
- System prompts as string constants
- Langfuse initialization and scoring helpers
- Display and timing logic

> **Note:** Labs 05, 09, 12-14 barebone variants still require running Docker services (MCP servers and/or A2A server) — the code is self-contained but agent/tool execution is remote by design. Run `docker compose up -d` before executing these labs.

Use barebone scripts when you want to **understand every line** without chasing imports, or as **copy-paste starting points** for your own projects. Use the standard scripts when you want clean, DRY code that leverages shared infrastructure.

![Standard vs Barebone](images/barebone-vs-standard.svg)

| Variant | Imports from | Prompts | LLM calls | Best for |
|---------|-------------|---------|-----------|----------|
| **Standard** (`pydantic_ai_pipeline.py`) | `_lab_common`, `prompt_loader` | External `.txt` files | Via shared `llm_client` | Production patterns, DRY code |
| **Barebone** (`pydantic_ai_pipeline_barebone.py`) | Only pip packages* | Inline strings | Direct HTTP / framework-native | Learning, copy-paste, understanding every line |

\* Labs 05, 09 require MCP Docker servers; Labs 12-14 require A2A Docker server.

### OCR Variants

Labs 01-04 also include **OCR** versions that apply each architecture pattern to document processing. These send actual document **images** (invoices, receipts, letters, forms, reports from `synthetic_data/images/`) to multimodal models (Gemma 4, etc.) that read text directly from the images — no separate OCR step needed.

| Lab | OCR Use Case | Scores |
|-----|-------------|--------|
| 01 | OCR Document Processing Pipeline: extract fields → classify type → generate record | `field-extraction-accuracy` (NUMERIC), `doc-type-correct` (BOOLEAN) |
| 02 | OCR Document Router: classify by type → route to specialist handler | `routing-accuracy` (BOOLEAN) |
| 03 | OCR Document Multi-Analysis: entity extraction ‖ field extraction ‖ anomaly detection | `analysis-completeness` (NUMERIC) |
| 04 | OCR Extraction Refinement: extract → evaluate against expected fields → iterate | `iteration-N-quality`, `iteration-N-fields`, `final-quality` (NUMERIC) |

OCR scripts are tagged with `ocr` in Langfuse for easy filtering. Both standard (`*_ocr.py`) and barebone (`*_ocr_barebone.py`) versions are available.

### Frameworks Used

| Framework | Version | Role | Langfuse Integration |
|-----------|---------|------|---------------------|
| Pydantic AI | 2.80.0 | Typed agents and native MCP toolsets | Workshop spans via `@observe`, with optional [Pydantic AI OpenTelemetry instrumentation](https://langfuse.com/integrations/frameworks/pydantic-ai) |
| LangGraph | 1.3.2 | Stateful graph patterns | Manual via `@observe` on each node and `traced_llm_call()` |
| smolagents | 1.26.0 | Tool-calling agent patterns | Workshop spans via `@observe` and `traced_llm_call()` |
| Google ADK | 2.16.1 | Agent runner with LiteLLM provider routing | Workshop spans via `@observe` |

### Prerequisites

- Completed demos 01-07 (or at minimum demo 01 for basic Langfuse familiarity)
- A [local or shared Langfuse server](first-steps.md#2-see-those-decisions-in-langfuse) and the services needed for your lab
- Dependencies installed from the project lockfile
- A valid `.env` file with your LLM provider credentials and Langfuse keys

### Installing frameworks

```bash
uv sync --locked
uv sync --locked --extra google-adk
```

The first command installs Pydantic AI, LangGraph, smolagents, Deep Agents and Langfuse SDK v5. The second adds ADK and LiteLLM to the same environment. Keep `--extra google-adk` on ADK runs with uv. See the [version matrix](framework-upgrade.md).

### Test Data

All standard lab scripts load their test data (feedback samples, support queries, product reviews, etc.) from JSON files in `synthetic_data/user_inputs/` via `load_user_inputs()` from `scripts/prompt_loader.py`. This keeps test data externalized, configurable, and separate from agent prompts.

![Synthetic Data Architecture](images/synthetic-data-architecture.svg)

Each lab also includes **OCR-sourced examples** — text extracted from scanned documents (invoices, letters, reports) — mixed in with regular text inputs. This demonstrates real-world document processing pipelines.

| Lab | Data File | Contents |
|-----|-----------|----------|
| 01 | `lab01_feedback_samples.json` | Customer feedback (text + OCR-extracted letter) |
| 02 | `lab02_support_queries.json` | Support queries with expected routes (text + OCR invoice dispute) |
| 03 | `lab03_reviews.json` | Product reviews (text + OCR-extracted report) |
| 04 | `lab04_questions.json` | Technical questions: easy → hard (6 total, including OCR challenges) |
| 05 | `lab05_tool_use.json` | Knowledge base + research queries |
| 06 | `lab06_react_claims.json` | Fact claims + fact database (including OCR-extracted claim) |
| 07 | `lab07_planning.json` | Research goals + database (including OCR pipeline design) |
| 08 | `lab08_rag.json` | 15-doc knowledge base + 5 queries (simple, multi-hop, unanswerable) |
| 09 | `lab09_tool_calling_mcp.json` | IoT tool descriptions and queries (single-tool, multi-tool) |
| 10 | `lab10_rag_rerank.json` | 18-doc knowledge base + 6 queries (with ranking/IR evaluation docs) |
| 11 | `lab11_graphrag.json` | 18-doc knowledge base + 6 queries (with knowledge graph + entity extraction docs) |
| 12 | `lab12_a2a_communication.json` | 3 agent definitions + 8-doc KB + 5 queries requiring specialist collaboration |
| 13 | `lab13_a2a_orchestrator.json` | 6-doc KB + 4 complex tasks requiring dynamic decomposition |
| 14 | `lab14_a2a_debate.json` | 5 debate topics with 2-3 perspectives each |
| 15 | `lab15_deep_agent.json` | Two research goals and a small technology reference database |

Standard scripts read these JSON files at launch. Keep expected answers paired with their inputs. Barebone variants may embed their own examples.

**Synthetic document images** for OCR testing are generated by `synthetic_data/generate_images.py`:

![OCR Degradation Pipeline](images/ocr-degradation-pipeline.svg)

```bash
# Generate all images (30 total)
python synthetic_data/generate_images.py

# Filter by document type
python synthetic_data/generate_images.py --type invoice       # invoice | receipt | letter | form | report

# Filter by quality level
python synthetic_data/generate_images.py --variant dirty      # clean | scanned | dirty

# Combine filters
python synthetic_data/generate_images.py --type receipt --variant scanned

# Different random seed for varied degradation (default: 42)
python synthetic_data/generate_images.py --seed 99

# Custom output directory
python synthetic_data/generate_images.py --output-dir /tmp/ocr_test

# List all available options
python synthetic_data/generate_images.py --list
```

| Flag | Values | Default | Description |
|------|--------|---------|-------------|
| `--type` | `invoice`, `receipt`, `letter`, `form`, `report` | all | Generate only this document type |
| `--variant` | `clean`, `scanned`, `dirty` | all | Generate only this quality level |
| `--seed` | any integer | `42` | Random seed for reproducible degradation |
| `--output-dir` | path | `synthetic_data/images/` | Override output directory |
| `--list` | — | — | List available types, variants, and effects |

**Degradation effects** (configurable in `synthetic_data/config.json`):

| Effect | Simulates | Used in |
|--------|-----------|---------|
| Noise | Scanner artifacts (Gaussian noise) | scanned, dirty |
| Rotation | Misaligned scanning (±5°) | scanned, dirty |
| Blur | Out-of-focus capture | scanned, dirty |
| Lighting | Uneven brightness / gradients | dirty |
| Dirt | Dark spots and smudges | dirty |
| Paper aging | Yellowed/sepia paper | dirty |

### Prompt Management

All lab scripts load prompts via `load_prompt()` from `scripts/prompt_loader.py`. By default, prompts are read from `prompts/*.txt` files on disk — no setup needed.

For production-style workflows, you can upload them to **Langfuse Prompt Management** and switch with one env var:

```bash
# Upload all prompts with "production" label
python scripts/upload_prompts.py

# Preview first
python scripts/upload_prompts.py --dry-run

# Upload only a specific lab
python scripts/upload_prompts.py --prefix lab01

# Verify what's in Langfuse
python scripts/upload_prompts.py --list
```

```env
# .env — switch from file to Langfuse
PROMPT_SOURCE=langfuse
```

Once switched, edit prompts in the Langfuse UI (**Prompts** sidebar), create new versions, and move the `production` label — scripts pick up changes on next run with zero code changes. Falls back to file automatically if a prompt isn't found.

**When to use which strategy:**

| Strategy | When |
|----------|------|
| **Files in git** (default) | Learning, development, prompts tightly coupled to code |
| **Langfuse** | Production, teams with prompt engineers, A/B testing via labels |
| **Hybrid: git + Langfuse** | Teams that want PR review on prompts but production flexibility — CI/CD uploads on merge, Langfuse serves at runtime |
| **Database** | Multi-tenant apps needing per-customer prompts with programmatic access |

See the [README — Prompt Management: Choosing a Strategy](../README.md#prompt-management-choosing-a-strategy) for a full comparison.

## Configuring Langfuse with Each Framework

Each framework integrates with Langfuse differently. The shared module `labs/_lab_common.py` handles all of this automatically, but understanding the integration patterns helps when building your own applications.

### Pydantic AI + Langfuse

The workshop uses Langfuse SDK v5 decorators and explicit spans. To capture framework-level model and tool spans, [enable Pydantic AI instrumentation](https://langfuse.com/integrations/frameworks/pydantic-ai).

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider
from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()  # reads LANGFUSE_* env vars

# 1. Configure the model for your provider
model = OpenAIChatModel("gemma4:e2b", provider=OllamaProvider())

# 2. Create an agent with a system prompt
agent = Agent(model, system_prompt="You are a helpful assistant.")

# 3. Wrap calls with @observe for custom trace hierarchy
@observe(name="my-pipeline")
def run(query: str) -> str:
    # propagate_attributes sets tags/metadata on the trace
    result = agent.run_sync(query, model_settings={"max_tokens": 2048})
    # Score the trace
    langfuse.create_score(
        trace_id=langfuse.get_current_trace_id(),
        name="quality", value=0.9, data_type="NUMERIC"
    )
    return result.output

# 4. Run with context attributes
with propagate_attributes(tags=["my-app"], user_id="alice"):
    answer = run("What is Python?")
langfuse.flush()
```

**Key points:**
- `OllamaProvider()` uses the OpenAI-compatible endpoint — set `max_tokens=2048+` to handle thinking models (or set `OLLAMA_THINK=false` in `.env` when using `get_llm_client()` which calls the native API)
- `@observe` creates workflow spans. Framework-level spans require Pydantic AI instrumentation.
- Use `propagate_attributes()` at the call site for tags, user_id, session_id

### LangGraph + Langfuse

LangGraph uses `langchain-core` but the lab scripts avoid `langchain-openai` by making LLM calls through the project's existing `llm_client.py`. Langfuse integration is manual via `@observe` and `traced_llm_call`:

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langfuse import get_client, observe
from labs._lab_common import traced_llm_call

langfuse = get_client()

class MyState(TypedDict):
    query: str
    answer: str

# 1. Each graph node is an @observe-decorated function
@observe(name="generate-answer")
def generate(state: MyState) -> dict:
    # traced_llm_call logs input/output/model/tokens to Langfuse automatically
    content = traced_llm_call([
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": state["query"]},
    ])
    return {"answer": content}

# 2. Build the graph
graph = StateGraph(MyState)
graph.add_node("generate", generate)
graph.add_edge(START, "generate")
graph.add_edge("generate", END)
app = graph.compile()

# 3. Wrap invocation with @observe for the root trace
@observe(name="my-graph")
def run(query: str) -> str:
    result = app.invoke({"query": query, "answer": ""})
    return result["answer"]
```

**Key points:**
- No `langchain-openai` needed — `traced_llm_call()` handles LLM calls with full Langfuse generation tracking
- Each `@observe`-decorated node becomes a child span in the Langfuse trace
- LangGraph features (conditional edges, cycles, fan-out) are all compatible with this approach
- `call_llm()` is the non-traced variant for when you only need the content

### smolagents + Langfuse

smolagents is OTEL-native. Tools are functions decorated with `@tool`, and the `ToolCallingAgent` orchestrates them:

```python
from smolagents import ToolCallingAgent, OpenAIServerModel, tool
from langfuse import get_client, observe
from labs._lab_common import traced_llm_call

langfuse = get_client()

# 1. Configure model for Ollama
model = OpenAIServerModel(
    model_id="gemma4:e2b",
    api_base="http://localhost:11434/v1",
    api_key="ollama",
)

# 2. Define tools with proper docstring format (Args: section required!)
@tool
def search(query: str) -> str:
    """Search for information about a topic.

    Args:
        query: The search term.
    """
    return "Search result for: " + query

# 3. Create agent
agent = ToolCallingAgent(tools=[search], model=model, max_steps=6)

# 4. Wrap with @observe for Langfuse tracing
@observe(name="my-agent")
def run(query: str) -> str:
    result = agent.run(query)
    return str(result)
```

**Key points:**
- `@tool` docstrings **must** include an `Args:` section or agent creation fails with `TypeError`
- `@observe` wraps the agent run. The labs inspect `agent.memory.steps` to report tool activity.
- Use `traced_llm_call()` inside tools when you need a sub-LLM-call (e.g., for verification)
- `agent.memory.steps` gives post-run access to tool calls, steps, and reasoning

### Google ADK + Langfuse

Google ADK is a production-grade agent runner: `LlmAgent` + `LiteLlm` (for multi-provider routing) + `InMemoryRunner` (event-stream execution). Tools are plain Python functions — no decorator needed — and Langfuse tracing is layered via `@observe` wrappers.

```python
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from langfuse import get_client, observe
from labs._lab_common import traced_llm_call, run_adk_agent_sync, get_adk_model

langfuse = get_client()

# 1. Model via LiteLlm — routes to Ollama / Gemini / Azure / Bedrock by env
model = get_adk_model()  # resolves from LLM_PROVIDER + *_MODEL env vars

# 2. Tools are naked functions with Google-style docstrings
def search(query: str) -> str:
    """Search for information about a topic.

    Args:
        query: The search term.
    """
    return f"Search result for: {query}"

# 3. Create agent and run via the sync wrapper (ADK has no native run_sync)
agent = LlmAgent(name="researcher", model=model, instruction="Answer via search.", tools=[search])

@observe(name="adk-agent", as_type="agent")
def run(query: str) -> str:
    return run_adk_agent_sync(agent, query, app_name="demo-app")
```

**Key points:**
- ADK has **no `run_sync`**; use `run_adk_agent_sync()` (wraps `asyncio.run(runner.run_async(...))`)
- Multimodal: build a `types.Content` with mixed `Part(text=...)` + `Part(inline_data=Blob(data=bytes, mime_type="image/jpeg"))` parts — helper `adk_image_content()` does this
- LiteLlm model strings: `ollama_chat/<model>`, `gemini/<model>`, `azure/<model>`, `bedrock/<model>`
- Wrap the outer call with `@observe(as_type="agent")` to get a clean root span in Langfuse; use `traced_llm_call()` inside tools for sub-LLM calls

---

## Running the Labs

```bash
# Run any lab script directly with uv:
uv run python labs/lab01_pipeline_chain/pydantic_ai_pipeline.py

# Or from the project root (if your venv is active):
python labs/lab01_pipeline_chain/pydantic_ai_pipeline.py

# Run all four framework implementations of a lab to compare:
uv run python labs/lab01_pipeline_chain/pydantic_ai_pipeline.py
uv run python labs/lab01_pipeline_chain/langgraph_pipeline.py
uv run python labs/lab01_pipeline_chain/smolagents_pipeline.py
uv run --locked --extra google-adk python labs/lab01_pipeline_chain/adk_pipeline.py

# Run barebone variants (self-contained, no shared modules):
uv run python labs/lab01_pipeline_chain/pydantic_ai_pipeline_barebone.py
uv run python labs/lab01_pipeline_chain/langgraph_pipeline_barebone.py
uv run python labs/lab01_pipeline_chain/smolagents_pipeline_barebone.py
uv run --locked --extra google-adk python labs/lab01_pipeline_chain/adk_pipeline_barebone.py
```

After each run, open Langfuse at `http://localhost:3000` and navigate to **Tracing** to inspect the generated traces, spans, and scores.

## Durable approval with LangGraph

From the repository root, submit a draft for review, then approve it in a separate invocation. The exercise uses SQLite and can run without Docker or a model. Configure Langfuse in `.env` to see the traces.

```bash
uv run labs/durable_approval.py start release-1 "Publish the workshop release notes"
uv run labs/durable_approval.py resume release-1 approve

uv run labs/durable_approval.py start release-2 "Publish an unfinished draft"
uv run labs/durable_approval.py resume release-2 reject
```

The first command returns `awaiting_review` with the draft and the available decisions. It saves the workflow in `.cache/durable-approval.sqlite3` and exits. The second command reopens the same database, finds the checkpoint by thread ID, and uses `Command(resume=...)` to give LangGraph the decision. Approval records a simulated publication in the graph state. Rejection terminates the graph at the review node. Use a fresh thread ID for a new draft, or pass `--db PATH` before the subcommand to choose another database.

Langfuse records the two invocations as separate traces within the session named by the thread ID. Look for the `simulate-publication` span on the approval path. When adapting this pattern to a real external write, use a stable idempotency key because a resumed graph can retry work after a failure. [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)

## Lab Overview Table

| Lab | Pattern | Use Case | Standard Scripts | Barebone Scripts | OCR Scripts |
|-----|---------|----------|-----------------|-----------------|-------------|
| 01 | Pipeline / Prompt Chain | Customer feedback processing | `pydantic_ai_pipeline.py`, `langgraph_pipeline.py`, `smolagents_pipeline.py`, `adk_pipeline.py` | `*_pipeline_barebone.py` (×4) | `*_pipeline_ocr.py` (×8) |
| 02 | Router | Support ticket routing | `pydantic_ai_router.py`, `langgraph_router.py`, `smolagents_router.py`, `adk_router.py` | `*_router_barebone.py` (×4) | `*_router_ocr.py` (×8) |
| 03 | Parallelization | Product review multi-analysis | `pydantic_ai_parallel.py`, `langgraph_parallel.py`, `smolagents_parallel.py`, `adk_parallel.py` | `*_parallel_barebone.py` (×4) | `*_parallel_ocr.py` (×8) |
| 04 | Evaluator-Optimizer Loop | Technical Q&A refinement | `pydantic_ai_eval_opt.py`, `langgraph_eval_opt.py`, `smolagents_eval_opt.py`, `adk_eval_opt.py` | `*_eval_opt_barebone.py` (×4) | `*_eval_opt_ocr.py` (×8) |
| 05 | Tool Use | Research assistant | `pydantic_ai_tools.py`, `langgraph_tools.py`, `smolagents_tools.py`, `adk_tools.py` | `*_tools_barebone.py` (×4) | — |
| 06 | ReAct Agent | Fact verification | `pydantic_ai_react.py`, `langgraph_react.py`, `smolagents_react.py`, `adk_react.py` | `*_react_barebone.py` (×4) | — |
| 07 | Planning Agent | Technology research planner | `pydantic_ai_planning.py`, `langgraph_planning.py`, `smolagents_planning.py`, `adk_planning.py` | `*_planning_barebone.py` (×4) | — |
| 08 | RAG Agent | Knowledge base Q&A with citations | `pydantic_ai_rag.py`, `langgraph_rag.py`, `smolagents_rag.py`, `adk_rag.py` | `*_rag_barebone.py` (×4) | — |
| 09 | Tool Calling + MCP | IoT sensor queries | `pydantic_ai_mcp.py`, `langgraph_mcp.py`, `smolagents_mcp.py`, `adk_mcp.py` + `mcp_server/server.py` | `*_mcp_barebone.py` (×4) | — |
| 10 | RAG with Reranking | Multi-strategy retrieval + LLM reranking | `pydantic_ai_rag_rerank.py`, `langgraph_rag_rerank.py`, `smolagents_rag_rerank.py`, `adk_rag_rerank.py` | `*_rag_rerank_barebone.py` (×4) | — |
| 11 | GraphRAG | Knowledge graph-based retrieval | `pydantic_ai_graphrag.py`, `langgraph_graphrag.py`, `smolagents_graphrag.py`, `adk_graphrag.py` | `*_graphrag_barebone.py` (×4) | — |
| 12 | A2A Communication | Agent-to-Agent specialist routing | `pydantic_ai_a2a.py`, `langgraph_a2a.py`, `smolagents_a2a.py`, `adk_a2a.py` | `*_a2a_barebone.py` (×4) | — |
| 13 | A2A Orchestrator | Dynamic task decomposition | `pydantic_ai_a2a_orchestrator.py`, `langgraph_a2a_orchestrator.py`, `smolagents_a2a_orchestrator.py`, `adk_a2a_orchestrator.py` | `*_a2a_orchestrator_barebone.py` (×4) | — |
| 14 | A2A Debate | Multi-perspective argumentation | `pydantic_ai_a2a_debate.py`, `langgraph_a2a_debate.py`, `smolagents_a2a_debate.py`, `adk_a2a_debate.py` | `*_a2a_debate_barebone.py` (×4) | — |
| 15 | Deep Agent | Research and critique | `deepagents_research.py` | `deepagents_research_barebone.py` | — |

---

## Lab 01: Pipeline / Prompt Chain

### Pattern Description

Sequential processing where each stage's output feeds into the next. This is the simplest agentic pattern -- a fixed sequence of LLM calls where each stage transforms or enriches the data before passing it forward.

![Pipeline Chain](images/01-pipeline-chain.svg)

### Use Case

Customer feedback processing through a three-stage pipeline:
1. **Extract** key issues from raw customer feedback
2. **Classify** sentiment (positive/negative/neutral) and urgency (high/medium/low)
3. **Summarize** with an action summary including specific recommendations

### Test Data

> **Source:** `synthetic_data/user_inputs/lab01_feedback_samples.json`

Four customer feedback samples covering different scenarios:
- A negative, high-urgency bug report (mobile checkout crashing)
- A positive, low-urgency feature request (dashboard praise + PDF export request)
- A neutral, low-urgency observation (satisfactory delivery)
- An OCR-extracted business letter (partnership proposal from scanned document)

### Architecture

![Pipeline Architecture](images/pipeline-architecture.svg)

### What to Look For in Langfuse

- Root trace `"pipeline-chain"` with 3 child stages (extract, classify, summarize)
- Per-stage timing -- which stage is slowest? (classification tends to be fastest)
- `pipeline-completeness` score (NUMERIC, 0.5 or 1.0) -- did all stages produce valid output?
- `classification-valid` score (BOOLEAN) -- did the classifier include both sentiment and urgency?
- Compare framework implementations side-by-side using tag filters

### Framework Comparison

| Aspect | Pydantic AI | LangGraph | smolagents |
|--------|-------------|-----------|------------|
| Approach | 3 separate `Agent` instances, called sequentially via `run_sync` | `StateGraph` with 3 nodes (`extract` -> `classify` -> `summarize`) connected by edges | `ToolCallingAgent` with 3 tools (`extract_issues`, `classify_feedback`, `summarize_actions`) |
| State passing | Each agent receives the previous agent's output as input string | Typed `PipelineState` dict flows through the graph | Agent orchestrates tool calls, passing outputs between them |
| Tracing | Root `@observe("pipeline-chain")` wraps the agent calls | `@observe` on each node + `traced_llm_call` inside | `traced_llm_call` records model generations inside each tool |
| Key insight | Simplest and most readable; explicit sequential flow | Graph structure makes the flow explicit and visual | Agent decides tool order (may not always follow the intended sequence) |

### Running

```bash
# Standard (uses shared modules + external prompts):
uv run python labs/lab01_pipeline_chain/pydantic_ai_pipeline.py
uv run python labs/lab01_pipeline_chain/langgraph_pipeline.py
uv run python labs/lab01_pipeline_chain/smolagents_pipeline.py
uv run --locked --extra google-adk python labs/lab01_pipeline_chain/adk_pipeline.py

# Barebone (self-contained, inline prompts, no shared imports):
uv run python labs/lab01_pipeline_chain/pydantic_ai_pipeline_barebone.py
uv run python labs/lab01_pipeline_chain/langgraph_pipeline_barebone.py
uv run python labs/lab01_pipeline_chain/smolagents_pipeline_barebone.py
uv run --locked --extra google-adk python labs/lab01_pipeline_chain/adk_pipeline_barebone.py

# OCR variants:
uv run python labs/lab01_pipeline_chain/pydantic_ai_pipeline_ocr.py
uv run python labs/lab01_pipeline_chain/langgraph_pipeline_ocr.py
uv run python labs/lab01_pipeline_chain/smolagents_pipeline_ocr.py
uv run --locked --extra google-adk python labs/lab01_pipeline_chain/adk_pipeline_ocr.py

# OCR barebone variants:
uv run python labs/lab01_pipeline_chain/pydantic_ai_pipeline_ocr_barebone.py
uv run python labs/lab01_pipeline_chain/langgraph_pipeline_ocr_barebone.py
uv run python labs/lab01_pipeline_chain/smolagents_pipeline_ocr_barebone.py
uv run --locked --extra google-adk python labs/lab01_pipeline_chain/adk_pipeline_ocr_barebone.py
```

### Tags

`lab-01`, `pipeline`, `pydantic-ai` / `langgraph` / `smolagents` / `google-adk` (barebone scripts add `barebone` tag; OCR scripts add `ocr` tag)

---

## Lab 02: Router

### Pattern Description

An LLM classifies incoming requests and routes them to specialized handlers. The router pattern is fundamental to any multi-skill support system -- it decides who should handle the request before any domain-specific work begins.

![Router](images/02-router.svg)

### Use Case

Customer support ticket routing: classify incoming queries and route to one of three specialized handlers:
- **Technical** -- software bugs, API errors, integration issues
- **Billing** -- invoices, payments, refunds, pricing, billing address
- **General** -- account info, feature requests, general inquiries

### Test Data

> **Source:** `synthetic_data/user_inputs/lab02_support_queries.json`

Six support queries with expected routing labels:

| Query | Expected Route |
|-------|---------------|
| "500 error when calling /api/users endpoint..." | technical |
| "Refund for double charge on invoice #12345..." | billing |
| "What new features are planned for Q3?..." | general |
| "Webhook integration with Slack stopped working..." | technical |
| "How do I update my billing address?..." | billing |
| OCR-extracted invoice with pricing discrepancy | billing |

### Architecture

![Router Architecture](images/router-architecture.svg)

### What to Look For in Langfuse

- Root trace `"router"` containing a classification step and a handler step
- `routing-accuracy` score (BOOLEAN) -- did the router pick the correct handler?
- Overall accuracy printed at the end (correct / total)
- Trace metadata shows the chosen route and whether it matched the expected route
- Compare routing consistency across frameworks

### Framework Comparison

| Aspect | Pydantic AI | LangGraph | smolagents |
|--------|-------------|-----------|------------|
| Approach | `router_agent` classifies, then dispatches to `technical_agent` / `billing_agent` / `general_agent` | `StateGraph` with `classify` node + conditional edges to 3 handler nodes | `ToolCallingAgent` with 3 handler tools (`handle_technical_issue`, `handle_billing_issue`, `handle_general_inquiry`) |
| Routing mechanism | String matching on router agent output to select handler agent | `add_conditional_edges` on graph based on `route_decision` function | Agent natively picks the right tool based on tool descriptions |
| Tracing | Workflow span wraps the router and handler | `@observe` on classify + each handler node; `traced_llm_call` inside | Route detected by inspecting `memory.steps` for tool name |
| Key insight | Two explicit LLM calls make routing decision transparent | Conditional edges model routing naturally as a graph | Agent's tool selection IS the routing -- most natural for this pattern |

### Running

```bash
# Standard:
uv run python labs/lab02_router/pydantic_ai_router.py
uv run python labs/lab02_router/langgraph_router.py
uv run python labs/lab02_router/smolagents_router.py
uv run --locked --extra google-adk python labs/lab02_router/adk_router.py

# Barebone:
uv run python labs/lab02_router/pydantic_ai_router_barebone.py
uv run python labs/lab02_router/langgraph_router_barebone.py
uv run python labs/lab02_router/smolagents_router_barebone.py
uv run --locked --extra google-adk python labs/lab02_router/adk_router_barebone.py

# OCR variants:
uv run python labs/lab02_router/pydantic_ai_router_ocr.py
uv run python labs/lab02_router/langgraph_router_ocr.py
uv run python labs/lab02_router/smolagents_router_ocr.py
uv run --locked --extra google-adk python labs/lab02_router/adk_router_ocr.py

# OCR barebone variants:
uv run python labs/lab02_router/pydantic_ai_router_ocr_barebone.py
uv run python labs/lab02_router/langgraph_router_ocr_barebone.py
uv run python labs/lab02_router/smolagents_router_ocr_barebone.py
uv run --locked --extra google-adk python labs/lab02_router/adk_router_ocr_barebone.py
```

### Tags

`lab-02`, `router`, `pydantic-ai` / `langgraph` / `smolagents` / `google-adk` (barebone scripts add `barebone` tag; OCR scripts add `ocr` tag)

---

## Lab 03: Parallelization

### Pattern Description

Multiple independent analyses run concurrently on the same input, then an aggregator combines the results. This pattern demonstrates how to reduce latency by running non-dependent LLM calls in parallel.

![Parallelization](images/03-parallelization.svg)

### Use Case

Product review multi-analysis with three parallel analyzers and a sequential aggregator:
1. **Sentiment Analyzer** -- positive/negative/mixed with confidence score
2. **Feature Extractor** -- lists positive (+) and negative (-) features mentioned
3. **Recommendation Generator** -- suggests 2-3 specific product improvements
4. **Aggregator** -- combines all three into a structured summary

### Test Data

> **Source:** `synthetic_data/user_inputs/lab03_reviews.json`

Three inputs for multi-analysis:
- A laptop review (great battery/keyboard, poor webcam/speakers)
- A product with fast shipping and easy setup but a buggy companion app
- An OCR-extracted Q1 performance report (revenue, users, uptime metrics)

### Architecture

![Parallelization Architecture](images/parallelization-architecture.svg)

### What to Look For in Langfuse

- Root trace `"parallel-analysis"` with 3 sibling analysis spans + 1 aggregation span
- Parallel vs. sequential timing -- `parallel_time_s` vs. `aggregate_time_s` in metadata
- `analysis-completeness` score (NUMERIC, 0.5 or 1.0) -- did all 3 analyses produce output?
- Straggler detection: which of the 3 parallel branches took longest?
- Cost comparison: parallel execution uses 3 LLM calls simultaneously

### Framework Comparison

| Aspect | Pydantic AI | LangGraph | smolagents |
|--------|-------------|-----------|------------|
| Approach | `asyncio.gather()` on 3 async agent `run()` calls | Fan-out from `START` to 3 parallel nodes, fan-in to `aggregate` node | `ToolCallingAgent` calls 3 tools sequentially (no native parallel support) |
| Parallelism | True parallel via Python `asyncio` | Graph-level parallelism via fan-out edges from START | Sequential -- agent calls tools one at a time |
| Aggregation | Separate `aggregator_agent.run()` after gather | Dedicated `aggregate` node with edges from all 3 analysis nodes | Agent synthesizes in its final reasoning step |
| Tracing | Workflow span wraps the parallel analyses and aggregation | `@observe` on each of 4 nodes | Completeness checked via output text heuristics |
| Key insight | True async parallelism, most efficient | Graph fan-out/fan-in makes parallelism structural | Agent decides tool order -- no parallelism guarantee |

### Running

```bash
# Standard:
uv run python labs/lab03_parallelization/pydantic_ai_parallel.py
uv run python labs/lab03_parallelization/langgraph_parallel.py
uv run python labs/lab03_parallelization/smolagents_parallel.py
uv run --locked --extra google-adk python labs/lab03_parallelization/adk_parallel.py

# Barebone:
uv run python labs/lab03_parallelization/pydantic_ai_parallel_barebone.py
uv run python labs/lab03_parallelization/langgraph_parallel_barebone.py
uv run python labs/lab03_parallelization/smolagents_parallel_barebone.py
uv run --locked --extra google-adk python labs/lab03_parallelization/adk_parallel_barebone.py

# OCR variants:
uv run python labs/lab03_parallelization/pydantic_ai_parallel_ocr.py
uv run python labs/lab03_parallelization/langgraph_parallel_ocr.py
uv run python labs/lab03_parallelization/smolagents_parallel_ocr.py
uv run --locked --extra google-adk python labs/lab03_parallelization/adk_parallel_ocr.py

# OCR barebone variants:
uv run python labs/lab03_parallelization/pydantic_ai_parallel_ocr_barebone.py
uv run python labs/lab03_parallelization/langgraph_parallel_ocr_barebone.py
uv run python labs/lab03_parallelization/smolagents_parallel_ocr_barebone.py
uv run --locked --extra google-adk python labs/lab03_parallelization/adk_parallel_ocr_barebone.py
```

### Tags

`lab-03`, `parallelization`, `pydantic-ai` / `langgraph` / `smolagents` / `google-adk` (barebone scripts add `barebone` tag; OCR scripts add `ocr` tag)

---

## Lab 04: Evaluator-Optimizer Loop

### Pattern Description

A generator produces an answer, an evaluator scores it on multiple dimensions, and if the score is below a threshold, an optimizer rewrites the answer incorporating the feedback. This cycle repeats until quality converges or a maximum number of iterations is reached.

![Evaluator-Optimizer](images/04-evaluator-optimizer.svg)

### Use Case

Technical Q&A refinement: given a technical question, iteratively improve the answer quality.
- **Generator** -- produces a comprehensive technical answer
- **Evaluator** -- scores on Accuracy, Completeness, and Clarity (0.0-1.0 each) plus an Overall score
- **Optimizer** -- rewrites the answer addressing the evaluator's specific feedback
- **Threshold** -- Overall >= 0.95 triggers convergence; max 3 iterations

### Test Data

> **Source:** `synthetic_data/user_inputs/lab04_questions.json`

Six technical questions (easy → hard, so later questions are more likely to require multiple iterations):
- "Explain the difference between REST and GraphQL APIs. When should you use each?"
- "What is a database index and how does it improve query performance?"
- "How does garbage collection work in Python?"
- "What are the main challenges in OCR for degraded document images, and what techniques help improve accuracy?"
- "Compare event-driven architecture vs. request-response for a real-time analytics pipeline handling 50K events/sec. Cover throughput, latency, failure recovery, back-pressure handling, and operational complexity trade-offs with concrete examples."
- "Explain how TLS 1.3 differs from TLS 1.2 in its handshake, cipher suite negotiation, and forward secrecy guarantees. Include the specific round-trip reduction and why certain legacy algorithms were removed."

### Architecture

![Evaluator-Optimizer Architecture](images/evaluator-optimizer-architecture.svg)

### What to Look For in Langfuse

- Root trace `"eval-opt-loop"` with nested generate/evaluate/optimize cycles
- `iteration-{n}-quality` scores (NUMERIC) -- track quality progression across iterations
- `final-quality` score -- the last evaluation score
- Metadata: `iterations` count, `final_score`, `converged` (boolean)
- Cost per final output including all iteration attempts
- Compare convergence speed across frameworks

### Framework Comparison

| Aspect | Pydantic AI | LangGraph | smolagents |
|--------|-------------|-----------|------------|
| Approach | 3 separate `Agent` instances (generator, evaluator, optimizer) in a Python `for` loop | Cyclic `StateGraph`: `generate` -> `evaluate` -> conditional edge to `optimize` or `END` | `ToolCallingAgent` with `generate_answer`, `evaluate_answer`, `optimize_answer` tools |
| Loop control | Python `for` loop with `break` on convergence | `should_continue` function returns `"optimize"` or `"done"` | Agent prompt instructs the loop; `max_steps=10` as safety limit |
| State management | Local variables accumulate between iterations | Typed `EvalOptState` tracks question, answer, evaluation, score, iteration, converged | Agent manages state internally; scores extracted from `memory.steps` observations |
| Tracing | Scores attached per iteration | `@observe` on each node; cyclic graph visible in trace tree | Evaluation scores parsed from tool observations |
| Key insight | Simplest to understand; loop is explicit Python | Graph cycles model the pattern structurally; `should_continue` is clean | Agent autonomously decides when to stop -- most "agentic" but least predictable |

### Running

```bash
# Standard:
uv run python labs/lab04_evaluator_optimizer/pydantic_ai_eval_opt.py
uv run python labs/lab04_evaluator_optimizer/langgraph_eval_opt.py
uv run python labs/lab04_evaluator_optimizer/smolagents_eval_opt.py
uv run --locked --extra google-adk python labs/lab04_evaluator_optimizer/adk_eval_opt.py

# Barebone:
uv run python labs/lab04_evaluator_optimizer/pydantic_ai_eval_opt_barebone.py
uv run python labs/lab04_evaluator_optimizer/langgraph_eval_opt_barebone.py
uv run python labs/lab04_evaluator_optimizer/smolagents_eval_opt_barebone.py
uv run --locked --extra google-adk python labs/lab04_evaluator_optimizer/adk_eval_opt_barebone.py

# OCR variants:
uv run python labs/lab04_evaluator_optimizer/pydantic_ai_eval_opt_ocr.py
uv run python labs/lab04_evaluator_optimizer/langgraph_eval_opt_ocr.py
uv run python labs/lab04_evaluator_optimizer/smolagents_eval_opt_ocr.py
uv run --locked --extra google-adk python labs/lab04_evaluator_optimizer/adk_eval_opt_ocr.py

# OCR barebone variants:
uv run python labs/lab04_evaluator_optimizer/pydantic_ai_eval_opt_ocr_barebone.py
uv run python labs/lab04_evaluator_optimizer/langgraph_eval_opt_ocr_barebone.py
uv run python labs/lab04_evaluator_optimizer/smolagents_eval_opt_ocr_barebone.py
uv run --locked --extra google-adk python labs/lab04_evaluator_optimizer/adk_eval_opt_ocr_barebone.py
```

### Tags

`lab-04`, `evaluator-optimizer`, `pydantic-ai` / `langgraph` / `smolagents` / `google-adk` (barebone scripts add `barebone` tag; OCR scripts add `ocr` tag)

---

## Lab 05: Tool Use

### Pattern Description

An LLM agent decides which tools to call, in what order, and with what arguments to answer a query. Tools run on a **Dockerized MCP server** -- all tool calls go over HTTP via the Model Context Protocol, not inline Python functions.

![Tool Use Agent](images/05-tool-use-agent.svg)

### Prerequisites

The MCP tools server must be running in Docker:

```bash
docker compose up -d mcp-tools-server
```

Verify at: http://localhost:8002/docs (Swagger UI) or http://localhost:8002/openapi.json

### Use Case

Research assistant with three tools served over MCP:
- **calculator** -- evaluates Python math expressions (e.g., `15/100 * 2500`, `42 * 17`)
- **knowledge_lookup** -- looks up information about technology topics (python, rust, docker, kubernetes, langfuse)
- **text_analyzer** -- analyzes text metrics (word count, character count, sentence count, keywords)

### Test Data

> **Source:** `synthetic_data/user_inputs/lab05_tool_use.json`

Three multi-step queries -- each requires **multiple tools** called sequentially:
- "What is Python and how many characters are in its description?" -> knowledge_lookup -> text_analyzer (2 tools)
- "Calculate 15% of 2500 and tell me about Docker." -> calculator -> knowledge_lookup (2 tools)
- "How many words are in the Rust description? Also, what's 42 * 17?" -> knowledge_lookup -> text_analyzer -> calculator (3 tools)

Each query is designed so the agent **must chain tools** -- e.g., first look up a description, then analyze it. All tool calls route through the MCP server over HTTP.

### Architecture

```
Lab script (host) --HTTP--> mcp-tools-server:8002 (Docker)
                            FastMCP streamable-http
                            3 tools: calculator, knowledge_lookup, text_analyzer
```

![Tool Use Architecture](images/tool-use-agent-architecture.svg)

### What to Look For in Langfuse

- Root trace `"tool-use-agent"` with nested tool call spans
- `tool-usage` score (NUMERIC, 0.0 or 1.0) -- did the agent use any tools at all?
- `tool-count` score (NUMERIC) -- how many tool calls were made (expect 2-3 per query)
- **Metadata**: `mcp_url` shows the MCP server endpoint
- **Multi-tool queries:** Verify the agent chains tools correctly -- e.g., Q1 should first call `knowledge_lookup("Python")`, then feed the result to `text_analyzer(description, "chars")`
- Compare tool selection accuracy across frameworks

### Framework Comparison

| Aspect | Pydantic AI | LangGraph | smolagents |
|--------|-------------|-----------|------------|
| MCP integration | Native (`MCPToolset`) | `fastmcp.Client` + text parsing | `@tool` wrappers over `fastmcp.Client` |
| Tool discovery | Automatic via MCP protocol | Dynamic at startup (`list_tools`) | Manual wrappers mirroring MCP schema |
| Tool execution | Agent calls MCP directly | TOOL: parsed, dispatched to MCP | smolagents calls wrapper, wrapper calls MCP |
| Async/sync | Async (`agent.run()`) | Sync (`asyncio.run()` per MCP call) | Sync (`asyncio.run()` per MCP call) |
| Tracing | Auto OTEL for agent + tools | Manual `@observe` on dispatch | Auto OTEL spans |

### Running

```bash
# Start infrastructure first
docker compose up -d mcp-tools-server

# Standard:
python labs/lab05_tool_use/pydantic_ai_tools.py
python labs/lab05_tool_use/langgraph_tools.py
python labs/lab05_tool_use/smolagents_tools.py
uv run --locked --extra google-adk python labs/lab05_tool_use/adk_tools.py

# Barebone:
python labs/lab05_tool_use/pydantic_ai_tools_barebone.py
python labs/lab05_tool_use/langgraph_tools_barebone.py
python labs/lab05_tool_use/smolagents_tools_barebone.py
uv run --locked --extra google-adk python labs/lab05_tool_use/adk_tools_barebone.py
```

### Tags

`lab-05`, `tool-use`, `pydantic-ai` / `langgraph` / `smolagents` / `google-adk` (barebone scripts add `barebone` tag)

---

## Lab 06: ReAct Agent

### Pattern Description

The ReAct (Reasoning + Acting) pattern interleaves thinking and acting. The agent reasons about what to do next, takes an action (tool call), observes the result, and repeats until it reaches a conclusion. This is the most common pattern for agents that need to gather information before answering.

![ReAct Agent](images/06-react-agent.svg)

### Use Case

Fact-verification agent: given a claim, the agent searches a fact database for evidence, verifies the claim against the evidence, and provides a final verdict (VERIFIED: true or VERIFIED: false).

### Test Data

> **Source:** `synthetic_data/user_inputs/lab06_react_claims.json`

Four claims with expected verdicts:

| Claim | Expected |
|-------|----------|
| "Python was created by Guido van Rossum and first released in 1991." | true |
| "Docker was released before Kubernetes." | true |
| "Rust was created at Google and first released in 2013." | false |
| OCR-extracted claim: "Tesseract OCR was originally developed by Google in 2006." | false |

Fact database includes entries for: python (creator, typing), docker (year), kubernetes (origin), rust (creator), linux (creator), git (creator), tesseract OCR (origin, accuracy).

### Architecture

![ReAct Architecture](images/react-agent-architecture.svg)

### What to Look For in Langfuse

- Root trace `"react-agent"` with iterative think/act/observe cycles
- `verification-accuracy` score (BOOLEAN) -- did the agent reach the correct verdict?
- `efficiency` score (NUMERIC, 0.0-1.0) -- penalizes excessive tool calls (1.0 - (tools - 2) * 0.2)
- Metadata: `tools_called` list, `iterations` count, `verdict`, `correct`
- In LangGraph: explicit `think` and `act` nodes alternate in the trace tree
- Compare reasoning depth: how many search queries does each framework need?

### Framework Comparison

| Aspect | Pydantic AI | LangGraph | smolagents |
|--------|-------------|-----------|------------|
| Approach | `Agent` with `search_facts` and `verify_claim` tools; agent loop is implicit | Cyclic `StateGraph`: `think` -> `act` -> conditional back to `think` or `END` | `ToolCallingAgent` with `search_facts` and `verify_claim` tools; IS a ReAct agent by design |
| ReAct loop | Implicit -- agent's native loop reasons, calls tools, observes | Explicit -- `think_node` generates Thought+Action, `act_node` executes and records Observation | Implicit -- ToolCallingAgent natively follows think-act-observe |
| State tracking | Agent manages internally via message history | `ReActState` TypedDict tracks thoughts, actions, observations, iteration count, verdict | Agent manages via `memory.steps` |
| Termination | Agent decides when to output final answer with `VERIFIED:` prefix | `should_continue` checks for verdict or max 5 iterations | Agent decides when to provide final answer; `max_steps=8` as limit |
| Tracing | Tool calls in message parts; verdict parsed from output text | Each think/act is a named span; reasoning chain visible as numbered thoughts | Tool calls in memory.steps; steps counted for efficiency score |
| Key insight | Simplest code -- ReAct is just an agent with tools | Most educational -- you see every Thought/Action/Observation explicitly | smolagents IS a ReAct framework -- this is its native pattern |

### Running

```bash
# Standard:
uv run python labs/lab06_react_agent/pydantic_ai_react.py
uv run python labs/lab06_react_agent/langgraph_react.py
uv run python labs/lab06_react_agent/smolagents_react.py
uv run --locked --extra google-adk python labs/lab06_react_agent/adk_react.py

# Barebone:
uv run python labs/lab06_react_agent/pydantic_ai_react_barebone.py
uv run python labs/lab06_react_agent/langgraph_react_barebone.py
uv run python labs/lab06_react_agent/smolagents_react_barebone.py
uv run --locked --extra google-adk python labs/lab06_react_agent/adk_react_barebone.py
```

### Tags

`lab-06`, `react`, `pydantic-ai` / `langgraph` / `smolagents` / `google-adk` (barebone scripts add `barebone` tag)

---

## Lab 07: Planning Agent

### Pattern Description

A two-phase pattern: first, a planner LLM decomposes a high-level goal into a structured step-by-step plan; then, an executor carries out each step in order using available tools. This separates strategic thinking from tactical execution.

![Planning Agent](images/07-planning-agent.svg)

### Use Case

Technology research planner: given a high-level research goal, the agent creates a numbered plan using structured actions (RESEARCH, COMPARE, SUMMARIZE) and then executes each step with tools.

### Test Data

> **Source:** `synthetic_data/user_inputs/lab07_planning.json`

Three research goals:
- "Research and summarize the key differences between three database technologies: PostgreSQL, MongoDB, and Redis."
- "Create a comparison of Python web frameworks: FastAPI, Django, and Flask, covering performance, ease of use, and ecosystem."
- "Design a document processing pipeline that takes scanned images, performs OCR text extraction, classifies the document type, and routes it to the appropriate handler."

Research database includes entries for: postgresql, mongodb, redis, fastapi, django, flask, tesseract OCR, OCR pipeline architecture.

### Architecture

![Planning Architecture](images/planning-agent-architecture.svg)

### What to Look For in Langfuse

- Root trace `"planning-agent"` with a plan phase and execution steps
- `step-{n}-complete` scores (NUMERIC, 1.0 each) -- one per completed step
- `plan-completion` score (NUMERIC, 0.0-1.0) -- ratio of completed to planned steps
- Metadata: `steps_planned`, `steps_completed`, and the full plan text
- Plan quality: did the planner generate sensible steps? Are RESEARCH/COMPARE/SUMMARIZE actions appropriate?
- Compare plan structure across frameworks

### Framework Comparison

| Aspect | Pydantic AI | LangGraph | smolagents |
|--------|-------------|-----------|------------|
| Approach | `planner` Agent generates plan, `executor` Agent runs each step with tools (`research_topic`, `compare_items`, `write_summary`) | `StateGraph`: `plan` node -> `execute` node (loop) -> `summarize` node | `ToolCallingAgent` with planning instructions in system prompt + 3 tools |
| Plan generation | Separate `planner` agent with specialized system prompt | `plan_node` with `traced_llm_call` | Agent generates plan as its first reasoning step |
| Step execution | `executor` Agent called in a Python loop for each step, with 3 `@executor.tool_plain` tools | `execute_node` dispatches steps via regex-matching (RESEARCH, COMPARE, SUMMARIZE) with `should_continue` for looping | Agent calls tools based on its plan; `max_steps=12` as limit |
| Plan-execution separation | Fully separated -- two distinct agents | Structurally separated -- plan and execute are distinct graph nodes | Blended -- agent both plans and executes in one run |
| Tracing | Workflow span wraps planning and execution. Each step is scored. | `@observe` on plan/execute/summarize nodes; cyclic execution visible | Tool usage extracted from `agent.memory.steps` |
| Key insight | Clearest separation of planning vs. execution | Graph structure models plan-execute-summarize naturally with loops | Least code, but plan quality depends on prompt engineering |

### Running

```bash
# Standard:
uv run python labs/lab07_planning_agent/pydantic_ai_planning.py
uv run python labs/lab07_planning_agent/langgraph_planning.py
uv run python labs/lab07_planning_agent/smolagents_planning.py
uv run --locked --extra google-adk python labs/lab07_planning_agent/adk_planning.py

# Barebone:
uv run python labs/lab07_planning_agent/pydantic_ai_planning_barebone.py
uv run python labs/lab07_planning_agent/langgraph_planning_barebone.py
uv run python labs/lab07_planning_agent/smolagents_planning_barebone.py
uv run --locked --extra google-adk python labs/lab07_planning_agent/adk_planning_barebone.py
```

### Tags

`lab-07`, `planning`, `pydantic-ai` / `langgraph` / `smolagents` / `google-adk` (barebone scripts add `barebone` tag)

---

## Lab 08: RAG Agent

### Pattern Description

Retrieval-Augmented Generation (RAG) combines information retrieval with text generation. The agent searches a knowledge base for relevant documents, evaluates their relevance, optionally refines the search query, and generates an answer grounded ONLY in the retrieved context with explicit citations. This is the **Corrective RAG** variant — it adds a quality gate between retrieval and generation.

### Use Case

A research assistant answers questions using a 15-document knowledge base covering Python, Docker, Kubernetes, SQL, Machine Learning, RAG architecture, LLM observability, and more. The agent must:
- Find relevant documents via BM25 keyword search
- Evaluate whether the retrieved chunks actually answer the question (LLM judge, 0.0-1.0)
- If relevance < 0.5: refine the search query and re-retrieve (max 2 refinements)
- Generate a comprehensive answer citing document IDs (e.g., [doc01], [doc10])

### Test Data

Data is loaded from `synthetic_data/user_inputs/lab08_rag.json`:
- **15 documents** covering software engineering topics (Python, Docker, K8s, SQL, ML, RAG, observability, etc.)
- **5 queries** of varying difficulty: simple (single-doc), multi-hop (requires 2-3 docs), unanswerable (no relevant docs)

### Architecture

The Corrective RAG pipeline has 4 stages with a conditional refinement loop:

1. **Retrieve**: BM25 keyword search returns top-3 document chunks
2. **Evaluate Relevance**: LLM judges whether chunks are relevant (score 0.0-1.0)
3. **Refine Query** (conditional): If relevance < 0.5, LLM rewrites the query and loops back to Retrieve (max 2 iterations)
4. **Generate**: LLM produces answer grounded in retrieved context with [docXX] citations

### What to Look For in Langfuse

- **Root trace**: `"rag-agent"` with retrieve, evaluate, and generate child spans
- **Scores**: `retrieval-relevance` (NUMERIC 0.0-1.0), `answer-grounded` (BOOLEAN), `retrieval-iterations` (NUMERIC), `chunk-count` (NUMERIC)
- **Debugging**: Check retrieval-relevance score — if consistently low, the keyword search isn't matching document vocabulary. Check answer-grounded — if false, the generate prompt isn't enforcing citations.

### Framework Comparison

| Aspect | Pydantic AI | LangGraph | smolagents |
|--------|-------------|-----------|------------|
| RAG loop | Agent + search/evaluate tools | StateGraph: retrieve → evaluate → conditional → generate | Agent with search + evaluate @tools |
| Refinement | Agent decides autonomously | Conditional edge: score < 0.5 → refine → loop | Agent decides via ReAct loop |
| State | Message history + tool results | RAGState TypedDict | agent.memory.steps |
| Tracing | Auto OTEL spans | Manual @observe per node | Auto OTEL spans |

### Running

```bash
# Standard
python labs/lab08_rag/pydantic_ai_rag.py
python labs/lab08_rag/langgraph_rag.py
python labs/lab08_rag/smolagents_rag.py
uv run --locked --extra google-adk python labs/lab08_rag/adk_rag.py

# Barebone (self-contained)
python labs/lab08_rag/pydantic_ai_rag_barebone.py
python labs/lab08_rag/langgraph_rag_barebone.py
python labs/lab08_rag/smolagents_rag_barebone.py
uv run --locked --extra google-adk python labs/lab08_rag/adk_rag_barebone.py
```

### Tags

`lab-08`, `rag`, `pydantic-ai` / `langgraph` / `smolagents` / `google-adk` (barebone scripts add `barebone` tag)

---

## Lab 09: Tool Calling + MCP

### Pattern Description

IoT sensor monitoring agent that connects to a **real MCP server running in Docker**, backed by **MongoDB** with synthetic IoT sensor data (~35k measurements across 12 sensors). The agent discovers and calls 8 tools over HTTP using the Model Context Protocol -- no mocked tools, no in-process stubs.

See also: [MCP & Advanced Tool Calling Guide](mcp-tool-calling-guide.md) for protocol details, best practices, and framework integration patterns.

### Prerequisites

The MCP server and MongoDB must be running in Docker:

```bash
docker compose up -d mcp-server mongodb
```

The MCP server auto-seeds MongoDB on first startup. Verify at:
- MCP endpoint: http://localhost:8001/mcp
- OpenAPI spec: http://localhost:8001/openapi.json
- Swagger UI: http://localhost:8001/docs

### Use Case

An IoT operations assistant answers questions about sensor data across 4 locations (greenhouse, warehouse, rooftop, server room). Example queries:
- "What sensors are in the greenhouse and what are their latest readings?" -> list_sensors -> get_latest_reading
- "Average temperature in the server room over 7 days" -> aggregate_measurements
- "Compare humidity between greenhouse and warehouse" -> compare_sensors
- "Any anomalous temperature readings in the greenhouse?" -> detect_anomalies

### Test Data

Data is loaded from `synthetic_data/user_inputs/lab09_tool_calling_mcp.json`:
- **8 MCP tools**: list_sensors, get_sensor_info, get_latest_reading, query_measurements, aggregate_measurements, compare_sensors, detect_anomalies, get_sensor_summary
- **5 queries** requiring different tool combinations (single-tool, multi-tool-chain)
- **MCP server URL**: `http://localhost:8001/mcp` (configurable via `MCP_SERVER_URL` env var)

Sensor data in MongoDB: 12 sensors across 4 locations, 30 days of 15-minute interval measurements, with injected anomalies for detection exercises.

### Architecture

```
Lab script (host) --HTTP--> mcp-server:8001 (Docker) --pymongo--> mongodb:27017 (Docker)
                            FastMCP streamable-http               12 sensors, ~35k measurements
```

**MCP Server** (`mcp_server/server.py`) -- Dockerized FastMCP server exposing 8 IoT sensor tools over streamable HTTP. Queries MongoDB for real data. Auto-seeds on first startup.

**Agent Scripts** -- Each framework connects to the MCP server over HTTP. Tools are discovered dynamically (LangGraph) or called through thin wrappers (smolagents) or native MCP integration (Pydantic AI).

### What to Look For in Langfuse

- **Root trace**: `"tool-calling-mcp"` with tool call child spans
- **Scores**: `tool-count` (NUMERIC), `tool-selection-accuracy` (NUMERIC 0.0-1.0), `answer-quality` (NUMERIC 0.0-1.0)
- **Metadata**: `mcp_url` shows the MCP server endpoint; `tools_called` lists which tools were invoked
- **Debugging**: Check tool spans for the actual MongoDB query results. Watch for multi-step chains where the agent lists sensors first, then queries individual readings.

### Framework Comparison

| Aspect | Pydantic AI | LangGraph | smolagents |
|--------|-------------|-----------|------------|
| MCP integration | Native (`MCPToolset`) | `fastmcp.Client` + text parsing | `@tool` wrappers over `fastmcp.Client` |
| Tool discovery | Automatic via MCP protocol | Dynamic at startup (`list_tools`) | Manual wrappers mirroring MCP schema |
| Tool execution | Agent calls MCP directly | TOOL: parsed, dispatched to MCP | smolagents calls wrapper, wrapper calls MCP |
| Async/sync | Async (`agent.run()`) | Sync (`asyncio.run()` per MCP call) | Sync (`asyncio.run()` per MCP call) |
| Tracing | Auto OTEL for agent + tools | Manual `@observe` on dispatch | Auto OTEL spans |

### Running

```bash
# Start infrastructure first
docker compose up -d mcp-server mongodb

# Standard
python labs/lab09_tool_calling_mcp/pydantic_ai_mcp.py
python labs/lab09_tool_calling_mcp/langgraph_mcp.py
python labs/lab09_tool_calling_mcp/smolagents_mcp.py
uv run --locked --extra google-adk python labs/lab09_tool_calling_mcp/adk_mcp.py

# Barebone (self-contained)
python labs/lab09_tool_calling_mcp/pydantic_ai_mcp_barebone.py
python labs/lab09_tool_calling_mcp/langgraph_mcp_barebone.py
python labs/lab09_tool_calling_mcp/smolagents_mcp_barebone.py
uv run --locked --extra google-adk python labs/lab09_tool_calling_mcp/adk_mcp_barebone.py
```

### Tags

`lab-09`, `tool-calling`, `mcp`, `pydantic-ai` / `langgraph` / `smolagents` / `google-adk` (barebone scripts add `barebone` tag)

---

## Lab 10: RAG with Reranking

### Pattern Description

RAG with Reranking extends basic RAG by adding a **retrieve-then-rerank** pipeline. Instead of using the top-3 results from BM25 directly, the system retrieves a broad set of candidates (top-8), scores each one using an LLM cross-encoder reranker, then applies **Reciprocal Rank Fusion (RRF)** to merge the BM25 and rerank orderings. The top-3 after fusion are used for answer generation.

### Use Case

A research assistant answers questions about search ranking, information retrieval, and RAG architecture using an 18-document knowledge base. The reranking pipeline surfaces semantically relevant documents that keyword search alone would rank lower. Key concepts demonstrated:
- BM25 broad retrieval (wider net than standard RAG)
- LLM-as-reranker (zero-shot cross-encoder via prompt)
- Reciprocal Rank Fusion: `RRF(d) = sum(1/(k + rank_i(d)))` where k=60
- Rank shift analysis (how much reranking changes the order)

### Test Data

Data is loaded from `synthetic_data/user_inputs/lab10_rag_rerank.json`:
- **18 documents** (original 15 + search ranking, cross-encoder reranking, IR evaluation)
- **6 queries** of varying difficulty: multi-hop, synthesis, unanswerable

### Architecture

The retrieve-then-rerank pipeline has 4 stages:

1. **Broad Retrieve**: BM25 keyword search returns top-8 candidates (wider net)
2. **LLM Rerank**: Cross-encoder scores each query-document pair (0.0-1.0)
3. **RRF Fusion**: Merge BM25 and rerank orderings via Reciprocal Rank Fusion, select top-3
4. **Generate**: LLM produces answer grounded in top-ranked context with [docXX] citations

![Lab 10 Architecture](images/10-rag-rerank-lab.svg)

### What to Look For in Langfuse

- **Root trace**: `"rag-rerank-agent"` with broad-retrieve, llm-rerank, rank-fusion, and generate child spans
- **Scores**: `rerank-precision` (NUMERIC 0.0-1.0), `mrr` (NUMERIC 0.0-1.0), `answer-grounded` (BOOLEAN), `rank-shift` (NUMERIC), `candidate-count` (NUMERIC)
- **Debugging**: Compare the BM25 ordering vs rerank ordering in the llm-rerank span metadata. If rank-shift is 0, reranking isn't helping. If precision is low, the reranker is surfacing wrong documents.

### Framework Comparison

| Aspect | Pydantic AI | LangGraph | smolagents |
|--------|-------------|-----------|------------|
| Pipeline | Agent + search_and_rerank tool | StateGraph: retrieve → rerank → fusion → generate | Agent + search_and_rerank tool |
| Reranking | Inside tool (traced_llm_call per doc) | Dedicated rerank_node | Inside tool (traced_llm_call per doc) |
| RRF fusion | Inside tool function | Dedicated fusion_node | Inside tool function |
| Tracing | Auto OTEL spans | Manual @observe per node | Auto OTEL spans |

### Running

```bash
# Standard
python labs/lab10_rag_rerank/pydantic_ai_rag_rerank.py
python labs/lab10_rag_rerank/langgraph_rag_rerank.py
python labs/lab10_rag_rerank/smolagents_rag_rerank.py
uv run --locked --extra google-adk python labs/lab10_rag_rerank/adk_rag_rerank.py

# Barebone (self-contained)
python labs/lab10_rag_rerank/pydantic_ai_rag_rerank_barebone.py
python labs/lab10_rag_rerank/langgraph_rag_rerank_barebone.py
python labs/lab10_rag_rerank/smolagents_rag_rerank_barebone.py
uv run --locked --extra google-adk python labs/lab10_rag_rerank/adk_rag_rerank_barebone.py
```

### Tags

`lab-10`, `rag-rerank`, `pydantic-ai` / `langgraph` / `smolagents` / `google-adk` (barebone scripts add `barebone` tag)

---

## Lab 11: GraphRAG

### Pattern Description

GraphRAG extends traditional RAG by building a **knowledge graph** from the document corpus and using **graph traversal** for retrieval instead of (or in addition to) keyword search. The pipeline has two phases: an **offline** phase that extracts entities and relationships from each document to build the graph, and an **online** phase that extracts entities from the query, traverses the graph, and generates an answer from the connected documents.

### Use Case

A research assistant answers multi-hop questions about interconnected topics using an 18-document knowledge base enhanced with knowledge graph, entity extraction, and Graph RAG documents. The graph-based retrieval excels at questions that require connecting information across multiple documents. Key concepts demonstrated:
- LLM-based entity extraction (Person, Technology, Concept, Framework)
- Knowledge graph construction (entities as nodes, relationships as edges)
- Community detection (connected components)
- BFS graph traversal (up to 2 hops from query entities)

### Test Data

Data is loaded from `synthetic_data/user_inputs/lab11_graphrag.json`:
- **18 documents** (original 15 + knowledge graphs, Graph RAG, entity extraction)
- **6 queries** of varying difficulty: multi-hop, graph-traversal, synthesis, unanswerable

### Architecture

The GraphRAG pipeline has two phases:

**Offline (build once):**
1. **Entity Extraction**: LLM extracts entities + relationships from each document
2. **Graph Construction**: Build graph with entities as nodes, relationships as edges, source doc IDs
3. **Community Detection**: Cluster related entities via connected components

**Online (per query):**
1. **Extract Query Entities**: LLM identifies key entities from the user's question
2. **Graph Traverse**: BFS from query entities (2 hops), collect source document IDs
3. **Generate**: LLM produces answer grounded in graph-retrieved context with [docXX] citations

![Lab 11 Architecture](images/11-graphrag-lab.svg)

### What to Look For in Langfuse

- **Root trace**: `"graphrag-agent"` with extract-query-entities, graph-traverse, and generate child spans
- **Build trace**: `"build-knowledge-graph"` — check entity_count, edge_count, community_count in metadata
- **Scores**: `entity-coverage` (NUMERIC 0.0-1.0), `graph-depth` (NUMERIC), `answer-grounded` (BOOLEAN), `doc-count` (NUMERIC)
- **Debugging**: If entity-coverage is low, query entities aren't matching graph entities — check entity resolution. If graph-depth is very high, traversal is too broad — reduce max_hops.

### Framework Comparison

| Aspect | Pydantic AI | LangGraph | smolagents |
|--------|-------------|-----------|------------|
| Graph build | Shared build_knowledge_graph() | Dedicated @observe build node | Shared build_knowledge_graph() |
| Query entities | Agent extracts via tool calls | StateGraph: extract_entities node | Agent extracts via tool calls |
| Graph traversal | query_knowledge_graph tool | graph_traverse node (BFS) | query_knowledge_graph tool |
| Communities | list_graph_communities tool | Computed at build time | list_graph_communities tool |
| Tracing | Auto OTEL spans | Manual @observe per node | Auto OTEL spans |

### Running

```bash
# Standard
python labs/lab11_graphrag/pydantic_ai_graphrag.py
python labs/lab11_graphrag/langgraph_graphrag.py
python labs/lab11_graphrag/smolagents_graphrag.py
uv run --locked --extra google-adk python labs/lab11_graphrag/adk_graphrag.py

# Barebone (self-contained)
python labs/lab11_graphrag/pydantic_ai_graphrag_barebone.py
python labs/lab11_graphrag/langgraph_graphrag_barebone.py
python labs/lab11_graphrag/smolagents_graphrag_barebone.py
uv run --locked --extra google-adk python labs/lab11_graphrag/adk_graphrag_barebone.py
```

### Tags

`lab-11`, `graphrag`, `pydantic-ai` / `langgraph` / `smolagents` / `google-adk` (barebone scripts add `barebone` tag)

---

## Lab 12: A2A Agent Communication

### Pattern Description

A2A (Agent-to-Agent) communication implements Google's A2A protocol concepts: Agent Cards for capability discovery, task lifecycle (submitted → working → completed), and artifact-based result passing. A coordinator agent discovers specialist agents via their Agent Cards, routes sub-tasks based on capabilities, and synthesizes specialist outputs into a final answer.

### Use Case

A coordinator routes queries to 3 specialist agents (researcher, coder, analyst) based on their capabilities. Queries may require 1-3 specialists depending on complexity. The coordinator synthesizes specialist artifacts into a coherent response.

### Test Data

Data is loaded from `synthetic_data/user_inputs/lab12_a2a_communication.json`:
- **3 agent definitions** with distinct capabilities
- **8-document knowledge base** covering Python, FastAPI, Docker, REST, LangGraph, Pydantic AI, A2A protocol, multi-agent architectures
- **5 queries** requiring single-agent or multi-agent collaboration

### Architecture

1. **Discover**: Registry exposes Agent Cards describing specialist capabilities
2. **Route**: Coordinator LLM matches query requirements to agent capabilities (JSON routing output)
3. **Execute**: Specialists process A2A tasks with KB context
4. **Synthesize**: Coordinator combines specialist artifacts into final answer

![Lab 12 Architecture](images/12-a2a-communication-lab.svg)

### What to Look For in Langfuse

- **Root trace**: `"a2a-coordinator"` with discover, route, execute, and synthesize spans
- **Scores**: `routing-accuracy`, `task-completion`, `answer-grounded`, `agent-count`
- **Debugging**: Check routing decisions — are the right agents selected? Check specialist spans — is each focused on its sub-task?
- **A2A server traces**: The A2A server (`a2a_server/server.py`) independently traces its own operations to Langfuse with tags `["a2a-server", "<agent-name>"]`. In Langfuse you will see BOTH the lab-side trace AND separate A2A server traces (one per task sent). Server traces contain: `a2a-task` (agent) -> `search-kb` (retriever) -> `call-ollama` (generation). Filter by the `a2a-server` tag in Langfuse to see server-side traces.

![A2A Server Tracing](images/a2a-server-tracing.svg)

### Running

```bash
# Standard
python labs/lab12_a2a_communication/pydantic_ai_a2a.py
python labs/lab12_a2a_communication/langgraph_a2a.py
python labs/lab12_a2a_communication/smolagents_a2a.py
uv run --locked --extra google-adk python labs/lab12_a2a_communication/adk_a2a.py

# Barebone (self-contained)
python labs/lab12_a2a_communication/pydantic_ai_a2a_barebone.py
python labs/lab12_a2a_communication/langgraph_a2a_barebone.py
python labs/lab12_a2a_communication/smolagents_a2a_barebone.py
uv run --locked --extra google-adk python labs/lab12_a2a_communication/adk_a2a_barebone.py
```

### Tags

`lab-12`, `a2a`, `pydantic-ai` / `langgraph` / `smolagents` / `google-adk` (barebone scripts add `barebone` tag)

---

## Lab 13: A2A Orchestrator-Worker

### Pattern Description

The orchestrator-worker pattern dynamically decomposes complex tasks into independent sub-tasks at runtime and dispatches them to specialized worker agents. Unlike pre-defined parallelization, the orchestrator decides the decomposition based on each task's requirements.

### Use Case

An orchestrator handles complex system design tasks (e.g., "Design a production-ready Python API with database, auth, and deployment") by decomposing into sub-tasks (research, design, security, testing, deployment) and dispatching to typed worker agents.

### Test Data

Data is loaded from `synthetic_data/user_inputs/lab13_a2a_orchestrator.json`:
- **6-document knowledge base** covering Python performance, DB design, API security, cloud architecture, testing, CI/CD
- **4 complex tasks** of varying complexity

### Architecture

1. **Decompose**: Orchestrator LLM breaks task into 2-5 typed sub-tasks
2. **Dispatch**: Create A2A worker agents per sub-task type
3. **Execute**: Workers process sub-tasks with KB context
4. **Synthesize**: Orchestrator combines worker outputs into final deliverable

![Lab 13 Architecture](images/13-a2a-orchestrator-lab.svg)

### What to Look For in Langfuse

- **A2A server traces**: The A2A server (`a2a_server/server.py`) independently traces its own operations to Langfuse with tags `["a2a-server", "<agent-name>"]`. In Langfuse you will see BOTH the lab-side trace AND separate A2A server traces (one per task sent). Server traces contain: `a2a-task` (agent) -> `search-kb` (retriever) -> `call-ollama` (generation). Filter by the `a2a-server` tag in Langfuse to see server-side traces.

![A2A Server Tracing](images/a2a-server-tracing.svg)

### Running

```bash
# Standard
python labs/lab13_a2a_orchestrator/pydantic_ai_a2a_orchestrator.py
python labs/lab13_a2a_orchestrator/langgraph_a2a_orchestrator.py
python labs/lab13_a2a_orchestrator/smolagents_a2a_orchestrator.py
uv run --locked --extra google-adk python labs/lab13_a2a_orchestrator/adk_a2a_orchestrator.py

# Barebone (self-contained)
python labs/lab13_a2a_orchestrator/pydantic_ai_a2a_orchestrator_barebone.py
python labs/lab13_a2a_orchestrator/langgraph_a2a_orchestrator_barebone.py
python labs/lab13_a2a_orchestrator/smolagents_a2a_orchestrator_barebone.py
uv run --locked --extra google-adk python labs/lab13_a2a_orchestrator/adk_a2a_orchestrator_barebone.py
```

### Tags

`lab-13`, `a2a-orchestrator`, `pydantic-ai` / `langgraph` / `smolagents` / `google-adk` (barebone scripts add `barebone` tag)

---

## Lab 14: A2A Multi-Agent Debate

### Pattern Description

Multi-agent debate assigns distinct perspectives to agents who argue different sides of a topic. A judge agent evaluates all arguments on reasoning quality, evidence, and counterargument acknowledgment, then synthesizes a balanced verdict. This adversarial approach produces more nuanced outputs than single-agent responses.

### Use Case

Debate topics like "Should Python adopt static typing?" or "GraphRAG vs traditional RAG" are argued by 2-3 perspective agents (advocate, critic, pragmatist). A judge scores arguments and produces a balanced synthesis.

### Test Data

Data is loaded from `synthetic_data/user_inputs/lab14_a2a_debate.json`:
- **5 debate topics** with 2-3 perspectives each
- Topics cover Python typing, GraphRAG, microservices, AI autonomy, LLM-as-judge

### Architecture

1. **Propose**: Each perspective agent argues from their assigned viewpoint
2. **Judge**: Judge scores arguments (reasoning, evidence, counterarguments on 0-1 scale)
3. **Synthesize**: Judge produces balanced verdict incorporating best points from all sides

![Lab 14 Architecture](images/14-a2a-debate-lab.svg)

### What to Look For in Langfuse

- **A2A server traces**: The A2A server (`a2a_server/server.py`) independently traces its own operations to Langfuse with tags `["a2a-server", "<agent-name>"]`. In Langfuse you will see BOTH the lab-side trace AND separate A2A server traces (one per task sent). Server traces contain: `a2a-task` (agent) -> `search-kb` (retriever) -> `call-ollama` (generation). Filter by the `a2a-server` tag in Langfuse to see server-side traces.

![A2A Server Tracing](images/a2a-server-tracing.svg)

### Running

```bash
# Standard
python labs/lab14_a2a_debate/pydantic_ai_a2a_debate.py
python labs/lab14_a2a_debate/langgraph_a2a_debate.py
python labs/lab14_a2a_debate/smolagents_a2a_debate.py
uv run --locked --extra google-adk python labs/lab14_a2a_debate/adk_a2a_debate.py

# Barebone (self-contained)
python labs/lab14_a2a_debate/pydantic_ai_a2a_debate_barebone.py
python labs/lab14_a2a_debate/langgraph_a2a_debate_barebone.py
python labs/lab14_a2a_debate/smolagents_a2a_debate_barebone.py
uv run --locked --extra google-adk python labs/lab14_a2a_debate/adk_a2a_debate_barebone.py
```

### Tags

`lab-14`, `a2a-debate`, `pydantic-ai` / `langgraph` / `smolagents` / `google-adk` (barebone scripts add `barebone` tag)

---

## Lab 15 Deep Agent

A harness gives the model a planning tool, working files and a way to delegate. The model decides which ones to use. Use a tool-capable model and the [sample goals](../synthetic_data/user_inputs/lab15_deep_agent.json).

1. Read the leaderboard goal. Write down the database you would choose and one reason.
2. Run the [standard agent](../labs/lab15_deep_agent/deepagents_research.py).

```bash
uv run --locked labs/lab15_deep_agent/deepagents_research.py
```

3. Filter by `lab-15` and open the `deep-agent` trace for the leaderboard. Look for `write_todos`, `research_topic`, a `task` sent to the critic and file operations. Compare the draft provided to the critic with the final recommendation. A missing tool call is a useful observation.
4. Read `file_names` in the run metadata. The requested `final.md` lives in the agent's virtual state when written. Check the terminal's file list. The harness does not export the report into your checkout.
5. Compare `todos_completed` to `todo_count`. The `plan-completion` score counts completed items divided by planned items, or zero for an empty plan. Judge the evidence behind the recommendation separately.
6. Follow the second goal about a Python API. Then compare the self-contained version with `uv run --locked labs/lab15_deep_agent/deepagents_research_barebone.py`. Find the embedded instructions, reference material and critic definition.

## Langfuse Monitoring Patterns

### Cross-Lab Scoring Summary

| Lab | Scores | Type | What They Measure |
|-----|--------|------|-------------------|
| 01 | `pipeline-completeness` | NUMERIC (0.5/1.0) | Did all 3 stages produce valid output? |
| 01 | `classification-valid` | BOOLEAN | Does classification contain both sentiment and urgency? |
| 01 OCR | `field-extraction-accuracy` | NUMERIC | Accuracy of extracted document fields |
| 01 OCR | `doc-type-correct` | BOOLEAN | Was the document type correctly classified? |
| 02 | `routing-accuracy` | BOOLEAN | Did the router pick the correct handler? |
| 02 OCR | `routing-accuracy` | BOOLEAN | Did the router pick the correct document handler? |
| 03 | `analysis-completeness` | NUMERIC (0.5/1.0) | Did all 3 parallel analyses produce output? |
| 03 OCR | `analysis-completeness` | NUMERIC | Did all 3 parallel OCR analyses produce output? |
| 04 | `iteration-{n}-quality` | NUMERIC (0.0-1.0) | Overall quality score at each eval-opt iteration |
| 04 | `final-quality` | NUMERIC (0.0-1.0) | Quality score of the final answer |
| 04 OCR | `iteration-N-quality`, `iteration-N-fields` | NUMERIC | Per-iteration extraction quality and field count |
| 04 OCR | `final-quality` | NUMERIC | Quality score of the final OCR extraction |
| 05 | `tool-usage` | NUMERIC (0.0/1.0) | Did the agent use any tools? |
| 05 | `tool-count` | NUMERIC | Total number of tool calls made |
| 06 | `verification-accuracy` | BOOLEAN | Did the agent reach the correct verdict? |
| 06 | `efficiency` | NUMERIC (0.0-1.0) | Penalizes excessive tool calls |
| 07 | `step-{n}-complete` | NUMERIC (1.0) | Per-step completion tracking |
| 07 | `plan-completion` | NUMERIC (0.0-1.0) | Ratio of completed to planned steps |
| 08 | `retrieval-relevance` | NUMERIC (0.0-1.0) | LLM-judged relevance of retrieved document chunks |
| 08 | `answer-grounded` | BOOLEAN | Does the generated answer cite retrieved documents? |
| 08 | `retrieval-iterations` | NUMERIC | Number of retrieve-evaluate cycles before generation |
| 08 | `chunk-count` | NUMERIC | Number of document chunks used in final context |
| 09 | `tool-count` | NUMERIC | Total number of tool calls made per query |
| 09 | `tool-selection-accuracy` | NUMERIC (0.0-1.0) | Were the expected tools selected for the query? |
| 09 | `answer-quality` | NUMERIC (0.0-1.0) | Quality of the synthesized answer |
| 10 | `rerank-precision` | NUMERIC (0.0-1.0) | Fraction of expected docs in final top-K after reranking |
| 10 | `mrr` | NUMERIC (0.0-1.0) | Mean Reciprocal Rank of first expected doc in fused ranking |
| 10 | `answer-grounded` | BOOLEAN | Does the generated answer contain expected terms? |
| 10 | `rank-shift` | NUMERIC | Avg absolute rank change from BM25 to rerank ordering |
| 10 | `candidate-count` | NUMERIC | Number of BM25 candidates before reranking |
| 11 | `entity-coverage` | NUMERIC (0.0-1.0) | Fraction of expected docs found via graph traversal |
| 11 | `graph-depth` | NUMERIC | Number of entities traversed in knowledge graph |
| 11 | `answer-grounded` | BOOLEAN | Does the generated answer contain expected terms? |
| 11 | `doc-count` | NUMERIC | Number of documents retrieved via graph traversal |
| 12 | `routing-accuracy` | NUMERIC (0.0-1.0) | Were the right specialist agents selected? |
| 12 | `task-completion` | NUMERIC (0.0-1.0) | Fraction of specialist tasks completed |
| 12 | `answer-grounded` | BOOLEAN | Expected terms in synthesized answer |
| 12 | `agent-count` | NUMERIC | Number of specialist agents used |
| 13 | `decomposition-quality` | NUMERIC (0.0-1.0) | Did decomposition cover expected sub-task types? |
| 13 | `worker-completion` | NUMERIC (0.0-1.0) | Fraction of workers that completed |
| 13 | `answer-grounded` | BOOLEAN | Expected terms in final deliverable |
| 13 | `worker-count` | NUMERIC | Number of workers spawned |
| 14 | `debate-coverage` | NUMERIC (0.0-1.0) | Fraction of perspectives that argued |
| 14 | `judge-quality` | NUMERIC (0.0-1.0) | Avg reasoning score across participants |
| 14 | `answer-grounded` | BOOLEAN | Expected terms in judge verdict |
| 14 | `perspective-count` | NUMERIC | Number of perspective agents |
| 15 | `plan-completion` | NUMERIC (0.0–1.0) | Fraction of completed todos, zero for an empty plan |

### Trace Names by Lab

| Lab | Root Trace Name | Key Child Spans |
|-----|----------------|-----------------|
| 01 | `pipeline-chain` | extract, classify, summarize (varies by framework) |
| 02 | `router` | classify-route, handle-{technical/billing/general} |
| 03 | `parallel-analysis` | sentiment, features, recommendations, aggregate |
| 04 | `eval-opt-loop` | generate, evaluate, optimize (may repeat) |
| 05 | `tool-use-agent` | tool calls: calculator, knowledge_lookup, text_analyzer |
| 06 | `react-agent` | think, act (may repeat); search_facts, verify_claim |
| 07 | `planning-agent` | create-plan, execute-step (repeats), summarize-results |
| 08 | `rag-agent` | retrieve, evaluate-relevance, refine-query (optional), generate |
| 09 | `tool-calling-mcp` | execute-tool calls such as list_sensors and get_latest_reading |
| 10 | `rag-rerank-agent` | broad-retrieve, llm-rerank, rank-fusion, generate-answer |
| 11 | `graphrag-agent` | extract-query-entities, graph-traverse, generate-answer |
| 11 | `build-knowledge-graph` | (offline) entity extraction per document |
| 12 | `a2a-coordinator` | discover-agents, route-tasks, execute-tasks (specialist sub-spans), synthesize-answer |
| 13 | `a2a-orchestrator-worker` | decompose, worker-{type} sub-spans, synthesize |
| 14 | `a2a-debate` | propose-{perspective} sub-spans, judge-debate |
| 15 | `deep-agent` | model calls and selected tools, including planning and delegation |

### Observation Types

Labs use specialized Langfuse observation types via the `as_type` parameter on `@observe` decorators. These types enable richer filtering and visualization in the Langfuse UI -- for example, retriever spans show document counts and generation spans show token usage.

| as_type | Labs | Example decorator |
|---------|------|-------------------|
| `"agent"` | 05-15 | `@observe(name="rag-agent", as_type="agent")` |
| `"tool"` | 05, 09 | `@observe(name="execute-tool", as_type="tool")` |
| `"retriever"` | 08, 10, 11 | `@observe(name="retrieve", as_type="retriever")` |
| `"evaluator"` | 04, 08, 10, 14 | `@observe(name="evaluate", as_type="evaluator")` |
| `"chain"` | 01-04 | `@observe(name="pipeline-chain", as_type="chain")` |
| `"generation"` | all | `@observe(as_type="generation")` via `traced_llm_call()` |

![Observation Types](images/langfuse-observation-types.svg)

### Tips for Comparing Frameworks

1. **Filter by tag** -- Every trace is tagged with the framework name. In Langfuse Tracing, filter by `pydantic-ai`, `langgraph`, or `smolagents` to see only one framework's traces.

2. **Filter by lab** -- Each lab uses a tag like `lab-01`, `lab-02`, etc. Combine with a framework tag for precise filtering (e.g., `lab-03` + `langgraph`).

3. **Compare latency** -- Which framework adds the least overhead? Pydantic AI and smolagents have thinner wrappers; LangGraph's graph compilation adds a small cost but provides structural benefits.

4. **Compare trace depth** -- Which creates the most useful trace trees? LangGraph tends to produce the deepest traces because each graph node is explicitly traced. Pydantic AI and smolagents can add framework-level spans with their respective instrumentation.

5. **Compare token usage** -- smolagents' agent needs extra tokens for its reasoning about which tools to call. LangGraph's manual tool dispatch avoids this overhead. Pydantic AI uses native function calling which is token-efficient.

6. **Look at scores over time** -- Use Langfuse's score dashboards to see trends. Do routing accuracy or quality scores vary by framework or by model?

### Common Metadata Fields

All lab traces include these metadata fields:
- `pattern` -- the architecture pattern name (e.g., `"pipeline-chain"`, `"router"`)
- `framework` -- which framework produced this trace (e.g., `"pydantic-ai"`, `"langgraph"`, `"smolagents"`)

Additional metadata varies by lab (timing, iteration counts, tool lists, etc.) and is documented in each lab section above.

### Shared Module Reference

All standard lab scripts import from `labs/_lab_common.py`, which provides (barebone scripts inline all of this instead):

| Export | Purpose |
|--------|---------|
| `langfuse` | Pre-initialized Langfuse client |
| `observe` | Decorator for creating Langfuse spans |
| `propagate_attributes` | Context manager for setting tags and metadata on traces |
| `get_pydantic_model()` | Returns a Pydantic AI model configured for the active provider |
| `pydantic_model_settings()` | Returns `ModelSettings` with sensible defaults (max_tokens=2048, temperature=0.7) |
| `get_smolagents_model()` | Returns a smolagents model configured for the active provider |
| `call_llm()` | Raw LLM call returning (content, usage) tuple |
| `traced_llm_call()` | Langfuse-traced LLM call with input/output/model/usage logging |
| `score_trace()` | Attach a score to the current Langfuse trace |
| `print_header()` / `print_result()` / `print_footer()` | Console output formatting utilities |
| `Timer` | Context-manager timer for measuring stage latency |

---

## Framework Deep-Dive Guides

For comprehensive coverage of each framework's API, Langfuse configuration, and patterns beyond the labs:

- **[Pydantic AI Guide](guide-pydantic-ai.md)** — Agents, tools, structured output, async parallelism, and OTEL-native Langfuse integration
- **[LangGraph Guide](guide-langgraph.md)** — StateGraph, conditional edges, cyclic loops, fan-out, and manual Langfuse tracing via `@observe` + `traced_llm_call`
- **[smolagents Guide](guide-smolagents.md)** — ToolCallingAgent, `@tool` docstring requirements, memory/step inspection, and OTEL-native Langfuse integration
- **[Google ADK Guide](guide-adk.md)** — LlmAgent + LiteLlm + InMemoryRunner, multi-provider routing, multimodal `Content`/`Part`/`Blob`, and `@observe`-wrapped Langfuse integration

### Presentations

Visual slide decks covering architecture patterns, framework deep dives, and Langfuse evaluation (generated via scripts in `pptx_scripts/`):

- **`langfuse-frameworks-intro.pptx`** (45 slides) — Deep dive into Pydantic AI, LangGraph, and smolagents: classes, decorators, types, providers, architecture patterns, plus Langfuse as an evaluation framework (scores, datasets, LLM-as-Judge, prompt management, cost tracking)
- **`langfuse-architectures-theory.pptx`** (37 slides) — 15 agentic architecture patterns with full-slide diagrams, strengths/weaknesses, and a decision guide
- **`langfuse-guide-pydantic-ai.pptx`** (19 slides) — Pydantic AI complete guide: quick-start, core classes, decorators, Langfuse integration, common pitfalls, debugging
- **`langfuse-guide-langgraph.pptx`** (17 slides) — LangGraph complete guide: quick-start, state management, edge types, graph patterns, pitfalls, debugging
- **`langfuse-guide-smolagents.pptx`** (15 slides) — smolagents complete guide: quick-start, @tool deep dive, ReAct loop, memory inspection, pitfalls, debugging
- **`langfuse-lab01-pipeline_chain.pptx`** through **`langfuse-lab11-graphrag.pptx`** (11 slides each) — Per-lab presentations: architecture pattern, Langfuse observability, framework comparison, production issues, Langfuse UI walkthrough (where to click, what to check), debugging checklist
- **`langfuse-ocr-multimodal.pptx`** (8 slides) — OCR & multimodal document processing: vision-based extraction, 4 OCR labs, synthetic data generation, Langfuse observability for document pipelines
- **`langfuse-labs-workshop.pptx`** — Labs overview with the 11 patterns × 3 frameworks matrix
- **`langfuse-hello-world-workshop.pptx`** — Introductory workshop on LLM observability fundamentals
