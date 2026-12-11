# Langflow Labs Guide

Visual no-code/low-code implementations of all 14 agentic architecture patterns using Langflow, with Langfuse observability. Each lab is a ready-to-run Langflow flow that mirrors the corresponding Python lab.

## Overview

[Langflow](https://www.langflow.org/) is a visual AI workflow builder that lets you design, prototype, and deploy LLM pipelines by dragging and connecting components on a canvas. These labs recreate all 14 agentic architecture patterns as Langflow flows, wired to the same self-hosted Langfuse instance used by the Python labs.

All 14 flows live in the **"Agentic Architecture Labs"** folder in Langflow and share a common setup: `ChatInput` for user queries, `Agent` components for LLM reasoning, `PythonCodeStructuredTool` for custom tools, and `ChatOutput` for results. Flow execution traces appear automatically in Langfuse.

### Why Langflow?

| Aspect | Python Labs | Langflow Labs |
|--------|-------------|---------------|
| Interface | Code (scripts) | Visual canvas (drag-and-drop) |
| Architecture visibility | Read code / trace in Langfuse | See graph topology directly |
| Iteration speed | Edit code, re-run | Modify nodes, click Play |
| Tool customization | Python functions | Python code in tool nodes |
| Model selection | `.env` + `_lab_common.py` | Per-node dropdown |
| Langfuse integration | SDK decorators (`@observe`) | Automatic via env vars |

### Stack Architecture

```
Browser (localhost:7860)
   |
Langflow (Docker)
   |--- PostgreSQL (langflow DB) -- stores flows, users, settings
   |--- Ollama (http://ollama:11434) -- local LLM inference
   |--- Langfuse (http://langfuse-web:3000) -- trace export
```

## Prerequisites

- Docker stack running (`docker compose up -d`)
- At least one Ollama model pulled (e.g., `gemma4:e2b`)
- Langfuse accessible at http://localhost:3000
- Langflow accessible at http://localhost:7860

## Setup

### 1. Start the Stack

```bash
docker compose up -d
```

This starts Langflow alongside Langfuse, Ollama, PostgreSQL, and all other services.

### 2. Create the Lab Flows

```bash
uv run python scripts/create_langflow_labs.py
```

This script connects to the running Langflow instance, fetches component definitions, builds all 14 lab flows programmatically, and uploads them to an **"Agentic Architecture Labs"** folder.

### 3. Configure the Global Ollama URL

Langflow needs to know where Ollama is. Go to **Settings** (gear icon, bottom-left) > **Global Variables** > **Add New**:

| Variable Name | Value |
|---------------|-------|
| `OLLAMA_BASE_URL` | `http://ollama:11434` |

### 4. Select a Model in Each Agent Node

Open any lab flow, click on an **Agent** node, and select your Ollama model from the **Language Model** dropdown (e.g., `gemma4:e2b`). This must be done once per Agent node per flow.

> **Tip:** Configure Lab 01 first (3 Agent nodes) to verify everything works, then proceed to other labs.

## Running a Lab

1. Open the flow from the **Agentic Architecture Labs** folder
2. Ensure all Agent nodes have a model selected
3. Type your input in the **Playground** (chat panel on the right)
4. Click **Send** or press Enter
5. View traces in Langfuse at http://localhost:3000

## Lab Overview

| Lab | Flow Name | Pattern | Nodes | Architecture |
|-----|-----------|---------|-------|--------------|
| 01 | Pipeline Chain | Sequential chain | 5 | ChatInput > Extract > Classify > Summarize > ChatOutput |
| 02 | Router | Conditional routing | 8 | ChatInput > Router > ConditionalRouter > Tech/Billing/General > ChatOutput |
| 03 | Parallelization | Fan-out / fan-in | 8 | ChatInput > 3x Analyzer > Combine > Aggregate > ChatOutput |
| 04 | Evaluator-Optimizer | Iterative refinement | 6 | ChatInput > Generate > Evaluate > Optimize > Re-evaluate > ChatOutput |
| 05 | Tool Use | Agent + tools | 5 | ChatInput > Agent(calc, KB, text) > ChatOutput |
| 06 | ReAct Agent | Reason-Act loop | 5 | ChatInput > Agent(search, verify) > ChatOutput |
| 07 | Planning Agent | Plan then execute | 6 | ChatInput > Planner > Executor(research, compare) > ChatOutput |
| 08 | RAG | Retrieval + generation | 4 | ChatInput > Agent(search_docs) > ChatOutput |
| 09 | Tool Calling (MCP) | Multi-tool agent | 8 | ChatInput > Agent(6 tools) > ChatOutput |
| 10 | RAG + Rerank | Retrieve-rerank-generate | 4 | ChatInput > Agent(search_and_rerank) > ChatOutput |
| 11 | GraphRAG | Graph traversal | 5 | ChatInput > Agent(graph_query, communities) > ChatOutput |
| 12 | A2A Communication | Multi-agent routing | 6 | ChatInput > Coordinator(discover, route, synthesize) > ChatOutput |
| 13 | A2A Orchestrator | Task decomposition | 6 | ChatInput > Orchestrator(decompose, execute, search) > ChatOutput |
| 14 | A2A Debate | Adversarial collaboration | 5 | ChatInput > Coordinator(argue, judge) > ChatOutput |

---

## Lab 01 — Pipeline Chain

### Pattern

Three-stage sequential pipeline where each Agent processes the previous stage's output:

1. **Extract Issues** — Parse customer feedback for key problems
2. **Classify** — Determine sentiment (positive/negative/neutral) and urgency (high/medium/low)
3. **Summarize** — Generate action recommendations

### Langflow Architecture

```
ChatInput --> [1. Extract Issues] --> [2. Classify] --> [3. Summarize] --> ChatOutput
```

Each box is an **Agent** node with a system prompt. The output of each Agent feeds into the next Agent's input.

### Sample Input

> "The app crashes every time I try to upload a file larger than 10MB. Also, the search function returns irrelevant results. However, I love the new dashboard design."

### What to Look For in Langfuse

- Three sequential spans (one per Agent)
- Each span shows the system prompt + input/output
- Total pipeline latency = sum of all three stages

---

## Lab 02 — Router

### Pattern

Classify queries into categories, then route to specialized handlers:

1. **Router Agent** — Classifies into: `technical`, `billing`, or `general`
2. **ConditionalRouter** — Checks the classification string
3. **Handler Agents** — Specialized response for each category

### Langflow Architecture

```
ChatInput --> [Router] --> [Is Technical?]
                              |-- true --> [Technical Handler] --> ChatOutput
                              |-- false --> [Is Billing?]
                                              |-- true --> [Billing Handler] --> ChatOutput
                                              |-- false --> [General Handler] --> ChatOutput
```

### Sample Input

> "My API key returns a 401 error when I try to authenticate"

### What to Look For in Langfuse

- Router Agent's classification output (single word: technical/billing/general)
- Which handler was activated (only one should fire)
- The ConditionalRouter's routing decision

---

## Lab 03 — Parallelization

### Pattern

Fan-out to three independent analyzers, then combine and aggregate:

1. **Sentiment Analyzer** — Positive/negative/mixed with confidence
2. **Feature Extractor** — Positive and negative features
3. **Recommendation Generator** — Improvement suggestions
4. **Aggregator** — Structured summary of all three

### Langflow Architecture

```
            +--> [Sentiment]  --+
            |                   |
ChatInput --+--> [Features]  ---+--> [Combine] --> [Combine] --> [Aggregator] --> ChatOutput
            |                   |                      ^
            +--> [Recommend] ---+                      |
                                                       +--- (second combine)
```

### Sample Input

> "The laptop has excellent battery life and a stunning display, but the keyboard feels cheap and the trackpad is too small."

### What to Look For in Langfuse

- Three parallel spans (sentiment, features, recommendations)
- Whether they executed concurrently or sequentially (check timestamps)
- Aggregator span combining all three outputs

---

## Lab 04 — Evaluator-Optimizer

### Pattern

Generate an answer, evaluate its quality, optimize based on feedback, then re-evaluate:

1. **Generator** — Initial technical answer
2. **Evaluator (Round 1)** — Score accuracy, completeness, clarity (0.0-1.0)
3. **Optimizer** — Rewrite incorporating feedback
4. **Evaluator (Round 2)** — Re-score the improved answer

### Langflow Architecture

```
ChatInput --> [Generator] --> [Evaluator R1] --> [Optimizer] --> [Evaluator R2] --> ChatOutput
```

### Sample Input

> "Explain the differences between REST and GraphQL APIs"

### What to Look For in Langfuse

- Quality scores in Round 1 vs Round 2 (should improve)
- Evaluator feedback specificity
- How the Optimizer addressed the feedback

---

## Lab 05 — Tool Use

### Pattern

Agent autonomously selects from available tools to answer queries.

### Tools

| Tool | Description |
|------|-------------|
| Calculator | Evaluate math expressions |
| knowledge_lookup | Facts about python, rust, docker, kubernetes, langfuse, etc. |
| text_analyzer | Count words, chars, sentences, or extract keywords |

### Sample Input

> "How many words are in 'Langfuse is an open-source LLM observability platform'? Also, what year was Python created?"

### What to Look For in Langfuse

- Which tools the Agent chose to call
- Tool call arguments and return values
- Whether the Agent synthesized tool outputs correctly

---

## Lab 06 — ReAct Agent

### Pattern

Reasoning + Acting loop for fact-checking: search for evidence, verify claims, provide verdict.

### Tools

| Tool | Description |
|------|-------------|
| search_facts | Search fact database for matching entries |
| verify_claim | Check a claim against provided evidence |

### Sample Input

> "Python was created by Guido van Rossum in 1991"

---

## Lab 07 — Planning Agent

### Pattern

Two-phase approach: a Planner Agent generates a step-by-step research plan, then an Executor Agent carries it out using tools.

### Tools

| Tool | Description |
|------|-------------|
| research_topic | Look up technology information (PostgreSQL, MongoDB, Redis, etc.) |
| compare_items | Compare two technologies on a specific dimension |

### Sample Input

> "Compare PostgreSQL, MongoDB, and Redis for a real-time analytics application"

---

## Lab 08 — RAG

### Pattern

Retrieval-Augmented Generation: Agent searches a 15-document knowledge base, evaluates relevance, and generates grounded answers with citations.

### Tools

| Tool | Description |
|------|-------------|
| search_documents | BM25 keyword search over 15 documents, returns top 3 |

### Sample Input

> "Who created Python and what are type hints?"

---

## Lab 09 — Tool Calling (MCP)

### Pattern

Agent with 6 tools spanning multiple domains, demonstrating multi-tool orchestration.

### Tools

| Tool | Description |
|------|-------------|
| Calculator | Math expressions |
| knowledge_lookup | Topic facts (8 topics) |
| text_analyzer | Text metrics |
| convert_units | USD/EUR, km/miles, kg/lbs, C/F |
| format_data | JSON, CSV, markdown formatting |
| get_current_date | Current date/time |

### Sample Input

> "Convert 100 USD to EUR, then format the result as a markdown table"

---

## Lab 10 — RAG with Reranking

### Pattern

Two-stage retrieve-then-rerank: BM25 broad retrieval, then relevance-based reranking before answer generation.

### Tools

| Tool | Description |
|------|-------------|
| search_and_rerank | BM25 retrieval (top 8) + reranking, returns top 3 |

### Sample Input

> "Explain how BM25 and cross-encoder reranking work together in a RAG pipeline"

---

## Lab 11 — GraphRAG

### Pattern

Knowledge graph traversal for multi-hop retrieval. Entities and relationships connect documents across topics.

### Tools

| Tool | Description |
|------|-------------|
| query_knowledge_graph | Traverse graph from an entity (2 hops), return connected docs |
| list_graph_communities | List topic clusters in the graph |

### Sample Input

> "How does Python relate to Pydantic and FastAPI?"

---

## Lab 12 — A2A Communication

### Pattern

Coordinator discovers specialist agents (researcher, coder, analyst), routes sub-tasks, and synthesizes results.

### Tools

| Tool | Description |
|------|-------------|
| discover_agents | List available specialists with capabilities |
| route_to_specialist | Send sub-task to a named specialist |
| synthesize_results | Combine specialist outputs |

### Sample Input

> "Research FastAPI's async capabilities and write a simple endpoint example"

---

## Lab 13 — A2A Orchestrator-Worker

### Pattern

Orchestrator decomposes complex tasks into typed sub-tasks, dispatches to workers (research/design/security/testing/deployment), and synthesizes results.

### Tools

| Tool | Description |
|------|-------------|
| decompose_task | Break task into sub-tasks with worker types |
| execute_subtask | Run a sub-task with a typed worker |
| search_knowledge | Query knowledge base for context |

### Sample Input

> "Design a production-ready Python API with authentication, testing, and deployment"

---

## Lab 14 — A2A Debate

### Pattern

Multiple perspectives argue their positions on a topic, then a judge evaluates all arguments and picks a winner.

### Tools

| Tool | Description |
|------|-------------|
| submit_argument | Generate an argument from a perspective (advocate, critic, pragmatist) |
| judge_arguments | Evaluate all arguments, score reasoning/evidence, declare winner |

### Sample Input

> "Should Python adopt static typing as the default? Perspectives: advocate, critic, pragmatist"

---

## Langfuse Integration

### How Traces Work

Langflow automatically sends execution traces to Langfuse when these environment variables are set in the Langflow container:

| Variable | Value | Purpose |
|----------|-------|---------|
| `LANGFUSE_PUBLIC_KEY` | `pk-lf-hello-world` | Project authentication |
| `LANGFUSE_SECRET_KEY` | `sk-lf-hello-world` | Project authentication |
| `LANGFUSE_BASE_URL` | `http://langfuse-web:3000` | Langfuse server URL |

These are pre-configured in `docker-compose.yml`.

### What Appears in Langfuse

Each flow execution creates a trace containing:
- **Root span** — The full flow execution
- **Child spans** — One per component execution (Agent calls, tool calls, etc.)
- **Input/Output** — The data flowing through each component
- **Latency** — Time spent in each component
- **Model information** — Which LLM was called, token counts

### Filtering Langflow Traces

In the Langfuse UI (http://localhost:3000), Langflow traces appear alongside traces from the Python labs. You can distinguish them by:
- **Source** — Langflow traces come from the Langflow integration
- **Trace structure** — Langflow traces follow the visual flow topology

## Comparing Langflow vs Python Labs

| Dimension | What to Compare |
|-----------|----------------|
| Trace structure | Langflow auto-traces vs manual `@observe` decorators |
| Latency | Visual overhead vs direct SDK calls |
| Tool calls | Same tools, different invocation paths |
| Output quality | Same prompts should produce similar results |
| Debugging | Langflow canvas + Langfuse traces vs code + Langfuse traces |

## Troubleshooting

### "OLLAMA_BASE_URL variable not found"

Add the variable in Langflow's **Settings > Global Variables**:
- Name: `OLLAMA_BASE_URL`
- Value: `http://ollama:11434`

### Agent node shows no model options

Ensure Ollama is running and has models pulled:
```bash
docker exec ollama ollama list
```

If empty, pull a model:
```bash
docker exec ollama ollama pull gemma4:e2b
```

### Flow connections missing after opening

The `create_langflow_labs.py` script creates flows via the API. If connections are lost, re-run the script:
```bash
uv run python scripts/create_langflow_labs.py
```

### Traces not appearing in Langfuse

Check that the Langflow container has the correct environment variables:
```bash
docker exec langflow env | grep LANGFUSE
```

### Database error on first start

If the `langflow` PostgreSQL database doesn't exist (existing volume from before Langflow was added):
```bash
docker exec postgres psql -U postgres -c "CREATE DATABASE langflow;"
docker restart langflow
```

## Presentations

- **langfuse-guide-langflow.pptx** — Langflow visual guide: setup, architecture, lab walkthrough, Langfuse integration
