# n8n Framework Guide

## Overview

[n8n](https://n8n.io/) is a visual workflow automation platform with powerful built-in AI agent capabilities. It provides a no-code/low-code interface for building agentic LLM workflows using drag-and-drop nodes, built on LangChain under the hood.

Key reasons it was added to this project:

- **Visual workflow builder** -- Design agentic architectures as connected node graphs instead of writing code. Each lab pattern (pipeline, router, RAG, etc.) becomes a visible, editable workflow.
- **70+ AI nodes** -- Built-in support for AI Agents (Tools, ReAct, Plan-and-Execute), LLM Chains, Vector Stores, Memory, Tools, Embeddings, and Output Parsers.
- **Native Ollama support** -- First-class Ollama Chat Model sub-node connects directly to the local Ollama instance.
- **Langfuse integration** -- Prompt Management via the official `@langfuse/n8n-nodes-langfuse` community node, plus full tracing/scoring via HTTP Request nodes to the Langfuse Ingestion API.
- **Self-hosted** -- Runs entirely locally alongside the existing Docker stack. No cloud accounts required.

This guide covers Docker setup, Langfuse integration methods, workflow patterns, and migration of all 14 labs to n8n.

---

## Architecture

```
                    +-------------------+
                    |   n8n (5678)      |
                    |   Workflow Editor |
                    |   + AI Agents     |
                    +--------+----------+
                             |
              +--------------+--------------+
              |              |              |
    +---------v---+  +-------v-------+  +---v-----------+
    | Ollama      |  | Langfuse      |  | Langfuse      |
    | (11434)     |  | Prompt Mgmt   |  | Ingestion API |
    | LLM Engine  |  | (community    |  | (HTTP Request |
    |             |  |  node)        |  |  nodes)       |
    +-------------+  +---------------+  +---------------+
                                              |
                                     +--------v--------+
                                     | Langfuse Web    |
                                     | (3000)          |
                                     | Dashboard       |
                                     +-----------------+
```

All services communicate over Docker's internal network:
- n8n reaches Ollama at `http://ollama:11434`
- n8n reaches Langfuse at `http://langfuse-web:3000`
- You access n8n's editor at `http://localhost:5678`

---

## Installation & Setup

### 1. Docker Compose

n8n is already included in this project's `docker-compose.yml`. It shares the existing PostgreSQL container (with a separate `n8n` database created automatically by `init-n8n-db.sh`).

```bash
docker compose up -d
```

After startup:
- **n8n Editor**: http://localhost:5678 (create an account on first visit)
- **Langfuse Dashboard**: http://localhost:3000
- **Ollama API**: http://localhost:11434

### 2. Configure Ollama Credentials in n8n

1. Open http://localhost:5678
2. Create your n8n account (first-time setup)
3. Go to **Settings > Credentials > Add Credential**
4. Search for **"Ollama"** and create with:
   - **Base URL**: `http://ollama:11434`

### 3. Install the Langfuse Community Node

1. Go to **Settings > Community Nodes**
2. Click **Install a community node**
3. Enter package name: `@langfuse/n8n-nodes-langfuse`
4. Click **Install**
5. Create a **Langfuse API** credential:
   - **Host**: `http://langfuse-web:3000`
   - **Public Key**: `pk-lf-hello-world`
   - **Secret Key**: `sk-lf-hello-world`

### 4. Import Lab Workflows

1. Go to **Workflows** in the n8n sidebar
2. Click **Import from File**
3. Select any workflow from `n8n/workflows/lab*.json`
4. After import, update credential references (n8n strips secrets on export for security)

### 5. Pull an Ollama Model

```bash
docker exec -it ollama ollama pull gemma4:e2b
```

---

## Langfuse Integration Methods

n8n connects to Langfuse through three complementary methods:

### Method 1: Official Community Node (Prompt Management)

The `@langfuse/n8n-nodes-langfuse` package provides a **"Get Prompt"** node that fetches prompts from Langfuse Prompt Management with version/label support.

**What it does**: Fetches prompts by name with optional label (defaults to `"production"`).

**What it does NOT do**: Tracing, scoring, cost tracking, session management.

**Usage in workflows**:
```
[Langfuse: Get Prompt] → prompt text → [AI Agent system message]
```

**Node parameters**:
| Parameter | Required | Description |
|-----------|----------|-------------|
| Prompt Name | Yes | Name of the prompt in Langfuse |
| Label | No | Version label (default: `production`) |

### Method 2: HTTP Request Nodes (Full Tracing + Scoring)

This is the primary integration method for observability. Use n8n's built-in HTTP Request node to call the Langfuse Ingestion API directly.

**Endpoint**: `POST http://langfuse-web:3000/api/public/ingestion`

**Authentication**: Basic Auth with `pk-lf-hello-world:sk-lf-hello-world`

**Supported event types**:

| Event Type | Purpose |
|------------|---------|
| `trace-create` | Top-level transaction (one per workflow execution) |
| `span-create` | Observation/step within a trace |
| `generation-create` | LLM call with model, tokens, cost |
| `score-create` | Evaluation metric (numeric, boolean, categorical) |
| `event-create` | Generic event |

**Example: Create a Trace**

```json
{
  "batch": [
    {
      "type": "trace-create",
      "id": "evt-unique-id",
      "body": {
        "id": "trace-unique-id",
        "name": "n8n-lab-01-pipeline",
        "sessionId": "n8n-session-001",
        "userId": "n8n-user",
        "input": "Customer feedback text...",
        "metadata": {
          "source": "n8n",
          "lab": "01",
          "pattern": "pipeline-chain",
          "workflowId": "workflow-id"
        }
      }
    }
  ]
}
```

**Example: Log a Generation**

```json
{
  "batch": [
    {
      "type": "generation-create",
      "id": "evt-gen-id",
      "body": {
        "traceId": "trace-unique-id",
        "name": "extract-issues",
        "model": "gemma4:e2b",
        "input": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}],
        "output": "LLM response text...",
        "usage": {
          "input": 150,
          "output": 200,
          "total": 350
        },
        "metadata": {"stage": "extract", "framework": "n8n"}
      }
    }
  ]
}
```

**Example: Score a Trace**

```json
{
  "batch": [
    {
      "type": "score-create",
      "id": "evt-score-id",
      "body": {
        "traceId": "trace-unique-id",
        "name": "pipeline-completeness",
        "value": 1.0,
        "dataType": "NUMERIC",
        "comment": "All stages produced output"
      }
    }
  ]
}
```

### Method 3: Community Nodes for Agent Tracing

For automatic agent-level tracing without manual HTTP Request nodes:

| Package | Purpose | Author |
|---------|---------|--------|
| `n8n-nodes-ai-agent-langfuse` | Traces AI Agent runs (tools, reasoning, responses) | Wistron DXLab |
| `n8n-nodes-openai-langfuse` | Traces OpenAI-compatible LLM calls | Wistron DXLab |
| `n8n-nodes-llm-langfuse` | Multi-provider LLM tracing | diwberg |

Install via **Settings > Community Nodes > Install**.

These nodes wrap LLM calls and automatically send traces to Langfuse, including tool calls, reasoning steps, and token usage.

---

## n8n AI Node Types

### Root Nodes (Main Components)

| Node | Description | Use Case |
|------|-------------|----------|
| **AI Agent** | Autonomous agent with tools, memory, and reasoning | Labs 05-14 |
| **Basic LLM Chain** | Single LLM call with system/user messages | Labs 01-04 |
| **Information Extractor** | Structured data extraction | Data parsing |
| **Text Classifier** | Classify text into categories | Lab 02 routing |
| **Summarization Chain** | Summarize long text | Lab 01 stage 3 |
| **Q&A Chain** | Question answering over context | Lab 08 RAG |

### Agent Types (AI Agent Sub-Types)

| Agent Type | Description | Lab |
|------------|-------------|-----|
| **Tools Agent** | Uses tool-calling for structured function invocation | Labs 05, 08-14 |
| **ReAct Agent** | Reasoning + Acting pattern | Lab 06 |
| **Plan and Execute** | Plans before executing | Lab 07 |
| **Conversational Agent** | Chat-based interactions | General |
| **SQL Agent** | Database queries | Specialized |

### Sub-Nodes (Connected to Root Nodes)

| Category | Available Nodes |
|----------|----------------|
| **Language Models** | Ollama, OpenAI, Anthropic, Azure OpenAI, Google Gemini, Groq, Mistral, DeepSeek, AWS Bedrock |
| **Memory** | Window Buffer, PostgreSQL, Redis, MongoDB |
| **Tools** | Custom Code Tool, Calculator, MCP Client, Call n8n Workflow Tool, SearXNG, Wikipedia |
| **Output Parsers** | Auto-fixing, Item List, Structured |
| **Embeddings** | Ollama, OpenAI, Azure OpenAI, Google, Cohere |

### Connection Types

Sub-nodes connect to root nodes via typed connections:

```
ai_languageModel  → Language Model sub-node
ai_tool           → Tool sub-node
ai_memory         → Memory sub-node
ai_outputParser   → Output Parser sub-node
```

---

## Langfuse Tracing Pattern

Every lab workflow follows this standard pattern for Langfuse integration:

```
[Manual Trigger]
       |
[Set Input Data] ─── defines test data + generates trace ID
       |
[Create Langfuse Trace] ─── HTTP Request: trace-create
       |
[Lab-Specific AI Nodes] ─── Agent, Chain, Tools, etc.
       |
[Log Generations] ─── HTTP Request: generation-create (per LLM call)
       |
[Score Trace] ─── HTTP Request: score-create
       |
[Output Results]
```

### Code Node: Generate Trace IDs

Place this at the start of every workflow:

```javascript
// Generate unique IDs for Langfuse tracing
const traceId = crypto.randomUUID();
const timestamp = new Date().toISOString();

return {
  json: {
    traceId: traceId,
    traceEventId: `evt-${crypto.randomUUID()}`,
    timestamp: timestamp,
    // ... input data specific to the lab
  }
};
```

### HTTP Request Node: Langfuse Ingestion

Configure the HTTP Request node:

| Setting | Value |
|---------|-------|
| Method | POST |
| URL | `http://langfuse-web:3000/api/public/ingestion` |
| Authentication | HTTP Basic Auth |
| Username | `pk-lf-hello-world` |
| Password | `sk-lf-hello-world` |
| Body Type | JSON |
| Body | Batch array with trace/generation/score events |

---

## Lab Workflows

All 14 labs have been migrated to n8n workflows. Each workflow is a self-contained JSON file that can be imported into n8n.

### Lab 01: Pipeline Chain

**Pattern**: Sequential 3-stage processing pipeline.

**n8n Implementation**:
```
Manual Trigger → Set Feedback → Create Trace
    → Basic LLM Chain "Extract Issues"
    → Basic LLM Chain "Classify Feedback"
    → Basic LLM Chain "Summarize Actions"
    → Log Generations → Score Trace → Output
```

**Key nodes**:
- 3 Basic LLM Chain nodes, each with its own Ollama Chat Model sub-node
- Output of stage N feeds as input to stage N+1
- System prompts match the Python lab: extract issues → classify sentiment/urgency → action summary

**Langfuse trace structure**:
```
Trace: n8n-lab-01-pipeline
  ├── Generation: extract-issues
  ├── Generation: classify-feedback
  └── Generation: summarize-actions
Scores: pipeline-completeness, classification-valid
```

**Workflow file**: `n8n/workflows/lab01_pipeline_chain.json`

---

### Lab 02: Router

**Pattern**: Classify input → route to specialist handler.

**n8n Implementation**:
```
Manual Trigger → Set Query → Create Trace
    → Basic LLM Chain "Classify Query"
    → Switch Node (technical / billing / general)
    → Handler Chain (per category)
    → Merge → Log to Langfuse → Score → Output
```

**Key nodes**:
- Switch node branches on classification result
- 3 handler Basic LLM Chains with specialized system prompts
- Merge node combines handler outputs

**Langfuse scores**: `routing-accuracy` (BOOLEAN)

**Workflow file**: `n8n/workflows/lab02_router.json`

---

### Lab 03: Parallelization

**Pattern**: Fan-out parallel analysis, then aggregate.

**n8n Implementation**:
```
Manual Trigger → Set Review → Create Trace
    ├── Basic LLM Chain "Sentiment Analysis"
    ├── Basic LLM Chain "Feature Extraction"
    └── Basic LLM Chain "Recommendations"
    → Merge (all 3)
    → Basic LLM Chain "Aggregate Summary"
    → Log to Langfuse → Score → Output
```

**Key nodes**:
- 3 parallel chains triggered from the same Set node
- Merge node (mode: Combine) joins all parallel outputs
- Aggregation chain synthesizes the combined analysis

**Langfuse scores**: `parallel-completeness`

**Workflow file**: `n8n/workflows/lab03_parallelization.json`

---

### Lab 04: Evaluator Optimizer

**Pattern**: Generate → evaluate → refine loop with convergence.

**n8n Implementation**:
```
Manual Trigger → Set Task → Create Trace
    → Loop:
        → Basic LLM Chain "Generate Answer"
        → Basic LLM Chain "Evaluate Quality" (outputs 0-1 score)
        → IF (score < 0.8 AND iteration < 3)
            → Yes: Basic LLM Chain "Optimize" → loop back
            → No: exit loop
    → Log to Langfuse → Score → Output
```

**Key nodes**:
- Loop Over Items or Loop node for iteration control
- IF node checks quality threshold and max iterations
- Code node parses evaluator's numeric score

**Langfuse scores**: `final-quality`, `iterations`

**Workflow file**: `n8n/workflows/lab04_evaluator_optimizer.json`

---

### Lab 05: Tool Use

**Pattern**: AI Agent with 3 callable tools.

**n8n Implementation**:
```
Manual Trigger → Set Query → Create Trace
    → AI Agent (Tools Agent)
        ├── Ollama Chat Model
        ├── Code Tool: calculator
        ├── Code Tool: knowledge_lookup
        └── Code Tool: text_analyzer
    → Log to Langfuse → Score → Output
```

**Key nodes**:
- AI Agent node (type: Tools Agent) with system message
- 3 Code Tool sub-nodes implementing calculator, knowledge lookup, text analysis
- Each tool has a name, description (for the LLM), and JavaScript implementation

**Tool implementations** (in Code Tool nodes):

```javascript
// calculator
const result = eval(query);
return JSON.stringify({ result: result });

// knowledge_lookup
const kb = {
  python: "Python is a high-level programming language...",
  rust: "Rust is a systems programming language...",
  docker: "Docker is a containerization platform...",
  kubernetes: "Kubernetes is a container orchestration system...",
  langfuse: "Langfuse is an open-source LLM observability platform..."
};
return kb[query.toLowerCase()] || "No information found";

// text_analyzer
const words = query.split(' ').length;
return JSON.stringify({ words: words, chars: query.length });
```

**Langfuse scores**: `tool-usage`, `tool-count`

**Workflow file**: `n8n/workflows/lab05_tool_use.json`

---

### Lab 06: ReAct Agent

**Pattern**: Reasoning + Acting loop for claim verification.

**n8n Implementation**:
```
Manual Trigger → Set Claim → Create Trace
    → AI Agent (Tools Agent, ReAct-style)
        ├── Ollama Chat Model
        ├── Code Tool: search_facts
        └── Code Tool: verify_claim
    → Log to Langfuse → Score → Output
```

**Key nodes**:
- AI Agent with system prompt for fact verification
- `search_facts` tool searches an embedded fact database
- `verify_claim` tool cross-references evidence against the claim
- Agent loops until it reaches a verdict (verified/refuted/uncertain)

**Langfuse scores**: `verification-accuracy` (BOOLEAN), `efficiency`

**Workflow file**: `n8n/workflows/lab06_react_agent.json`

---

### Lab 07: Planning Agent

**Pattern**: Decompose task into plan, then execute steps.

**n8n Implementation**:
```
Manual Trigger → Set Task → Create Trace
    → Basic LLM Chain "Create Plan"
    → Code Node (parse plan into steps)
    → Loop Over Items (plan steps)
        → AI Agent (Tools Agent)
            ├── Ollama Chat Model
            ├── Code Tool: research_topic
            ├── Code Tool: compare_items
            └── Code Tool: write_summary
    → Merge Results → Log to Langfuse → Score → Output
```

**Key nodes**:
- Planning chain generates numbered research steps
- Code node parses plan into an array of step objects
- Loop iterates over each step, executing with agent + tools
- Results merged after loop completion

**Langfuse scores**: `plan-quality`, `execution-completeness`

**Workflow file**: `n8n/workflows/lab07_planning_agent.json`

---

### Lab 08: RAG (Retrieval-Augmented Generation)

**Pattern**: Search documents → evaluate relevance → generate grounded answer.

**n8n Implementation**:
```
Manual Trigger → Set Question + Docs → Create Trace
    → AI Agent (Tools Agent)
        ├── Ollama Chat Model
        ├── Code Tool: search_documents (BM25)
        └── Code Tool: evaluate_relevance
    → Log to Langfuse → Score → Output
```

**Key nodes**:
- `search_documents` tool implements BM25 keyword retrieval over an embedded document corpus
- `evaluate_relevance` tool scores document relevance (0-1)
- Agent iterates: search → evaluate → refine query if needed → answer
- System prompt instructs agent to cite document IDs

**Tool: BM25 Search (JavaScript)**:
```javascript
// Simple BM25 keyword matching
const docs = $input.first().json.documents;
const query = $input.first().json.query;
const queryTerms = query.toLowerCase().split(/\s+/);

const scored = docs.map((doc, i) => {
  const text = (doc.title + ' ' + doc.content).toLowerCase();
  let score = 0;
  queryTerms.forEach(term => {
    const matches = (text.match(new RegExp(term, 'g')) || []).length;
    score += Math.min(matches, 3);
  });
  return { id: `DOC-${i+1}`, title: doc.title, content: doc.content, score };
});

return scored.sort((a, b) => b.score - a.score).slice(0, 3);
```

**Langfuse scores**: `retrieval-relevance`, `answer-grounded`, `retrieval-iterations`

**Workflow file**: `n8n/workflows/lab08_rag.json`

---

### Lab 09: Tool Calling (Multi-Tool Agent)

**Pattern**: Agent with 8 diverse tools.

**n8n Implementation**:
```
Manual Trigger → Set Query → Create Trace
    → AI Agent (Tools Agent)
        ├── Ollama Chat Model
        ├── Code Tool: calculate
        ├── Code Tool: lookup_knowledge
        ├── Code Tool: analyze_text
        ├── Code Tool: convert_units
        ├── Code Tool: get_current_date
        ├── Code Tool: format_data
        ├── Code Tool: generate_summary
        └── Code Tool: reverse_text
    → Log to Langfuse → Score → Output
```

**Key nodes**:
- 8 Code Tool sub-nodes, each with clear description for the LLM
- Tools cover math, knowledge lookup, text analysis, unit conversion, date, formatting, summarization, text reversal
- Agent selects the right combination of tools based on the query

**Langfuse scores**: `tool-count`, `tool-selection-accuracy`, `answer-quality`

**Workflow file**: `n8n/workflows/lab09_tool_calling_mcp.json`

---

### Lab 10: RAG with Reranking

**Pattern**: Two-stage retrieve then rerank.

**n8n Implementation**:
```
Manual Trigger → Set Question + Docs → Create Trace
    → Code Node: BM25 Retrieval (top-8)
    → Basic LLM Chain "Rerank Documents"
    → Code Node: Reciprocal Rank Fusion (RRF)
    → AI Agent (answer from top reranked docs)
    → Log to Langfuse → Score → Output
```

**Key nodes**:
- Initial BM25 retrieval returns 8 candidates
- LLM Chain scores each document's relevance (cross-encoder style)
- RRF Code node combines BM25 and LLM scores using reciprocal rank fusion
- Final Agent generates answer from top-3 reranked documents

**Langfuse scores**: `rerank-precision`, `answer-grounded`

**Workflow file**: `n8n/workflows/lab10_rag_rerank.json`

---

### Lab 11: GraphRAG

**Pattern**: Knowledge graph-based retrieval.

**n8n Implementation**:
```
Manual Trigger → Set Question + Graph → Create Trace
    → AI Agent (Tools Agent)
        ├── Ollama Chat Model
        ├── Code Tool: query_knowledge_graph
        └── Code Tool: list_graph_communities
    → Log to Langfuse → Score → Output
```

**Key nodes**:
- `query_knowledge_graph` tool performs entity lookup + graph traversal (up to 2 hops)
- `list_graph_communities` returns community summaries
- Knowledge graph data (entities, edges, communities) embedded in the Set node
- Agent reasons over graph structure for multi-hop queries

**Langfuse scores**: `entity-coverage`, `graph-depth`, `answer-grounded`

**Workflow file**: `n8n/workflows/lab11_graphrag.json`

---

### Lab 12: A2A Communication

**Pattern**: Coordinator routes subtasks to specialist agents.

**n8n Implementation**:
```
Manual Trigger → Set Question → Create Trace
    → AI Agent "Coordinator"
        ├── Ollama Chat Model
        ├── Code Tool: discover_agents
        ├── Code Tool: route_to_specialist
        └── Code Tool: synthesize_results
    → Log to Langfuse → Score → Output
```

**Key nodes**:
- `discover_agents` returns available specialists (security, performance, architecture)
- `route_to_specialist` internally calls Ollama API to simulate specialist agent response
- `synthesize_results` combines all specialist responses into final answer
- Coordinator orchestrates the full A2A communication flow

**Specialist simulation** (in `route_to_specialist` Code Tool):
```javascript
// Call Ollama API directly to simulate specialist agent
const response = await fetch('http://ollama:11434/v1/chat/completions', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    model: 'gemma4:e2b',
    messages: [
      { role: 'system', content: `You are a ${specialistName} specialist.` },
      { role: 'user', content: subtask }
    ],
    max_tokens: 1024
  })
});
const data = await response.json();
return data.choices[0].message.content;
```

**Langfuse scores**: `routing-accuracy`, `task-completion`, `agent-count`

**Workflow file**: `n8n/workflows/lab12_a2a_communication.json`

---

### Lab 13: A2A Orchestrator

**Pattern**: Orchestrator decomposes task and distributes to workers.

**n8n Implementation**:
```
Manual Trigger → Set Task → Create Trace
    → AI Agent "Orchestrator"
        ├── Ollama Chat Model
        ├── Code Tool: decompose_task
        ├── Code Tool: execute_subtask
        └── Code Tool: search_knowledge
    → Log to Langfuse → Score → Output
```

**Key nodes**:
- `decompose_task` breaks a complex task into 2-5 subtasks
- `execute_subtask` routes each subtask to a worker (Ollama API call)
- `search_knowledge` provides KB lookup for workers
- Orchestrator combines worker results into coherent output

**Langfuse scores**: `decomposition-quality`, `worker-completion`, `worker-count`

**Workflow file**: `n8n/workflows/lab13_a2a_orchestrator.json`

---

### Lab 14: A2A Debate

**Pattern**: Multi-perspective debate with judge.

**n8n Implementation**:
```
Manual Trigger → Set Topic → Create Trace
    → AI Agent "Moderator"
        ├── Ollama Chat Model
        ├── Code Tool: submit_argument
        └── Code Tool: judge_arguments
    → Log to Langfuse → Score → Output
```

**Key nodes**:
- `submit_argument` generates an argument from a given perspective (pro, con, neutral) via Ollama API
- `judge_arguments` evaluates all arguments and produces a reasoned verdict
- Moderator coordinates the debate: calls for arguments, then judges

**Langfuse scores**: `debate-coverage`, `judge-quality`, `perspective-count`

**Workflow file**: `n8n/workflows/lab14_a2a_debate.json`

---

## Workflow JSON Format

n8n workflows are exported as JSON files with this structure:

```json
{
  "name": "Lab 01 - Pipeline Chain",
  "nodes": [
    {
      "id": "unique-uuid",
      "name": "Node Display Name",
      "type": "n8n-nodes-base.httpRequest",
      "typeVersion": 4.2,
      "position": [250, 300],
      "parameters": { ... },
      "credentials": { ... }
    }
  ],
  "connections": {
    "Source Node Name": {
      "main": [
        [{ "node": "Target Node Name", "type": "main", "index": 0 }]
      ]
    }
  },
  "active": false,
  "settings": { "executionOrder": "v1" }
}
```

**Important**: Credentials are referenced by name only -- secrets are never stored in exported workflow JSON. After importing, you must re-assign credentials in the n8n editor.

---

## Credential Setup

### Ollama Credentials

| Field | Value |
|-------|-------|
| Base URL | `http://ollama:11434` |

### Langfuse API Credentials (for community node)

| Field | Value |
|-------|-------|
| Host | `http://langfuse-web:3000` |
| Public Key | `pk-lf-hello-world` |
| Secret Key | `sk-lf-hello-world` |

### HTTP Basic Auth (for Ingestion API)

| Field | Value |
|-------|-------|
| Username | `pk-lf-hello-world` |
| Password | `sk-lf-hello-world` |

---

## Environment Variables

These environment variables are set in `docker-compose.yml` for the n8n container:

| Variable | Value | Purpose |
|----------|-------|---------|
| `N8N_HOST` | `localhost` | Hostname |
| `N8N_PORT` | `5678` | Editor port |
| `N8N_EDITOR_BASE_URL` | `http://localhost:5678` | Editor URL |
| `DB_TYPE` | `postgresdb` | Use PostgreSQL backend |
| `DB_POSTGRESDB_HOST` | `postgres` | Shared PostgreSQL container |
| `DB_POSTGRESDB_DATABASE` | `n8n` | Separate database for n8n |
| `N8N_COMMUNITY_PACKAGES_ENABLED` | `true` | Enable community nodes |
| `N8N_COMMUNITY_PACKAGES_ALLOW_TOOL_USAGE` | `true` | Allow community nodes as AI tools |
| `NODE_FUNCTION_ALLOW_EXTERNAL` | `*` | Allow external npm in Code nodes |
| `NODE_FUNCTION_ALLOW_BUILTIN` | `*` | Allow built-in Node.js modules |

---

## Comparison with Code-Based Frameworks

| Feature | n8n | Pydantic AI | LangGraph | smolagents |
|---------|-----|-------------|-----------|------------|
| **Interface** | Visual (drag-and-drop) | Code (Python) | Code (Python) | Code (Python) |
| **Agent loop** | Built-in nodes | `run_sync()` | StateGraph | `ToolCallingAgent` |
| **Tool definition** | Code Tool nodes (JS) | `@tool_plain` (Python) | Functions | `@tool` (Python) |
| **Langfuse tracing** | HTTP Request nodes | OTEL auto-trace | Manual `@observe` | OTEL auto-trace |
| **Memory** | Sub-node (Window Buffer, DB) | Manual state | StateGraph state | Built-in |
| **Parallel execution** | Multiple output connections | `asyncio.gather()` | Parallel branches | Built-in |
| **Conditional routing** | Switch/IF nodes | Python if/else | Conditional edges | Python if/else |
| **Learning curve** | Low (visual) | Medium (typed Python) | High (graph concepts) | Medium (Python) |
| **Debugging** | Visual execution trace | `result.all_messages()` | State inspection | Agent logs |
| **Best for** | Rapid prototyping, non-coders | Production, type-safety | Complex state machines | Quick experiments |

---

## Common Pitfalls & Fixes

| # | Problem | Symptom | Fix |
|---|---------|---------|-----|
| 1 | Ollama URL wrong in Docker | "Connection refused" from AI nodes | Use `http://ollama:11434` (Docker network name), not `localhost` |
| 2 | Langfuse URL wrong in HTTP Request | 404 or connection error | Use `http://langfuse-web:3000` (Docker network name) |
| 3 | Missing credentials after import | "Credentials not found" error | Re-create Ollama and HTTP Basic Auth credentials in n8n |
| 4 | Code Tool returns object not string | Agent gets `[object Object]` | Always `JSON.stringify()` or return plain string |
| 5 | Community node not appearing | Node not in palette | Restart n8n container after installing community nodes |
| 6 | Langfuse traces not appearing | No data in dashboard | Check Basic Auth credentials, verify URL, check n8n execution log |
| 7 | Agent loops indefinitely | Execution timeout | Set `Max Iterations` on the AI Agent node (default: 10) |
| 8 | Model not found in Ollama | "model not found" error | Run `docker exec -it ollama ollama pull gemma4:e2b` |

---

## Advanced: OpenTelemetry Approach

For full workflow-level tracing (every node as a span), consider the community project `rwb-truelime/n8n-langfuse` which patches n8n's `WorkflowExecute` class to emit OTEL spans.

**Warning**: This is a proof-of-concept, not production-ready.

**Environment variables**:
```
OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://langfuse-web:3000/api/public/otel/v1/traces
OTEL_EXPORTER_OTLP_HEADERS=Authorization=Basic <base64(pk-lf-hello-world:sk-lf-hello-world)>
```

Generate the Base64 token:
```bash
echo -n "pk-lf-hello-world:sk-lf-hello-world" | base64
```

This maps n8n node types to Langfuse observation types:
| n8n Node Type | Langfuse Type |
|---------------|---------------|
| LLM nodes (OpenAI, Ollama) | `generation` |
| HTTP Request, utilities | `tool` |
| AI Agent nodes | `agent` |
| Vector stores, memory | `retriever` |

---

## References

| Resource | Location |
|----------|----------|
| Lab workflows | `n8n/workflows/lab01-14*.json` |
| Docker Compose | `docker-compose.yml` (n8n service) |
| Environment config | `.env` (N8N_* variables) |
| Langfuse dashboard | http://localhost:3000 |
| n8n editor | http://localhost:5678 |
| n8n AI documentation | https://docs.n8n.io/advanced-ai/ |
| Langfuse n8n integration | https://langfuse.com/integrations/no-code/n8n |
| Official Langfuse node | https://github.com/langfuse/n8n-nodes-langfuse |
| Agent tracing node | https://github.com/rorubyy/n8n-nodes-ai-agent-langfuse |
| OTEL PoC | https://github.com/rwb-truelime/n8n-langfuse |
