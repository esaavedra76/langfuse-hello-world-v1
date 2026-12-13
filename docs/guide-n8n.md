# n8n workflow labs

The 14 templates teach the same decisions as the [Python walkthrough](first-steps.md). Some tools simulate services with fixture data. Use Python Labs 05, 09 and 12–14 to trace live MCP and remote-agent requests.

## Installation & Setup

1. Complete [model setup](model-provider.md). Start only the editor with `docker compose up -d n8n`. The first database initialization creates the n8n database. With an older volume, check that the database exists first.
2. Open [local n8n](http://localhost:5678). In Credentials, create an OpenAI API credential using the **container-reachable** base URL and key for the selected server. For Gemini use the Google URL and its separate credential. The rendered URL overrides the credential URL. Check that the credential belongs to that destination before running.
3. Create an HTTP Basic Auth credential with the Langfuse project public key as username and secret key as password. Keep secrets inside n8n. The workflow code needs no environment access.
4. Optionally set `N8N_OPENAI_CREDENTIAL_ID` and `N8N_LANGFUSE_CREDENTIAL_ID` to existing IDs. Run `uv run --locked scripts/render_n8n.py`. The renderer writes the model ID, container API URL and generation settings from `.env` and saves import files to ignored `.cache/n8n/`.
5. Import the rendered Lab 01 JSON. Check each **OpenAI Chat Model** node uses the intended credential and model ID. Select Basic Auth for **Export observations** and **Export scores**. Execute manually. Inspect the three chain outputs and open the matching trace in Langfuse.
6. Repeat for the remaining labs. After a model change, render again and check the selected credential before execution. Preserve any workflow edits in a separate copy.

## Langfuse tracing

**Prepare telemetry** builds the observation and score payloads. The two HTTP Request nodes post them to the project. **Check export** checks score rejection. The example builds timestamps in workflow code. Use n8n execution details for actual node timings. A missing trace calls for checking the responses, project key pair, and `DOCKER_LANGFUSE_URL` from the container.

## Lab Workflows

The diagrams below summarize each pattern. Use the rendered files from `.cache/n8n`.

### Lab 01: Pipeline Chain

**Pattern**: Sequential 3-stage processing pipeline.

**n8n Implementation**:
```
Manual Trigger → Set Feedback → Create Trace
    → Basic LLM Chain "Extract Issues"
    → Basic LLM Chain "Classify Feedback"
    → Basic LLM Chain "Summarize Actions"
    → Prepare telemetry → Export observations → Export scores → Check export
```

**Key nodes**:
- 3 Basic LLM Chain nodes, each with its own OpenAI Chat Model sub-node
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

**Workflow file**: `.cache/n8n/lab01_pipeline_chain.json`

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

**Workflow file**: `.cache/n8n/lab02_router.json`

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

**Workflow file**: `.cache/n8n/lab03_parallelization.json`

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

**Workflow file**: `.cache/n8n/lab04_evaluator_optimizer.json`

---

### Lab 05: Tool Use

**Pattern**: AI Agent with 3 callable tools.

**n8n Implementation**:
```
Manual Trigger → Set Query → Create Trace
    → AI Agent (Tools Agent)
        ├── OpenAI Chat Model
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

**Workflow file**: `.cache/n8n/lab05_tool_use.json`

---

### Lab 06: ReAct Agent

**Pattern**: Reasoning + Acting loop for claim verification.

**n8n Implementation**:
```
Manual Trigger → Set Claim → Create Trace
    → AI Agent (Tools Agent, ReAct-style)
        ├── OpenAI Chat Model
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

**Workflow file**: `.cache/n8n/lab06_react_agent.json`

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
            ├── OpenAI Chat Model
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

**Workflow file**: `.cache/n8n/lab07_planning_agent.json`

---

### Lab 08: RAG (Retrieval-Augmented Generation)

**Pattern**: Search documents → evaluate relevance → generate grounded answer.

**n8n Implementation**:
```
Manual Trigger → Set Question + Docs → Create Trace
    → AI Agent (Tools Agent)
        ├── OpenAI Chat Model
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

**Workflow file**: `.cache/n8n/lab08_rag.json`

---

### Lab 09: Tool Calling (Multi-Tool Agent)

**Pattern**: Agent with 8 diverse tools.

**n8n Implementation**:
```
Manual Trigger → Set Query → Create Trace
    → AI Agent (Tools Agent)
        ├── OpenAI Chat Model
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

**Workflow file**: `.cache/n8n/lab09_tool_calling_mcp.json`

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

**Workflow file**: `.cache/n8n/lab10_rag_rerank.json`

---

### Lab 11: GraphRAG

**Pattern**: Knowledge graph-based retrieval.

**n8n Implementation**:
```
Manual Trigger → Set Question + Graph → Create Trace
    → AI Agent (Tools Agent)
        ├── OpenAI Chat Model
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

**Workflow file**: `.cache/n8n/lab11_graphrag.json`

---

### Lab 12: A2A Communication

**Pattern**: Coordinator routes subtasks to specialist agents.

**n8n Implementation**:
```
Manual Trigger → Set Question → Create Trace
    → AI Agent "Coordinator"
        ├── OpenAI Chat Model
        ├── Code Tool: discover_agents
        ├── Code Tool: route_to_specialist
        └── Code Tool: synthesize_results
    → Log to Langfuse → Score → Output
```

**Key nodes**:
- `discover_agents` returns available specialists (security, performance, architecture)
- `route_to_specialist` simulates a specialist response
- `synthesize_results` combines all specialist responses into final answer
- Coordinator orchestrates the full A2A communication flow

**Langfuse scores**: `routing-accuracy`, `task-completion`, `agent-count`

**Workflow file**: `.cache/n8n/lab12_a2a_communication.json`

---

### Lab 13: A2A Orchestrator

**Pattern**: Orchestrator decomposes task and distributes to workers.

**n8n Implementation**:
```
Manual Trigger → Set Task → Create Trace
    → AI Agent "Orchestrator"
        ├── OpenAI Chat Model
        ├── Code Tool: decompose_task
        ├── Code Tool: execute_subtask
        └── Code Tool: search_knowledge
    → Log to Langfuse → Score → Output
```

**Key nodes**:
- `decompose_task` breaks a complex task into 2-5 subtasks
- `execute_subtask` routes each subtask to a worker
- `search_knowledge` provides KB lookup for workers
- Orchestrator combines worker results into coherent output

**Langfuse scores**: `decomposition-quality`, `worker-completion`, `worker-count`

**Workflow file**: `.cache/n8n/lab13_a2a_orchestrator.json`

---

### Lab 14: A2A Debate

**Pattern**: Multi-perspective debate with judge.

**n8n Implementation**:
```
Manual Trigger → Set Topic → Create Trace
    → AI Agent "Moderator"
        ├── OpenAI Chat Model
        ├── Code Tool: submit_argument
        └── Code Tool: judge_arguments
    → Log to Langfuse → Score → Output
```

**Key nodes**:
- `submit_argument` generates an argument from a given perspective (pro, con, neutral)
- `judge_arguments` evaluates all arguments and produces a reasoned verdict
- Moderator coordinates the debate: calls for arguments, then judges

**Langfuse scores**: `debate-coverage`, `judge-quality`, `perspective-count`

**Workflow file**: `.cache/n8n/lab14_a2a_debate.json`

---
