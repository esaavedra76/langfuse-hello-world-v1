# Agentic AI Architectures: Comprehensive Reference Guide

> **Last updated:** March 2026
> **Scope:** Taxonomy, patterns, components, data flows, observability, and real-world frameworks for all major agentic AI architectures.

---

## Table of Contents

1. [Foundational Concepts](#1-foundational-concepts)
2. [Simple ReAct Agent](#2-simple-react-agent)
3. [Tool-Use Agent](#3-tool-use-agent)
4. [Planning Agent](#4-planning-agent)
5. [Reflection / Self-Critique Agent](#5-reflection--self-critique-agent)
6. [Multi-Agent Systems](#6-multi-agent-systems)
7. [Router Architecture](#7-router-architecture)
8. [Orchestrator-Worker Pattern](#8-orchestrator-worker-pattern)
9. [Evaluator-Optimizer Loops](#9-evaluator-optimizer-loops)
10. [RAG Agent](#10-rag-agent)
11. [Human-in-the-Loop Agent](#11-human-in-the-loop-agent)
12. [Autonomous Agent](#12-autonomous-agent)
13. [Agent with Memory](#13-agent-with-memory)
14. [Code Generation Agent](#14-code-generation-agent)
15. [Parallelization Patterns](#15-parallelization-patterns)
16. [Pipeline / Chain Patterns](#16-pipeline--chain-patterns)
17. [Observability and Tracing](#17-observability-and-tracing)
18. [Error Handling and State Management](#18-error-handling-and-state-management)
19. [Framework Landscape](#19-framework-landscape)
20. [Academic Taxonomy](#20-academic-taxonomy)
21. [Sources](#21-sources)

---

## 1. Foundational Concepts

![The Augmented LLM](images/20-augmented-llm.svg)

### Workflows vs. Agents

Anthropic draws a critical architectural distinction:

- **Workflows**: Systems where LLMs and tools are orchestrated through **predefined code paths**. The developer controls the flow. Predictable, testable, deterministic.
- **Agents**: Systems where LLMs **dynamically direct their own processes** and tool usage, maintaining control over how they accomplish tasks. The model controls the flow.

In practice, most production systems exist on a spectrum between these two extremes.

### The Augmented LLM

The foundational building block of all agentic systems is an LLM enhanced with three augmentations:

1. **Retrieval** -- Access to external knowledge (vector databases, search, documents)
2. **Tools** -- Ability to execute actions (API calls, code execution, database queries)
3. **Memory** -- Ability to persist and recall information across interactions

Modern models (Claude, GPT-4, Gemini) can actively generate their own search queries, select appropriate tools, and determine what information to retain.

### Agent = LLM + Memory + Planning + Tool Use

The canonical agent architecture combines:
- A **core LLM** for reasoning and decision-making
- A **memory system** (context window + external storage)
- A **planning mechanism** (decomposing goals into steps)
- **Tool access** (functions, APIs, code execution)
- An **agent loop** (the runtime that ties these components together)

### Key Design Principle

Start simple. Anthropic recommends: "Begin with straightforward solutions; add complexity only when demonstrably beneficial." Optimize single LLM calls with retrieval and in-context examples before considering agentic systems. Use frameworks for prototyping but reduce abstraction layers when moving to production.

---

## 2. Simple ReAct Agent

![ReAct Agent](images/06-react-agent.svg)

### Description

ReAct (Reasoning + Acting) is the foundational agentic pattern where an LLM interleaves **reasoning traces** (thinking) with **task-specific actions** (tool calls) in a loop. The key innovation is that reasoning and acting reinforce each other: the model reasons about what to do (reason-to-act) and uses action results to inform further reasoning (act-to-reason).

### How It Works

The agent operates in a structured loop:

```
1. THOUGHT  -- Agent expresses internal reasoning about the current state
2. ACTION   -- Agent selects a tool and provides arguments (strict JSON)
3. OBSERVATION -- Tool returns raw output (the "ground truth")
4. Repeat until FINAL ANSWER or max iterations reached
```

### Key Components

| Component | Role |
|-----------|------|
| LLM | Generates thoughts and selects actions |
| Tool Registry | Available tools with descriptions and schemas |
| Prompt Template | Few-shot examples encoding the Thought/Action/Observation format |
| Loop Controller | Manages iteration, termination conditions, and max steps |
| Scratchpad | Accumulates the chain of thoughts and observations |

### Data Flow

```
User Query
    |
    v
[LLM generates Thought]
    |
    v
[LLM selects Action + Action Input]
    |
    v
[Tool executes, returns Observation]
    |
    v
[Observation appended to scratchpad]
    |
    v
[LLM generates next Thought based on full history]
    |
    v
[Repeat OR emit Final Answer]
```

### When to Use

**Strengths:**
- Transparent reasoning process (each step is interpretable)
- Dynamic adaptation to new information from tool results
- Handles multi-step problems requiring external data
- Natural error recovery (model can reason about failed actions)

**Weaknesses:**
- Latency increases with each loop iteration (serial execution)
- Token costs accumulate as the scratchpad grows
- Risk of infinite loops if termination conditions are poor
- Effectiveness depends heavily on prompt engineering quality

**Best for:** Tasks requiring tool use combined with complex reasoning -- API interactions, database queries, multi-step research, calculations with intermediate verification.

### Real-World Examples

- **LangChain AgentExecutor**: The original ReAct implementation
- **LangGraph ReAct Agent**: Graph-based ReAct with state management
- **AG2 (formerly AutoGen) ReAct Loops**: ReAct within group chat patterns
- **Anthropic Claude's tool use**: Native ReAct-style reasoning with tool calls

### Observability Considerations

**What to trace:**
- Each Thought/Action/Observation triple as a nested span
- Total loop iterations per query
- Tool selection patterns (which tools chosen, in what order)
- Token usage per iteration (scratchpad growth)
- Termination reason (max iterations vs. final answer vs. error)

**Common failure modes:**
- **Infinite loops**: Agent oscillates between tools without converging
- **Wrong tool selection**: Agent picks irrelevant tool early, leading reasoning astray
- **Scratchpad overflow**: Context window fills up, losing early reasoning
- **Hallucinated tool calls**: Agent invents tools that do not exist

---

## 3. Tool-Use Agent

![Tool-Use Agent](images/05-tool-use-agent.svg)

### Description

A Tool-Use Agent leverages the LLM's native **function calling** capability to interact with external systems. Unlike the prompt-driven ReAct pattern, tool-use agents rely on the model's structured output format to select and invoke tools with typed parameters. The model receives tool definitions (JSON schemas) and generates structured calls that an executor validates and runs.

### How It Works

```
1. System receives user query + tool definitions (JSON schemas)
2. LLM analyzes query and decides which tools (if any) to call
3. LLM generates structured tool call(s) with typed arguments
4. Runtime validates and executes tool call(s)
5. Tool results are injected back into the conversation
6. LLM generates final response (or calls more tools)
```

### Key Components

| Component | Role |
|-----------|------|
| Tool Definitions | JSON schemas describing each tool's name, description, and parameters |
| LLM with Function Calling | Model trained to emit structured tool-call outputs |
| Tool Executor | Validates arguments against schema, invokes the actual function |
| Result Injector | Feeds tool output back into the LLM context as a tool-result message |
| Parallel Call Handler | Manages concurrent tool invocations (supported by modern APIs) |

### Data Flow

```
User Query + Tool Schemas
    |
    v
[LLM decides: respond directly OR call tool(s)]
    |
    +--> [Direct response] --> Done
    |
    +--> [Tool call(s) emitted]
              |
              v
         [Executor validates & runs]
              |
              v
         [Results injected as tool_result messages]
              |
              v
         [LLM generates response or calls more tools]
```

### Key Differences: OpenAI vs. Anthropic Approaches

| Aspect | OpenAI | Anthropic |
|--------|--------|-----------|
| Mechanism | Function calling with JSON schema definitions | Tool use with MCP (Model Context Protocol) |
| State | Isolated per call; external orchestration needed | Persistent protocol-based context across interactions |
| Parallel Calls | Supported (multiple functions in one turn) | Supported (multiple tool_use blocks) |
| Advanced Features (2025) | Agents SDK with handoffs and guardrails | Tool Search Tool (search 1000s of tools), Programmatic Tool Calling (code execution env) |

### When to Use

**Strengths:**
- Structured, typed interactions (schema validation catches errors)
- Parallel tool calls reduce latency
- Clean separation between reasoning and execution
- Native model support (no prompt engineering required)

**Weaknesses:**
- Limited to tools defined upfront (though MCP and Tool Search mitigate this)
- Schema complexity can confuse models with many similar tools
- Less transparent reasoning compared to ReAct

**Best for:** API integrations, database operations, CRUD operations, structured data retrieval, any task where tools have clear schemas.

### Real-World Examples

- **OpenAI Agents SDK**: Production framework with tools, handoffs, guardrails
- **Anthropic MCP (Model Context Protocol)**: Ecosystem for third-party tool integration
- **LangChain Tools**: Toolkit abstraction over function calling
- **Google ADK Tools**: Agent Development Kit with tool integration

### Observability Considerations

**What to trace:**
- Each tool call with arguments and return values
- Tool selection accuracy (did it pick the right tool?)
- Schema validation failures
- Tool execution latency and error rates
- Token overhead of tool definitions in context

**Common failure modes:**
- **Schema mismatch**: Model generates arguments that fail validation
- **Tool confusion**: Model picks the wrong tool when many are similar
- **Missing tools**: Model attempts operations that no available tool can handle
- **Cascading tool failures**: One failed tool call leads to incorrect downstream reasoning

---

## 4. Planning Agent

![Planning Agent](images/07-planning-agent.svg)

### Description

A Planning Agent explicitly separates **planning** from **execution**. The LLM first generates a comprehensive multi-step plan to achieve a complex objective, then a distinct executor component carries out that plan step by step. This decoupling is the defining characteristic and primary advantage.

### How It Works

```
1. PLAN PHASE: LLM receives objective, decomposes into ordered sub-tasks
2. EXECUTE PHASE: Each sub-task is executed (by LLM calls, tools, or sub-agents)
3. REPLAN (optional): After execution, agent may revise remaining plan
```

### Key Components

| Component | Role |
|-----------|------|
| Planner LLM | Decomposes high-level goals into ordered sub-tasks |
| Task Queue | Maintains the ordered list of planned steps |
| Executor | Runs each sub-task (LLM call, tool invocation, or sub-agent) |
| State Tracker | Tracks which steps are complete, in-progress, or failed |
| Replanner (optional) | Revises remaining plan based on execution results |

### Planning Approaches

| Approach | Description | Trade-offs |
|----------|-------------|------------|
| **Chain-of-Thought (CoT)** | Linear step-by-step reasoning | Simple but no backtracking |
| **Plan-and-Execute** | Full plan upfront, then execute | Efficient but rigid |
| **ReWOO** | Plan with reasoning, execute without observation until end | Reduces token usage |
| **Tree-of-Thought (ToT)** | Explores multiple reasoning branches | Thorough but expensive (dozens of LLM calls per branch) |
| **LATS** | Monte Carlo Tree Search over reasoning | Best quality but very expensive |
| **Hierarchical** | Recursive decomposition across sub-agents | Scalable for long-horizon tasks |

### Data Flow

```
User Objective
    |
    v
[Planner LLM] --> [Step 1, Step 2, ..., Step N]
    |
    v
[Executor runs Step 1] --> result_1
    |
    v
[Executor runs Step 2 (may use result_1)] --> result_2
    |
    v
... (optional replan after each step or batch)
    |
    v
[Final synthesis of all results]
```

### Security Advantage

Plan-then-Execute provides an architectural mitigation against prompt injection: the agent generates its entire plan **before** ingesting any external, untrusted data through tool calls. The high-level control flow is effectively "locked in" before exposure to potentially malicious inputs.

### When to Use

**Strengths:**
- Handles complex multi-step objectives systematically
- Clear progress tracking (checklist of completed steps)
- Separates strategic thinking from tactical execution
- Enables parallelization of independent sub-tasks
- Security advantages from plan-before-execute isolation

**Weaknesses:**
- Plans can become stale if the environment changes during execution
- Upfront planning is wasted if early steps reveal the plan is wrong
- Replanning adds latency and cost
- Quality depends on the planner's ability to decompose effectively

**Best for:** Complex research tasks, multi-file code changes, project management, any task where upfront strategy significantly improves execution quality.

### Real-World Examples

- **LangGraph Plan-and-Execute**: Native plan-then-execute pattern
- **BabyAGI**: Autonomous planning with task creation, execution, and prioritization loops
- **Modular Agentic Planner (MAP)**: Brain-inspired planning with specialized LLM modules (Nature Communications 2025)
- **LATS (Language Agent Tree Search)**: Monte Carlo Tree Search for planning

### Observability Considerations

**What to trace:**
- The complete plan as a structured artifact
- Plan-step-to-execution mapping (which step is being executed)
- Replan events (when and why the plan changed)
- Step completion status and duration
- Deviation from original plan

**Common failure modes:**
- **Over-planning**: Too many granular steps for a simple task
- **Stale plans**: Plan becomes irrelevant after early steps change context
- **Decomposition failure**: Planner misses critical sub-tasks
- **Cascading replans**: Constant replanning burns tokens without progress

---

## 5. Reflection / Self-Critique Agent

![Reflection Agent](images/08-reflection-agent.svg)

### Description

A Reflection Agent explicitly prompts an LLM to **reflect on and critique its own past actions or outputs**, then uses that critique to improve subsequent attempts. The Reflexion architecture extends this with a persistent **episodic memory buffer** that stores self-critiques across trials, building a growing log of errors and learned lessons.

### How It Works

```
1. GENERATE: Agent produces initial response/action
2. EVALUATE: Same or different LLM critiques the output (with optional tool verification)
3. REFLECT: Agent generates explicit self-critique (what was wrong, what was missing)
4. REVISE: Agent produces improved output incorporating the critique
5. STORE: Critique stored in episodic memory for future reference
6. Repeat until quality threshold met or max iterations reached
```

### Key Components

| Component | Role |
|-----------|------|
| Generator/Responder | Produces initial output |
| Critic/Evaluator | Reviews output against criteria, identifies weaknesses |
| Reflector | Generates structured self-critique with specific improvements |
| Refiner | Incorporates critique to produce improved version |
| Episodic Memory Buffer | Stores past critiques for cross-trial learning |
| External Validators (optional) | Tools that check claims, run tests, verify facts |

### Variants

| Variant | Description |
|---------|-------------|
| **Self-Refine** | Single model generates, critiques, and revises its own output |
| **Reflexion** | Adds persistent episodic memory across attempts with explicit failure analysis |
| **CRITIC** | Requires external tool verification before accepting self-corrections |
| **Multi-Agent Reflexion (MAR)** | Multiple persona-guided critic agents debate, with coordinator aggregating into consensus reflection |

### Data Flow

```
User Query
    |
    v
[Generator produces output_v1]
    |
    v
[Critic evaluates output_v1]
    |
    +--> [PASS] --> Return output_v1
    |
    +--> [FAIL with critique]
              |
              v
         [Reflector stores critique in episodic memory]
              |
              v
         [Generator produces output_v2 using critique + memory]
              |
              v
         [Critic evaluates output_v2]
              |
              v
         [Repeat until PASS or max iterations]
```

### Performance Impact

- Reflexion boosted GPT-4's accuracy on HumanEval coding benchmark from 80% to 91%
- Self-refinement improved performance by ~20 percentage points across diverse tasks
- Multi-Agent Reflexion (MAR) improved HumanEval pass@1 from 76.4 to 82.6 (+6.2 points)

### When to Use

**Strengths:**
- Iterative quality improvement without additional training
- Transparent reasoning about errors
- Episodic memory enables cross-trial learning
- Works with any LLM (prompt-based, no fine-tuning required)

**Weaknesses:**
- Multiple LLM calls increase latency and cost (2-5x per reflection cycle)
- Self-critique can be superficial or wrong (models may not catch their own blind spots)
- Diminishing returns after 2-3 reflection rounds
- Risk of "critique loops" where the model endlessly nitpicks

**Best for:** Code generation (run tests, fix errors), content creation (editorial review), translation (nuance refinement), any task with clear evaluation criteria.

### Real-World Examples

- **LangGraph Reflection Agent**: Graph-based implementation with feedback loops
- **Reflexion (Shinn et al. 2023)**: Original architecture with episodic memory
- **CRITIC (Gou et al. 2024)**: Tool-interactive verification before self-correction
- **Multi-Agent Reflexion (MAR, 2025)**: Multi-critic debate for improved reflection

### Observability Considerations

**What to trace:**
- Each generate-critique-revise cycle as nested spans
- Critique content (what the model identified as wrong)
- Quality scores across iterations (are they actually improving?)
- Episodic memory contents and retrieval patterns
- Iteration count before acceptance

**Common failure modes:**
- **Superficial critique**: Model agrees with itself and misses real issues
- **Oscillating revisions**: Model alternates between two approaches without converging
- **Critique hallucination**: Model invents problems that do not exist
- **Memory pollution**: Bad critiques in episodic memory mislead future attempts

---

## 6. Multi-Agent Systems

![Multi-Agent Topologies](images/11-multi-agent-topologies.svg)

### Description

Multi-Agent Systems (MAS) involve **multiple independent LLM-powered agents** that collaborate to solve complex problems. Each agent can have its own prompt, tools, memory, and specialization. The key architectural decision is how agents communicate and coordinate.

### Three Primary Topologies

#### 6a. Supervisor Architecture

**How it works:** A single supervisor agent receives user input, analyzes intent, and delegates to specialized sub-agents. Sub-agents complete tasks and return results to the supervisor for synthesis.

```
User Query
    |
    v
[Supervisor Agent]
    |
    +----> [Agent A (billing)] ----> result_a
    |                                    |
    +----> [Agent B (tech)]   ----> result_b
    |                                    |
    v                                    v
[Supervisor synthesizes results] --> Final Response
```

**State management:** Sub-agents maintain independent scratchpads. Only final responses feed the global state. The supervisor controls all communication flow.

**Strengths:** Clear control hierarchy, focused agent attention, prevents information overload.
**Weaknesses:** Supervisor becomes bottleneck, less visibility into sub-agent reasoning, single point of failure.

**Examples:** LangGraph Supervisor, CrewAI Hierarchical Process, AutoGen hub-and-spoke

#### 6b. Peer-to-Peer / Swarm Architecture

**How it works:** Agents operate with greater autonomy, observing a shared workspace and contributing when their expertise is relevant. Agents can hand off directly to other agents based on context.

```
[Agent A] <---handoff---> [Agent B]
    ^                         ^
    |                         |
    +-----> Shared State <----+
    |                         |
    v                         v
[Agent C] <---handoff---> [Agent D]
```

**State management:** Agents communicate through a centralized state object. Each agent processes current state as input and returns an updated version.

**Strengths:** No bottleneck, emergent problem-solving, better parallelization, reduced coordinator cognitive load.
**Weaknesses:** Harder to debug, unpredictable execution paths, potential for conflicting updates.

**Examples:** OpenAI Swarm/Agents SDK (handoffs), LangGraph Swarm, AutoGen SelectorGroupChat

#### 6c. Hierarchical Architecture

**How it works:** Agents are organized in tiers with higher-level agents overseeing lower-level ones. Top-tier agents make strategic decisions; mid-level agents coordinate teams; lower-level agents execute tasks.

```
              [Top-Level Supervisor]
              /                    \
    [Research Lead]           [Writing Lead]
    /           \              /          \
[Web Agent] [DB Agent]  [Draft Agent] [Edit Agent]
```

**State management:** Hierarchical -- each level maintains separate context. Results aggregate upward. Sub-teams are composable LangGraph sub-graphs.

**Strengths:** Natural problem decomposition, scalable, reusable sub-team components.
**Weaknesses:** Increased complexity and latency from nested execution, coordination overhead.

**Examples:** LangGraph Hierarchical Teams, MetaGPT (role-based software company), ChatDev

### Multi-Agent Communication Models

| Model | Description | When to Use |
|-------|-------------|-------------|
| **Shared scratchpad** | All agents see all messages | Full transparency needed |
| **Message passing** | Agents send direct messages | Focused communication |
| **Centralized state** | Agents read/write shared state object | Graph-based coordination |
| **Pub/sub** | Agents subscribe to topic channels | Loose coupling, event-driven |
| **Orchestrator-mediated** | All messages pass through coordinator | Governance and audit requirements |

### Multi-Agent Interaction Patterns (Academic Taxonomy)

| Topology | Description | Example |
|----------|-------------|---------|
| **Chain** | Sequential handoffs with SOPs | MetaGPT, ChatDev |
| **Star** | Central controller + specialized workers | AutoGen hub-and-spoke |
| **Mesh** | Decentralized debate and social simulation | Generative Agents, TradingAgents |

### When to Use Multi-Agent Systems

**Strengths:**
- Natural division of labor for complex tasks
- Specialized agents outperform generalists on domain tasks
- Parallel execution for independent sub-tasks
- Modular: add/remove agents without rebuilding

**Weaknesses:**
- Coordination overhead (latency, tokens, complexity)
- Harder to debug than single-agent systems (3-5x longer debugging time)
- 40% of multi-agent pilots fail within 6 months of production deployment
- Agent timing issues (200-500ms coordination delays compound)

### Observability Considerations

**What to trace:**
- Agent-to-agent handoff sequences and timing
- Per-agent token usage and cost
- Message flow between agents
- Supervisor routing decisions and accuracy
- State mutations per agent
- Total system latency breakdown by agent

**Common failure modes:**
- **Coordination deadlocks**: Agents waiting on each other
- **Responsibility gaps**: No agent claims a sub-task
- **Echo chambers**: Agents reinforce each other's errors
- **Token explosion**: Shared context grows uncontrollably
- **Handoff loops**: Agents keep passing tasks back and forth

---

## 7. Router Architecture

![Router Architecture](images/02-router.svg)

### Description

A Router Architecture classifies incoming inputs and directs them to specialized downstream handlers, each with tailored prompts, tools, and configurations. The router acts as a traffic dispatcher, ensuring each request reaches the most appropriate handler.

### How It Works

```
User Query
    |
    v
[Router / Classifier]
    |
    +----> [Handler A: General inquiries]
    |
    +----> [Handler B: Refund processing]
    |
    +----> [Handler C: Technical support]
    |
    +----> [Handler D: Escalation to human]
```

### Key Components

| Component | Role |
|-----------|------|
| Intent Classifier | Determines query category (LLM-based, embedding-based, or hybrid) |
| Confidence Scorer | Measures classification confidence for escalation decisions |
| Handler Registry | Maps intents to specialized agents/prompts/tools |
| Fallback Handler | Catches unclassified or low-confidence queries |
| Model Router (optional) | Routes to different model sizes based on complexity |

### Routing Approaches

| Approach | How It Works | Trade-offs |
|----------|--------------|------------|
| **LLM-based routing** | Full LLM classifies intent | Accurate but expensive and slow |
| **Embedding/semantic routing** | Pre-encoded utterance examples, route by nearest-neighbor in vector space | Fast and cheap but less flexible |
| **Hybrid** | Lightweight classifier first, escalate to LLM when confidence is low | Best cost/accuracy balance |
| **Rule-based** | Regex/keyword matching | Fastest but inflexible |

### Semantic Routing Details

Semantic routing uses vector embeddings instead of LLM inference for routing decisions:
1. Pre-encode example utterances for each intent into embedding space
2. At runtime, encode the incoming query
3. Route by nearest-neighbor similarity
4. If confidence is below threshold, escalate to LLM

**Performance advantage:** Routing decisions happen in milliseconds (vs. seconds for LLM-based routing). The vLLM Semantic Router (2025) uses a ModernBERT-based classifier to achieve this.

### When to Use

**Strengths:**
- Optimizes cost by routing simple queries to smaller/cheaper models
- Specialized handlers outperform general-purpose agents
- Fast classification enables low-latency responses
- Clean separation of concerns

**Weaknesses:**
- Classification errors cascade into wrong handlers
- Maintaining handler registry as domains evolve
- Edge cases that span multiple categories

**Best for:** Customer service systems, multi-domain assistants, cost-optimized inference pipelines, any system where queries have distinct categories requiring different processing.

### Real-World Examples

- **Anthropic's Routing Pattern**: Route to Haiku vs. Sonnet based on complexity
- **vLLM Semantic Router**: Open-source production routing system
- **Aurelio Labs Semantic Router**: Embedding-based intent routing library
- **Microsoft Semantic Kernel**: Skill-based routing with orchestration
- **Google ADK Coordinator Pattern**: LLM-based routing to specialist agents

### Observability Considerations

**What to trace:**
- Classification decision and confidence score per query
- Distribution of queries across handlers (detect drift)
- Misrouting rates (queries that reach wrong handler)
- Escalation frequency (classifier to LLM fallback)
- Latency per route

**Common failure modes:**
- **Misclassification**: Query routed to wrong specialist
- **Category drift**: User queries evolve, routing rules become stale
- **Missing category**: New query types have no matching handler
- **Confidence calibration**: Threshold too high (over-escalation) or too low (misrouting)

---

## 8. Orchestrator-Worker Pattern

![Orchestrator-Worker Pattern](images/10-orchestrator-worker.svg)

### Description

A central orchestrator LLM dynamically decomposes tasks, delegates to worker LLMs, and synthesizes results. Unlike parallelization (where subtasks are pre-defined), the orchestrator **determines subtasks at runtime** based on the specific input. Unlike a supervisor, the orchestrator actively plans and coordinates rather than simply routing.

### How It Works

```
1. Orchestrator receives complex task
2. Orchestrator analyzes and decomposes into subtasks (dynamic, not predefined)
3. Orchestrator spawns workers for each subtask (possibly in parallel)
4. Workers execute independently and return results
5. Orchestrator synthesizes results into final output
6. Orchestrator may spawn additional workers based on intermediate results
```

### Key Components

| Component | Role |
|-----------|------|
| Orchestrator LLM | Analyzes tasks, plans decomposition, assigns work, synthesizes results |
| Worker Pool | Collection of LLM instances that execute individual subtasks |
| Task Decomposer | Logic for breaking complex tasks into manageable chunks |
| Result Aggregator | Combines worker outputs into coherent final response |
| Context Manager | Manages what context each worker receives |

### Data Flow (Anthropic's Research System Example)

```
User Query
    |
    v
[Lead Agent / Orchestrator]
    |
    +--> Uses extended thinking to plan approach
    +--> Determines number of subagents (3-5 based on complexity)
    +--> Assigns each subagent: specific objectives, output format, tool guidance, task boundaries
    |
    v
[Subagent 1] [Subagent 2] [Subagent 3] [Subagent 4] [Subagent 5]
    |              |              |              |              |
    v              v              v              v              v
[Independent web search + iterative tool use]
    |              |              |              |              |
    v              v              v              v              v
[Results returned to Lead Agent]
    |
    v
[Lead Agent synthesizes into comprehensive answer]
```

### Anthropic's Production Implementation Details

- **Parallelization**: Lead agent spawns 3-5 subagents in parallel; each subagent uses 3+ tools simultaneously. This cut research time by up to 90% for complex queries.
- **State management**: Lead agent saves research plan to external memory (context truncation occurs at ~200K tokens). Fresh subagents with clean contexts maintain continuity through stored context retrieval.
- **Error handling**: Resume-from-failure rather than full restarts. Agents adapt when tools fail, combining "adaptability of AI agents with deterministic safeguards like retry logic and regular checkpoints."

### When to Use

**Strengths:**
- Flexible: subtasks are determined dynamically, not predefined
- Parallel execution dramatically reduces latency
- Each worker has a clean context (avoids context pollution)
- Natural scaling (more workers for harder problems)

**Weaknesses:**
- Orchestrator becomes a bottleneck and single point of failure
- Cascading errors if orchestrator decomposes poorly
- Higher total token cost (orchestrator + all workers)
- Synthesis step must reconcile potentially conflicting worker outputs

**Best for:** Complex research tasks, multi-file code modifications, data gathering from multiple sources, any task where the subtasks cannot be predicted in advance.

### Real-World Examples

- **Anthropic's Multi-Agent Research System**: Production orchestrator-worker for deep research
- **LangGraph Orchestrator-Workers**: Native pattern implementation
- **Google ADK Hierarchical Decomposition**: AgentTool wrapping sub-agent workflows
- **AWS Step Functions with Bedrock**: Cloud-native orchestrator-worker

### Observability Considerations

**What to trace:**
- Orchestrator's decomposition plan (what subtasks were created and why)
- Worker assignment and parallel execution timeline
- Per-worker token usage, latency, and success/failure
- Synthesis quality (did combining results produce coherent output?)
- Redecomposition events (orchestrator spawning additional workers)

**Common failure modes:**
- **Poor decomposition**: Orchestrator creates overlapping or missing subtasks
- **Worker divergence**: Workers return contradictory results
- **Context loss**: Workers miss critical context the orchestrator had
- **Synthesis hallucination**: Orchestrator fabricates connections between worker results

---

## 9. Evaluator-Optimizer Loops

![Evaluator-Optimizer Loop](images/04-evaluator-optimizer.svg)

### Description

One LLM generates responses while another provides evaluation and feedback in iterative loops. This is analogous to a human writer-editor relationship, where the generator produces drafts and the evaluator provides structured critique driving improvement.

### How It Works

```
1. Generator LLM produces initial output
2. Evaluator LLM assesses output against rubric/criteria
3. Evaluator provides structured feedback (scores, specific issues, suggestions)
4. Generator incorporates feedback to produce improved output
5. Repeat until quality threshold met or max iterations reached
```

### Key Components

| Component | Role |
|-----------|------|
| Generator LLM | Produces initial and revised outputs |
| Evaluator LLM | Assesses quality against defined criteria |
| Evaluation Rubric | Structured criteria (can be hard-coded or LLM-generated) |
| Feedback Formatter | Structures evaluator output for generator consumption |
| Quality Gate | Determines when output is "good enough" to stop iterating |
| Iteration Counter | Prevents infinite refinement loops |

### Variants

| Variant | Description |
|---------|-------------|
| **Generator-Critic** | Hard-coded pass/fail criteria with conditional looping (ADK LoopAgent) |
| **Iterative Refinement** | Qualitative improvement focus, escalation signal for early exit |
| **Evaluator-Optimizer** | Separate evaluator and optimizer agents (evaluator assesses, optimizer revises) |
| **LLM-as-Judge** | Evaluator scores on multiple dimensions using structured rubric |

### Data Flow

```
User Request
    |
    v
[Generator] --> draft_v1
    |
    v
[Evaluator] --> {score: 0.6, feedback: "Missing X, unclear Y"}
    |
    v
[Generator + feedback] --> draft_v2
    |
    v
[Evaluator] --> {score: 0.85, feedback: "Improved, minor issue Z"}
    |
    v
[Generator + feedback] --> draft_v3
    |
    v
[Evaluator] --> {score: 0.95, verdict: "PASS"}
    |
    v
Return draft_v3
```

### When to Use

Two key indicators (from Anthropic):
1. LLM responses improve demonstrably when a human provides feedback
2. The LLM can provide meaningful, actionable critique

**Strengths:**
- Measurable quality improvement across iterations
- Clear separation of generation and evaluation concerns
- Works well with structured rubrics (compliance, style guides)
- Quality gates prevent shipping bad output

**Weaknesses:**
- 2-5x cost increase per evaluation cycle
- Latency multiplied by iteration count
- Diminishing returns after 2-3 rounds typically
- Evaluator may have blind spots matching the generator's

**Best for:** Literary translation, compliance-critical content, code generation with test suites, multi-round research with quality requirements, any domain with clear evaluation criteria.

### Real-World Examples

- **Google ADK Generator-Critic Pattern**: LoopAgent with exit conditions
- **Google ADK Iterative Refinement**: Multi-pass quality improvement
- **AWS Evaluator-Reflect-Refine Loop**: Cloud-native implementation
- **Fast-Agent Evaluator-Optimizer**: Framework-level pattern support
- **Langfuse LLM-as-Judge**: Automated evaluation scoring

### Observability Considerations

**What to trace:**
- Quality scores per iteration (is the system actually improving?)
- Specific feedback given at each round
- Iteration count before acceptance
- Generator-evaluator agreement/disagreement patterns
- Cost per final output (including all iterations)

**Common failure modes:**
- **Score stagnation**: Quality plateaus but loop continues
- **Evaluator-generator collusion**: Both models share the same blind spots
- **Feedback loops**: Evaluator critiques contradict each other across rounds
- **Over-refinement**: Edits become marginal but cost continues accruing

---

## 10. RAG Agent

![RAG Agent](images/09-rag-agent.svg)

### Description

A RAG (Retrieval-Augmented Generation) Agent goes beyond basic RAG by embedding **autonomous agents** into the retrieval pipeline. Instead of a fixed retrieve-then-generate flow, the agent dynamically decides what to retrieve, from where, evaluates relevance, refines queries, and iterates until it has sufficient context to generate a high-quality answer.

### How It Works

```
1. Agent receives query
2. Agent PLANS retrieval strategy (which sources, what queries)
3. Agent RETRIEVES from selected sources
4. Agent EVALUATES retrieved documents for relevance
5. If insufficient: REFINE query and retrieve again (or try different sources)
6. Agent SYNTHESIZES final answer from validated context
```

### RAG Agent Taxonomy

| Type | Architecture | Best For |
|------|-------------|----------|
| **Single-Agent (Router)** | One agent routes to appropriate source | Simple, limited tools |
| **Multi-Agent** | Specialized agents per data source, coordinator aggregates | Multi-domain, diverse data |
| **Hierarchical** | Tiered agents with strategic prioritization | Enterprise governance |
| **Corrective RAG** | Feedback loops validate relevance, refine queries | High accuracy requirements |
| **Adaptive RAG** | Classifier routes by complexity (skip retrieval / single-step / multi-step) | Mixed complexity queries |
| **Graph-Based (Agent-G)** | Integrates knowledge graphs with document retrieval | Relationship-heavy data |
| **GeAR** | Graph expansion for multi-hop retrieval | Multi-hop reasoning |

### Data Flow: Corrective RAG (Detailed)

```
User Query
    |
    v
[Context Retrieval Agent] --> documents
    |
    v
[Relevance Evaluation Agent] --> relevance_scores
    |
    +--> Above threshold: proceed to synthesis
    |
    +--> Below threshold:
              |
              +---> [Query Refinement Agent] --> refined_query --> re-retrieve
              |
              +---> [External Knowledge Agent] --> web_search_results
              |
              v
         [All validated documents collected]
              |
              v
[Response Synthesis Agent] --> Final Answer
```

### Data Flow: Adaptive RAG

```
User Query
    |
    v
[Complexity Classifier (lightweight LLM)]
    |
    +--> Simple fact --> [Direct LLM response, no retrieval]
    |
    +--> Moderate    --> [Single-step retrieval + synthesis]
    |
    +--> Complex     --> [Multi-step iterative retrieval with refinement]
```

### When to Use

**Strengths:**
- Dynamic retrieval outperforms static RAG on complex queries
- Self-correcting retrieval reduces hallucination
- Adaptive routing optimizes cost (skip retrieval for simple queries)
- Multi-source synthesis provides comprehensive answers

**Weaknesses:**
- Multiple retrieval rounds increase latency
- Relevance evaluation adds token cost
- Complex to implement and debug
- Retrieval quality depends on index quality

**Best for:** Enterprise knowledge bases, research assistance, legal/compliance workflows, customer support with documentation, any domain where retrieval accuracy is critical.

### Real-World Examples

- **LangChain Self-RAG / Corrective RAG**: Implementations with relevance checking
- **A-RAG (Hierarchical Retrieval Interfaces)**: Three retrieval tools exposed directly to the model
- **Azure AI Search Agentic Retrieval**: LLM-assisted query planning with multi-source access
- **Pinecone + LangChain Agentic RAG**: Production RAG with agent-driven retrieval

### Observability Considerations

**What to trace:**
- Retrieval queries generated (original and refined)
- Source selection decisions (which sources were queried and why)
- Relevance scores for each retrieved document
- Number of retrieval iterations before synthesis
- Retrieval latency per source
- Answer grounding (which documents supported which claims)

**Common failure modes:**
- **Retrieval drift**: Refined queries diverge from original intent
- **Source bias**: Agent over-relies on one source, missing better information
- **Relevance threshold miscalibration**: Too strict (misses good docs) or too lenient (includes noise)
- **Index staleness**: Agent retrieves outdated information

---

## 11. Human-in-the-Loop Agent

![Human-in-the-Loop Agent](images/12-human-in-the-loop.svg)

### Description

A governed architecture layer that moves risky or high-stakes actions into **human approval mode** before actual execution. It establishes an explicit boundary between agent decisions and actual execution, ensuring critical operations receive human validation while routine operations proceed autonomously.

### How It Works

```
1. DETECT: Agent identifies action that triggers approval policy
2. ESCALATE: System creates approval request with full context
3. REVIEW: Human reviews and decides: approve / reject / revise
4. ENFORCE: System executes approved actions or returns rejection
5. RESUME: Agent continues with decision recorded in audit log
```

### Key Components

| Component | Role |
|-----------|------|
| Agent Runtime | Proposes actions based on task requirements |
| HITL Gate / Policy Layer | Classifies actions (allow / require_approval / deny) |
| Human Reviewer | Makes explicit decisions with full context |
| Tool Execution Layer | Executes only approved actions |
| Audit Log | Records all decisions, reasoning, and outcomes |
| Timeout Handler | Manages cases where human response is delayed |

### Three Approval Patterns

| Pattern | Description | Best For |
|---------|-------------|----------|
| **Approval Gate** | Agent completes work, holds for approval before execution | Content generation, financial transactions |
| **Escalation Trigger** | Agent runs autonomously, escalates when confidence drops below threshold | High-volume processing with occasional edge cases |
| **Collaborative Workspace** | Agent and human work in parallel in shared environment | Creative work, complex analysis |

### Risk Tiering

Not all actions require approval:

| Risk Level | Behavior | Examples |
|------------|----------|----------|
| **Low** | Execute automatically | Read-only operations, lookups |
| **Medium** | Execute with post-audit review | Data modifications, routine updates |
| **High** | Require pre-approval | Deletes, financial transactions, production deployments |

### State Management During Human Review

- **Synchronous**: Execution blocks until human responds (300-second typical timeout)
- **Asynchronous** (preferred): System creates approval ticket, agent pauses, resumes after decision
- **Fail-closed**: On timeout, deny action and return safe fallback (for risky write operations)

### Data Flow

```
Agent Processing
    |
    v
[Policy Check: is this action risky?]
    |
    +--> Low risk: [Execute immediately]
    |
    +--> High risk:
              |
              v
         [Create approval request]
         {actor, action, resource, risks, budget implications}
              |
              v
         [Human reviews]
              |
              +--> APPROVE (with optional overrides) --> [Execute]
              |
              +--> REVISE (with feedback) --> [Agent refines and resubmits]
              |
              +--> REJECT --> [Halt, safe fallback]
              |
              v
         [Audit log updated]
         [Agent resumes]
```

### Safeguards Against Common Problems

| Problem | Mitigation |
|---------|------------|
| Approval bottlenecks | Risk-tier rules, SLA enforcement, priority queues |
| Blind approvals | Mandatory reason codes, checklists, selective post-audits |
| Reviewer fatigue | Better risk-tiering, batching, quality thresholds before escalation |
| Poor decisions | Standardized payloads with complete context and decision templates |

### When to Use

**Fits:**
- Irreversible actions (deletes, financial transfers)
- Compliance-required operations
- Systems requiring accountable decision trails
- Tiered autonomy models (start supervised, gradually increase autonomy)

**Does not fit:**
- Read-only scenarios without state changes
- Sub-second response requirements
- High-frequency routine operations

### Real-World Examples

- **LangGraph `interrupt()` function**: Pauses execution, waits for human input, resumes
- **Google ADK ApprovalTool**: Tool that pauses agent for human decision
- **Permit.io**: Authorization-as-a-service with MCP integration for approval workflows
- **Cloudflare Agents HITL Patterns**: Production HITL with Durable Objects
- **OpenAI Agents SDK**: Built-in human-in-the-loop session management

### Observability Considerations

**What to trace:**
- Escalation rate (percentage of actions requiring approval)
- Approval/rejection/revision ratios
- Human response latency
- Timeout frequency and fallback activation
- Actions approved that later proved problematic
- Reviewer workload distribution

**Common failure modes:**
- **Over-escalation**: Too many approvals overwhelm human reviewers
- **Under-escalation**: Risky actions bypass approval (policy gaps)
- **Stale approvals**: Context changes between escalation and human response
- **Timeout cascades**: Slow reviews block dependent agent tasks

---

## 12. Autonomous Agent

![Autonomous Agent](images/15-autonomous-agent.svg)

### Description

An Autonomous Agent (AutoGPT-style) operates with minimal human intervention, pursuing high-level objectives through self-directed task decomposition, execution, and prioritization loops. The agent continuously generates new tasks, executes them, and reprioritizes based on results -- essentially running an open-ended task management system.

### How It Works

```
1. User provides high-level objective
2. Agent decomposes objective into initial task list
3. Agent selects highest-priority task
4. Agent executes task (using tools, web search, code execution)
5. Agent stores results in memory (vector database)
6. Agent generates new tasks based on results
7. Agent reprioritizes remaining tasks
8. Repeat from step 3 until objective is met (or budget exhausted)
```

### Key Components

| Component | Role |
|-----------|------|
| Task Creation Agent | Generates new sub-tasks based on results |
| Task Execution Agent | Carries out individual tasks using available tools |
| Task Prioritization Agent | Orders task queue based on objective alignment |
| Vector Memory | Stores task results as embeddings for context retrieval |
| Tool Suite | Web search, code execution, file I/O, API access |
| Budget Controller | Limits total tokens/cost/time to prevent runaway execution |

### Data Flow

```
High-Level Objective
    |
    v
[Task Creation] --> [Task 1, Task 2, Task 3]
    |
    v
[Task Prioritization] --> [Task 2, Task 1, Task 3] (reordered)
    |
    v
[Execute Task 2] --> result_2 --> [Store in Vector Memory]
    |
    v
[Generate New Tasks based on result_2] --> [Task 4, Task 5]
    |
    v
[Reprioritize: Task 1, Task 4, Task 3, Task 5]
    |
    v
[Execute Task 1] --> result_1 --> [Store in Vector Memory]
    |
    v
... (continues until objective met or budget exhausted)
```

### Evolution of Autonomous Agents

| System | Year | Key Innovation |
|--------|------|----------------|
| **AutoGPT** | 2023 | Hierarchical task decomposition with web access |
| **BabyAGI** | 2023 | Task creation/execution/prioritization loop with vector memory |
| **BabyAGI 2** | 2024 | Functions stored in database; agent loads, runs, and updates functions -- builds itself |
| **AutoGPT Forge** | 2024-25 | Modular framework with episodic + semantic memory, production-ready |
| **Devin** | 2024-25 | Autonomous software engineer with shell, editor, browser in sandbox |

### When to Use

**Strengths:**
- Handles open-ended, complex objectives
- Self-directed exploration discovers unexpected approaches
- Continuous operation without human intervention
- Memory accumulation improves performance over time

**Weaknesses:**
- **High cost**: Unbounded loops consume significant tokens
- **Error compounding**: Small errors in early tasks cascade
- **Reliability**: Often gets stuck in loops or pursues tangential tasks
- **Safety**: Requires sandboxed environments and strict guardrails
- **Unpredictability**: Execution path is non-deterministic

**Best for:** Research exploration, creative ideation, automated project scaffolding. Generally NOT recommended for production use without significant guardrails and human oversight.

### Real-World Examples

- **AutoGPT / AutoGPT Forge**: The original autonomous agent framework
- **BabyAGI**: Minimal autonomous task management system
- **Devin (Cognition)**: Autonomous software development agent
- **OpenDevin / SWE-Agent**: Open-source autonomous coding agents

### Observability Considerations

**What to trace:**
- Complete task creation/execution/prioritization timeline
- Budget consumption (tokens, API calls, wall-clock time)
- Task completion rate vs. new task generation rate
- Memory utilization (vector store size and retrieval patterns)
- Goal drift (are tasks still aligned with original objective?)
- Loop detection (repeated or circular task patterns)

**Common failure modes:**
- **Infinite loops**: Agent creates tasks that generate more tasks indefinitely
- **Goal drift**: Agent pursues tangential objectives
- **Budget exhaustion**: Uncontrolled spending on low-value tasks
- **Memory overflow**: Vector store becomes too large to search effectively
- **Tool misuse**: Agent uses tools in unintended ways without human oversight

---

## 13. Agent with Memory

![Agent with Memory](images/13-agent-with-memory.svg)

### Description

An Agent with Memory augments the core LLM with persistent storage systems that extend beyond the context window. Drawing from cognitive science, agent memory systems implement multiple memory types that serve different purposes, enabling agents to learn from experience, maintain context across sessions, and accumulate knowledge over time.

### Memory Type Taxonomy

| Memory Type | Analogous Human Memory | Storage | Retrieval | Purpose |
|-------------|----------------------|---------|-----------|---------|
| **Short-term / Working** | Working memory | Context window | Implicit (in-context) | Current task state, recent conversation |
| **Episodic** | Personal experiences | Vector DB + event logs | Semantic similarity + temporal | Specific past interactions with context |
| **Semantic** | General knowledge | Structured DB + vector DB | Exact match + embeddings | Facts, user profiles, domain knowledge |
| **Procedural** | Skills/habits | Workflow DB + code library | Task similarity | How to perform specific workflows |

### Memory Architecture Components

| Component | Role |
|-----------|------|
| Context Window | Immediate short-term memory (conversation history) |
| Vector Database | Long-term storage with semantic retrieval |
| Knowledge Graph | Structured relationships between entities |
| Summarization Engine | Compresses old memories to save space |
| Memory Controller | Decides what to store, retrieve, and forget |
| Decay/Forgetting Policy | Removes or deprioritizes stale memories |

### Data Flow: Memory Read/Write Cycle

```
User Query + Current Context
    |
    v
[Memory Controller: What do I need to recall?]
    |
    +--> [Retrieve from episodic memory: similar past interactions]
    +--> [Retrieve from semantic memory: relevant facts/profiles]
    +--> [Retrieve from procedural memory: relevant workflows]
    |
    v
[Augment context with retrieved memories]
    |
    v
[LLM processes augmented context --> response + actions]
    |
    v
[Memory Controller: What should I remember?]
    |
    +--> [Store new episodic memory: this interaction]
    +--> [Update semantic memory: new facts learned]
    +--> [Update procedural memory: workflow refinements]
    |
    v
[Apply retention policy: summarize, decay, or forget old memories]
```

### Advanced Memory Architectures (2025 Research)

| Architecture | Innovation |
|-------------|-----------|
| **MemGPT** | Paged memory with explicit read/write operations, managing long-context transitions like a virtual memory OS |
| **A-MEM (Agentic Memory)** | Self-organizing memory that dynamically creates, updates, and links memory nodes |
| **ChatDB** | SQL-based state management for structured agent memory |
| **Voyager Skill Library** | Procedural memory storing reusable code fragments as skills |
| **Hierarchical Memory** | Clusters of memories organized by topic/recency with summarization |

### When to Use

**Strengths:**
- Enables personalization across sessions
- Agents improve over time through accumulated experience
- Reduces repeated explanations from users
- Supports long-running tasks spanning multiple sessions

**Weaknesses:**
- Memory retrieval adds latency per query
- Stale or incorrect memories can mislead the agent
- Storage costs grow over time
- Privacy concerns with persistent user data
- Memory conflicts (contradictory information across memory types)

**Best for:** Personal assistants, customer service with history, long-running projects, any system where continuity across interactions matters.

### Real-World Examples

- **MemGPT**: OS-inspired memory management for LLM agents
- **Mem0**: Memory layer for AI applications (used by CrewAI, others)
- **AWS Bedrock AgentCore Long-Term Memory**: Cloud-native agent memory
- **Redis AI Agent Memory**: Short-term + long-term memory with Redis
- **Zep**: Long-term memory service for AI assistants
- **LangGraph Checkpointing**: State persistence across graph executions

### Observability Considerations

**What to trace:**
- Memory read operations (what was retrieved, relevance scores)
- Memory write operations (what was stored, why)
- Memory size over time (growth rate, cleanup frequency)
- Retrieval latency impact on response time
- Memory accuracy (are retrieved memories actually relevant?)
- Retention policy actions (what was summarized, decayed, or deleted)

**Common failure modes:**
- **Stale memories**: Outdated information overrides current context
- **Memory pollution**: Incorrect facts stored and repeatedly retrieved
- **Context overflow**: Too many memories retrieved, crowding out the actual query
- **Privacy leaks**: Cross-user memory contamination in multi-tenant systems
- **Memory conflicts**: Contradictory information from different memory types

---

## 14. Code Generation Agent

![Code Generation Agent](images/14-code-generation-agent.svg)

### Description

A Code Generation Agent operates in a **write-execute-debug loop**, autonomously generating code, running it in a sandboxed environment, analyzing failures, and iterating to fix errors. These agents combine natural language understanding, program synthesis, execution monitoring, and decision-making to function as autonomous software engineers.

### How It Works

```
1. UNDERSTAND: Agent receives task description / issue / specification
2. PLAN: Agent breaks down into development steps (architecture, implementation, tests)
3. WRITE: Agent generates code
4. EXECUTE: Code runs in sandboxed environment (shell, tests, build)
5. DEBUG: Agent analyzes errors, stack traces, test failures
6. FIX: Agent modifies code based on analysis
7. Repeat steps 4-6 until tests pass or max iterations reached
8. VERIFY: Final validation against acceptance criteria
```

### Key Components

| Component | Role |
|-----------|------|
| Planning Module | Breaks down tasks, maps development path |
| Code Generator | Writes and modifies code in files |
| Sandboxed Runtime | Shell, terminal, build tools for execution |
| Test Runner | Executes test suites, reports results |
| Error Analyzer | Parses stack traces, identifies root causes |
| File System Access | Navigate repos, read/write files |
| Web Browser (optional) | Look up documentation, Stack Overflow |
| Version Control | Track changes, create branches/commits |

### Data Flow

```
Task Description / GitHub Issue
    |
    v
[Planning Module] --> Development plan with ordered steps
    |
    v
[Code Generator] --> code_v1 (writes to file system)
    |
    v
[Test Runner] --> test_results
    |
    +--> All pass: [Verify against acceptance criteria] --> Done
    |
    +--> Failures:
              |
              v
         [Error Analyzer] --> {root_cause, affected_files, suggested_fix}
              |
              v
         [Code Generator] --> code_v2 (targeted fix)
              |
              v
         [Test Runner] --> test_results_v2
              |
              v
         [Repeat until pass or max iterations]
```

### Agent-Computer Interface (ACI)

SWE-Agent introduced the concept that LLM agents need their own **agent-computer interface** for navigating repositories, editing files, and executing programs. This includes:
- Curated shell commands (limited, well-documented action space)
- File navigation tools (search, open, scroll)
- Edit tools (replace specific lines rather than rewriting entire files)
- Test execution tools (run specific tests, parse output)

Devin packages this as a full cloud IDE: code editor, terminal, sandboxed browser, and planning tools.

### When to Use

**Strengths:**
- Autonomous bug fixing and feature implementation
- Self-verifying through test execution
- Can navigate and modify large codebases
- Learns from error feedback (debug loop)

**Weaknesses:**
- Requires comprehensive test suites for reliable self-verification
- Can introduce subtle bugs that pass existing tests
- Security risk from code execution (requires sandboxing)
- Expensive for complex tasks (many iterations)

**Best for:** Bug fixes with reproducible test cases, feature implementation with clear specs, code refactoring, test generation, any coding task where automated verification is possible.

### Real-World Examples

- **Devin (Cognition)**: Full autonomous software engineer with planning, coding, browsing
- **SWE-Agent**: Agent-computer interface for solving GitHub issues
- **Claude Code (Anthropic)**: Agentic coding in the terminal
- **GitHub Copilot Workspace**: AI-powered development environment
- **Cursor / Windsurf**: IDE-integrated coding agents
- **OpenHands (formerly OpenDevin)**: Open-source autonomous software development

### 2025 Performance Benchmarks

By 2025, coding agents using frontier LLMs routinely complete over 80% of SWE-Bench tasks. Devin 2.0 operates within an agent-native cloud IDE combining code editor, terminal, sandboxed browser, and smart planning tools.

### Observability Considerations

**What to trace:**
- Code changes per iteration (diff view)
- Test results per iteration (pass/fail counts, specific failures)
- Error types encountered and resolution strategies
- Total iterations to solution
- Files modified and scope of changes
- Token usage per planning/writing/debugging phase

**Common failure modes:**
- **Infinite debug loops**: Agent cannot resolve a particular error
- **Test-passing but wrong**: Code passes tests but does not correctly solve the task
- **Scope creep**: Agent modifies unrelated files
- **Dependency issues**: Agent cannot resolve environment or package problems
- **Unsafe code execution**: Generated code has security vulnerabilities

---

## 15. Parallelization Patterns

![Parallelization Patterns](images/03-parallelization.svg)

### Description

Parallelization patterns execute multiple LLM tasks simultaneously and aggregate outputs. These patterns trade increased token cost for reduced latency and/or improved quality through diversity.

### 15a. Sectioning

**Description:** Breaks a task into **independent subtasks** that run in parallel for speed.

```
Input Task
    |
    +----> [Subtask A: Content analysis]     ----> result_a
    |                                                  |
    +----> [Subtask B: Safety screening]     ----> result_b
    |                                                  |
    +----> [Subtask C: Sentiment analysis]   ----> result_c
    |                                                  |
    v                                                  v
[Aggregation: Combine results_a + results_b + results_c]
    |
    v
Final Output
```

**Key requirement:** Subtasks must be genuinely independent (no data dependencies between them).

**When to use:** Content moderation (analyze + screen simultaneously), multi-dimensional evaluation, data processing pipelines with independent stages.

### 15b. Voting

**Description:** Runs the **same task multiple times** (same or different prompts) to get diverse outputs, then aggregates by majority vote or consensus.

```
Same Input
    |
    +----> [LLM Call 1 (prompt variant A)] ----> answer_1
    |                                                |
    +----> [LLM Call 2 (prompt variant B)] ----> answer_2
    |                                                |
    +----> [LLM Call 3 (prompt variant C)] ----> answer_3
    |                                                |
    v                                                v
[Voting/Consensus: Majority wins or threshold-based]
    |
    v
Final Answer
```

**When to use:** Code vulnerability reviews, content moderation (flag if ANY prompt catches it), high-stakes decisions needing confidence.

### 15c. Scatter-Gather

**Description:** A coordinated distributed pattern that sends tasks to multiple processing units in parallel, waits for all responses, and aggregates results into a consolidated output.

```
Complex Query
    |
    v
[Coordinator distributes subtasks]
    |
    +----> [Worker 1: Search source A] ----> partial_1
    +----> [Worker 2: Search source B] ----> partial_2
    +----> [Worker 3: Search source C] ----> partial_3
    |
    v
[Aggregator waits for all, then merges/synthesizes]
    |
    v
Final Comprehensive Answer
```

**Distinction from fan-out:** Scatter-gather is coordinated and expects responses with aggregation logic.

**When to use:** Federated search, price comparison, aggregated data analysis, multi-model inference.

### 15d. Map-Reduce

**Description:** Applies the same operation to many items (map), then combines all results (reduce).

```
[Document 1] ----> [Summarize] ----> summary_1
[Document 2] ----> [Summarize] ----> summary_2
[Document 3] ----> [Summarize] ----> summary_3
...
[Document N] ----> [Summarize] ----> summary_N
                                        |
                                        v
                               [Reduce: Synthesize all summaries]
                                        |
                                        v
                               Final Synthesis
```

**When to use:** Summarizing large document sets, extracting data from many records, batch classification.

### When to Use Parallelization

**Strengths:**
- Dramatic latency reduction for independent tasks
- Improved quality through diversity (voting)
- Natural scaling for multi-source/multi-document tasks
- Fault isolation (one worker failure does not affect others)

**Weaknesses:**
- Higher total token cost (N parallel calls vs. 1 sequential)
- Aggregation logic can be complex
- Race conditions in shared state (each agent must write to unique keys)
- Diminishing returns with too many parallel branches

### Real-World Examples

- **Anthropic's Research System**: 3-5 subagents in parallel, each using 3+ tools simultaneously (90% latency reduction)
- **Google ADK ParallelAgent**: Native parallel execution with shared session state
- **AWS Step Functions Map State**: Cloud-native parallel task execution
- **LangGraph parallel branches**: Fan-out/fan-in graph patterns

### Observability Considerations

**What to trace:**
- Per-branch execution time and cost
- Aggregation results (did branches agree or conflict?)
- Branch failure rates and recovery
- Total latency vs. sequential equivalent
- State conflicts from parallel writes

**Common failure modes:**
- **Straggler problem**: One slow branch delays everything
- **Aggregation conflicts**: Parallel results are contradictory
- **State corruption**: Parallel agents overwrite each other's state
- **Cost explosion**: Too many parallel branches for the benefit gained

---

## 16. Pipeline / Chain Patterns

![Pipeline / Chain Patterns](images/01-pipeline-chain.svg)

### Description

Pipeline patterns decompose complex tasks into a **sequence of steps** where each LLM call processes the output of the previous one. This trades latency for higher accuracy by giving each step focused attention. Also known as prompt chaining, sequential processing, or linear delegation.

### How It Works

```
Input
  |
  v
[Step 1: Parse] --> structured_data
  |
  v
[Validation Gate: Is parsing correct?]
  |
  +--> No: [Error handling / retry]
  |
  +--> Yes:
         |
         v
[Step 2: Extract] --> extracted_entities
  |
  v
[Validation Gate: Are entities valid?]
  |
  +--> Yes:
         |
         v
[Step 3: Summarize] --> final_output
```

### Key Components

| Component | Role |
|-----------|------|
| Stage Agents | Specialized LLM calls for each processing step |
| Validation Gates | Checkpoints between stages to verify quality |
| State Transformer | Converts output of one stage into input for the next |
| Error Handler | Manages failures at any stage (retry, skip, abort) |
| Pipeline Orchestrator | Controls sequential flow and manages overall state |

### Variants

| Pattern | Description |
|---------|-------------|
| **Simple Chain** | Linear sequence without validation gates |
| **Gated Chain** | Validation checkpoints between each step |
| **Branching Chain** | Conditional routing based on intermediate results |
| **Chain with Accumulation** | Each step adds to a growing context object |

### Data Flow

```
User Input
    |
    v
[Agent 1: Parser]
    | output_key: "raw_text"
    v
[Validation Gate]
    |
    v
[Agent 2: Extractor]
    | reads: {raw_text}, output_key: "structured_data"
    v
[Validation Gate]
    |
    v
[Agent 3: Summarizer]
    | reads: {raw_text, structured_data}, output_key: "summary"
    v
Final Output
```

### When to Use

**Strengths:**
- Predictable, deterministic execution
- Easy to debug (linear flow with clear stage boundaries)
- Each stage gets focused LLM attention
- Validation gates catch errors early
- Naturally maps to data processing pipelines

**Weaknesses:**
- Latency scales linearly with number of steps
- Rigid: does not adapt to unexpected inputs
- Early-stage errors cascade through all downstream steps
- Cannot handle tasks requiring dynamic branching

**Best for:** Document processing pipelines (parse -> extract -> summarize), content creation workflows (outline -> draft -> edit), data transformation, any task with clear linear dependencies.

### Real-World Examples

- **Anthropic's Prompt Chaining Pattern**: Sequential steps with validation gates
- **LangChain LCEL (LangChain Expression Language)**: Composable chain syntax
- **Google ADK SequentialAgent**: Pipeline with output_key state management
- **Azure Logic Apps Prompt Chaining**: Cloud-native sequential agent workflows

### Observability Considerations

**What to trace:**
- Per-stage latency and token usage
- Validation gate pass/fail rates per stage
- Error propagation (did a stage-1 error cause a stage-3 failure?)
- Total pipeline latency and cost
- Stage-level input/output for debugging

**Common failure modes:**
- **Early-stage corruption**: Bad output from stage 1 pollutes all downstream stages
- **Validation gate false positives**: Gate passes bad data through
- **Context accumulation overflow**: Growing context exceeds token limits in later stages
- **Stage coupling**: Changes to one stage break downstream stages

---

## 17. Observability and Tracing

![Langfuse Trace Hierarchy](images/16-langfuse-trace-hierarchy.svg)

![Error Compounding](images/17-error-compounding.svg)

### Why Agent Observability Is Different

Traditional software observability tracks logs, error rates, uptime, and latency. AI agents require tracking **prompts, tool calls, decision paths, context relevance, and costs**. Agent failures are fundamentally different from traditional software bugs:

- Failures manifest as **subtle drift**, branching errors, and compounding inaccuracies
- A flawed retrieval in step 2 shapes reasoning in step 5, which determines the tool call in step 8
- Without agentic-layer observability, you see the bad final output but cannot trace it to the root cause

### The Error Compounding Problem

An agent with 10 steps where each step has 99% accuracy results in ~90% overall accuracy. If each step has 97% accuracy, overall accuracy drops to ~72%. This compounding effect is the core challenge of agent observability.

### Langfuse Observability Architecture

Langfuse provides the following capabilities for agent tracing:

#### Trace Structure

Traces are hierarchical trees of **observations**:

```
Trace (top-level: full agent execution)
  |
  +-- Span (agent planning phase)
  |     |
  |     +-- Generation (LLM call for planning)
  |
  +-- Span (tool execution phase)
  |     |
  |     +-- Generation (LLM call for tool selection)
  |     +-- Span (tool execution)
  |     +-- Generation (LLM call processing tool result)
  |
  +-- Span (synthesis phase)
        |
        +-- Generation (final response generation)
```

#### Key Features for Agent Observability

| Feature | Description |
|---------|-------------|
| **Agent Graphs (GA)** | Infers graph structure from observation timings and nesting; visualizes true agent execution flow |
| **Tool Call Rendering** | Shows all available tools at top of each generation; displays called tools with arguments and IDs |
| **Log View** | Single concatenation of all data in a trace for quick scanning of loopy agents |
| **Cross-Service Tracing** | Propagates trace context through metadata headers across services |
| **OpenTelemetry Support** | Native OTEL ingestion for vendor-neutral instrumentation |

#### Three Evaluation Approaches

| Approach | What It Evaluates | When to Use |
|----------|------------------|-------------|
| **Black-Box (Final Response)** | User input + agent's final answer only | Simple validation, user-facing quality |
| **Glass-Box (Trajectory)** | Actual execution path vs. expected path | Catching unnecessary tool calls, wrong routing |
| **White-Box (Single Step)** | Individual tool calls and their results | Debugging specific failures in the chain |

#### Three-Phase Evaluation Progression

1. **Phase 1:** Manual trace inspection in Langfuse UI
2. **Phase 2:** User feedback mechanisms + automated LLM-as-a-Judge evaluators
3. **Phase 3:** Automated experiments with benchmark datasets in CI/CD pipelines

### What to Track for Agent Observability

| Metric | Why It Matters |
|--------|---------------|
| **Trace latency** | End-to-end and per-step timing |
| **Token usage** | Per-generation and cumulative per trace |
| **Cost** | Real-time cost tracking with per-trace attribution |
| **Tool call accuracy** | Did the agent select the right tool? |
| **Loop rate** | How many iterations per task? Detecting infinite loops |
| **Error rate** | Per-step and per-tool failure rates |
| **User feedback** | Thumbs up/down, corrections |
| **Quality scores** | LLM-as-a-Judge automated evaluation |

### Best Practices

1. **Set descriptive names** on all spans and generations (avoid generic names)
2. **Attach explicit input/output** on non-LLM spans (agent runs, tool calls)
3. **Use session IDs** to group related traces across multi-turn conversations
4. **Tag traces** with metadata (model version, feature flags, user segment)
5. **Build benchmark datasets** from production traces for regression testing
6. **Integrate evaluations into CI/CD** to catch regressions before deployment
7. **Monitor cost per successful task** (not just cost per API call)

### Framework Integration

Langfuse integrates with: LangGraph, OpenAI Agents SDK, Pydantic AI, CrewAI, Google ADK, n8n, Amazon Bedrock AgentCore, smolagents, Strands Agents. The industry is converging on OpenTelemetry as the standard for agent telemetry.

---

## 18. Error Handling and State Management

### The Scale of the Problem

Nearly 67% of AI system failures in production stem from **improper error handling** rather than core algorithmic issues. 40% of multi-agent pilots fail within 6 months of production deployment.

### Error Categories in Agent Systems

| Category | Description | Frequency |
|----------|-------------|-----------|
| **Tool execution failures** | APIs unavailable, timeouts, invalid inputs | Most common |
| **Reasoning errors** | Wrong tool selection, hallucinated actions | Common |
| **State corruption** | Lost context, conflicting updates | Moderate |
| **Loop failures** | Infinite loops, oscillating behaviors | Moderate |
| **Cascade failures** | Early error compounds through downstream steps | Critical |
| **Resource exhaustion** | Token limits, budget overruns, timeout | Varies |

### Core Recovery Patterns

| Pattern | Description |
|---------|-------------|
| **Retry with exponential backoff** | Progressively longer waits between retries for transient failures |
| **Fallback** | Switch to alternative tool, model, or approach |
| **Graceful degradation** | Return partial results with confidence indicators |
| **Checkpoint/resume** | Save state at critical points, resume from last checkpoint on failure |
| **Human escalation** | Route to human when automated recovery fails |
| **Circuit breaker** | Stop calling a failing service after N consecutive failures |

### State Management Strategies

| Strategy | Description | When to Use |
|----------|-------------|-------------|
| **Context snapshots** | Capture agent state before API calls, handoffs, and major processing | Preventing re-analysis after failure |
| **Memory state separation** | Separate learned insights from current working state | Preserving knowledge across task failures |
| **External state persistence** | Save plans and context to external storage | Long-running tasks that may exceed context limits |
| **Checkpoint-based recovery** | Regular state saves with resume capability | Any task where full restart is expensive |

### Advanced Framework: SHIELDA

SHIELDA (Structured Handling of Exceptions in LLM-Driven Agentic workflows) uses:
1. **Exception classifier** to categorize the failure type
2. **Pattern registry** of predefined exception handling strategies
3. **Structured handling executor** with three components:
   - Local handling (retry, alternative approach)
   - Flow control (skip step, replan, abort)
   - State recovery (restore from checkpoint, reset partial state)

### Production Recommendations

1. **Design for failure**: Assume every tool call can fail; have recovery strategies ready
2. **Implement checkpoints**: Save state before expensive or risky operations
3. **Set budget limits**: Token, cost, and time limits to prevent runaway agents
4. **Use hybrid recovery**: Combine automated recovery with human escalation (resolves complex failures 3.2x faster)
5. **Monitor decision patterns**: Track agent choices without accessing content (privacy-preserving observability)
6. **Test edge cases**: Production handles 10,000+ daily requests with edge cases pilots never encountered

---

## 19. Framework Landscape

### Comparison of Major Agentic AI Frameworks (2025-2026)

| Framework | Creator | Architecture Style | Key Strength | Multi-Agent | Memory | Production Ready |
|-----------|---------|-------------------|-------------|-------------|--------|-----------------|
| **LangGraph** | LangChain | Graph-based state machines | Flexible, typed state, cycles & conditionals | Supervisor, swarm, hierarchical | Checkpointing | Yes (GA May 2025, ~400 companies) |
| **OpenAI Agents SDK** | OpenAI | Lightweight, Python-first | Handoffs, guardrails, tracing | Agent handoffs | Sessions | Yes (March 2025) |
| **CrewAI** | CrewAI | Role-based task abstraction | Fast prototyping, opinionated workflow | Hierarchical process, flows | Via Mem0 | Moderate |
| **AutoGen (AG2)** | Microsoft | Async event-driven messaging | Enterprise control, human-in-the-loop | SelectorGroupChat, swarm | Configurable | Yes (v0.4+) |
| **Google ADK** | Google | Agent type hierarchy | Model-agnostic, Gemini-optimized | Sequential, parallel, coordinator | Session state | Yes (Go 1.0.0 released) |
| **Anthropic MCP** | Anthropic | Protocol-based tool integration | Ecosystem of third-party tools, persistent context | Via orchestration | Protocol-level | Yes |
| **Semantic Kernel** | Microsoft | Skill-based composable orchestration | Enterprise integration, .NET/Python | Via orchestration | Planner memory | Yes |
| **MetaGPT** | DeepWisdom | Role-based software company simulation | Structured SOPs, deliverable-based | Chain topology | Per-role | Research |
| **Swarm (deprecated)** | OpenAI | Educational, lightweight | Simplicity (agents + handoffs + routines) | Agent handoffs | None | No (replaced by Agents SDK) |

### Key 2025 Trends

1. **Convergence on OpenTelemetry**: Frameworks emit traces via OTEL for vendor-neutral observability
2. **Swarm pattern adoption**: Both AutoGen and CrewAI moved toward agent-initiated handoffs
3. **Graph-based orchestration**: Shift from linear chains to stateful graphs with explicit state machines
4. **MCP ecosystem growth**: Standardized tool integration across frameworks
5. **Code-as-action**: Shift from JSON function calling to Python code execution (richer control flow)

---

## 20. Academic Taxonomy

### Unified Six-Dimension Taxonomy (2026)

From "Agentic Artificial Intelligence: Architectures, Taxonomies, and Evaluation" (arXiv:2601.12560):

| Dimension | Key Design Choices |
|-----------|-------------------|
| **Core Components** | Perception (text/multimodal), Memory (vector/SQL/paged), Action (API/code/computer-use), Profiling (personas) |
| **Cognitive Architecture** | Linear reasoning (CoT/ReAct), Multi-path search (ToT/LATS), Inference-time reasoning (o1/o3), Hierarchical decomposition (ReAcTree) |
| **Learning** | In-context (few-shot), Fine-tuning (trajectory data), Preference learning (RLHF/RLAIF), Skill accumulation (Voyager) |
| **Multi-Agent Systems** | Chain topology, Star topology, Mesh topology, Graph-based controllers |
| **Environments** | Digital (web/OS/enterprise), Embodied (robotics/games), Specialized (healthcare/finance/science) |
| **Evaluation (CLASSic)** | Cost, Latency, Accuracy, Security, Stability |

### Dual-Paradigm Framework (2025)

From "Agentic AI: A Comprehensive Survey" (arXiv:2510.25445):

| Paradigm | Characteristics | Dominant Era | Best For |
|----------|----------------|-------------|----------|
| **Symbolic/Classical** | Algorithmic planning, persistent state, deterministic | 2018-2021 | Safety-critical (healthcare, robotics) |
| **Neural/Generative** | Stochastic generation, prompt-driven orchestration | 2022+ | Data-rich, adaptive (finance, education) |

### Four-Category Agent Taxonomy (2025)

From "Large Language Model Agents: A Comprehensive Survey" (Preprints.org):

1. **Reasoning-enhanced agents**: Chain-of-thought, tree-structured deliberation
2. **Tool-augmented agents**: External APIs, knowledge bases
3. **Multi-agent systems**: Collaborative problem-solving, inter-agent communication
4. **Memory-augmented agents**: Persistent context across interactions

---

## 21. Sources

### Anthropic
- [Building Effective AI Agents](https://www.anthropic.com/research/building-effective-agents)
- [Multi-Agent Research System](https://www.anthropic.com/engineering/multi-agent-research-system)
- [Advanced Tool Use](https://www.anthropic.com/engineering/advanced-tool-use)
- [Tool Use Documentation](https://docs.anthropic.com/en/docs/build-with-claude/tool-use)

### LangChain / LangGraph
- [LangGraph: Multi-Agent Workflows](https://blog.langchain.com/langgraph-multi-agent-workflows/)
- [Benchmarking Multi-Agent Architectures](https://blog.langchain.com/benchmarking-multi-agent-architectures/)
- [LangGraph Hierarchical Agent Teams](https://langchain-ai.github.io/langgraph/tutorials/multi_agent/hierarchical_agent_teams/)
- [LangGraph Reflection Agents](https://blog.langchain.com/reflection-agents/)

### OpenAI
- [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/)
- [OpenAI Agents SDK - Handoffs](https://openai.github.io/openai-agents-python/handoffs/)
- [OpenAI Agents SDK - Guardrails](https://openai.github.io/openai-agents-python/guardrails/)
- [OpenAI Swarm (deprecated)](https://github.com/openai/swarm)

### Google
- [Developer's Guide to Multi-Agent Patterns in ADK](https://developers.googleblog.com/developers-guide-to-multi-agent-patterns-in-adk/)
- [ADK Documentation](https://google.github.io/adk-docs/)
- [Building Collaborative AI with ADK](https://cloud.google.com/blog/topics/developers-practitioners/building-collaborative-ai-a-developers-guide-to-multi-agent-systems-with-adk)

### Microsoft
- [Multi-Agent Reference Architecture Patterns](https://microsoft.github.io/multi-agent-reference-architecture/docs/reference-architecture/Patterns.html)
- [AI Agent Orchestration Patterns (Azure)](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/ai-agent-design-patterns)

### AWS
- [Parallelization and Scatter-Gather Patterns](https://docs.aws.amazon.com/prescriptive-guidance/latest/agentic-ai-patterns/parallelization-and-scatter-gather-patterns.html)
- [Evaluator Reflect-Refine Loop Patterns](https://docs.aws.amazon.com/prescriptive-guidance/latest/agentic-ai-patterns/evaluator-reflect-refine-loop-patterns.html)

### Langfuse (Observability)
- [AI Agent Observability with Langfuse](https://langfuse.com/blog/2024-07-ai-agent-observability-with-langfuse)
- [Langfuse for Agents](https://langfuse.com/changelog/2025-11-05-langfuse-for-agents)
- [Langfuse Data Model](https://langfuse.com/docs/observability/data-model)
- [Tracing OpenAI Agents SDK with Langfuse](https://langfuse.com/integrations/frameworks/openai-agents)

### Agent Patterns & Architecture
- [Human-in-the-Loop Architecture (AgentPatterns)](https://www.agentpatterns.tech/en/architecture/human-in-the-loop-architecture)
- [ReAct Agent Architecture Visual Guide](https://albanna-tutorials.com/react-agent.html)
- [Reflection Agent Pattern Documentation](https://agent-patterns.readthedocs.io/en/stable/patterns/reflection.html)
- [Evaluator-Optimizer Pattern](https://www.agentrecipes.com/evaluator-optimizer)

### Frameworks
- [CrewAI Guide](https://mem0.ai/blog/crewai-guide-multi-agent-ai-teams)
- [AutoGen and CrewAI Architectures (DeepWiki)](https://deepwiki.com/ombharatiya/ai-system-design-guide/7.3-autogen-and-crewai-architectures)
- [Top Open-Source Agentic AI Frameworks](https://aimultiple.com/agentic-frameworks)

### Academic Papers
- [Agentic AI: Architectures, Taxonomies, and Evaluation (arXiv:2601.12560)](https://arxiv.org/html/2601.12560v1)
- [Agentic AI: Comprehensive Survey (arXiv:2510.25445)](https://arxiv.org/html/2510.25445v1)
- [Agentic RAG Survey (arXiv:2501.09136)](https://arxiv.org/abs/2501.09136)
- [A-RAG: Hierarchical Retrieval Interfaces (arXiv:2602.03442)](https://arxiv.org/abs/2602.03442)
- [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)
- [Multi-Agent Reflexion (MAR)](https://arxiv.org/html/2512.20845)
- [SHIELDA: Exception Handling in LLM-Driven Agentic Workflows](https://arxiv.org/pdf/2508.07935)
- [Plan-and-Act for Long-Horizon Tasks](https://arxiv.org/html/2503.09572v3)
- [Brain-Inspired Agentic Architecture for Planning (Nature Communications 2025)](https://www.nature.com/articles/s41467-025-63804-5)
- [Memory in the Age of AI Agents (arXiv:2512.13564)](https://arxiv.org/abs/2512.13564)
- [A-MEM: Agentic Memory (arXiv:2502.12110)](https://arxiv.org/abs/2502.12110)
- [Beyond Prompt Chaining: TB-CSPN Architecture](https://www.mdpi.com/1999-5903/17/8/363)
- [Characterizing Faults in Agentic AI (arXiv:2603.06847)](https://arxiv.org/html/2603.06847v1)

### Production & Debugging
- [7 Failure Modes When Multi-Agent Pilots Hit Production](https://www.techaheadcorp.com/blog/ways-multi-agent-ai-fails-in-production/)
- [How to Debug AI Agents: 10 Failure Modes (Galileo)](https://galileo.ai/blog/debug-ai-agents)
- [AI Observability: Failures Traditional Metrics Miss (LangChain)](https://www.langchain.com/articles/ai-observability)
- [Agent Observability: Traces, Loop Rate, Tool Errors](https://dev.to/mostafa_ibrahim_774fe947b/what-is-agent-observability-traces-loop-rate-tool-errors-and-cost-per-successful-task-bl5)
- [Error Recovery and Fallback Strategies](https://www.gocodeo.com/post/error-recovery-and-fallback-strategies-in-ai-agent-development)
- [Lilian Weng: LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/)
