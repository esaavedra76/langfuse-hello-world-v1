# Agentic AI Architectures: Deep Research Report & Langfuse Testing Labs

> **Date:** March 31, 2026
> **Scope:** Comprehensive taxonomy of 15 agentic AI architecture patterns, observability strategies, and hands-on lab guides for testing each with Langfuse.
> **SDK:** Langfuse Python SDK v4 (OpenTelemetry-native) | Server: Self-hosted v3.163.0
> **Companion research:** [`agentic-architectures-reference.md`](agentic-architectures-reference.md) (full architecture deep-dive) | [`langfuse-agentic-observability-research.md`](langfuse-agentic-observability-research.md) (full Langfuse tracing reference)

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Foundational Concepts](#2-foundational-concepts)
3. [Architecture Catalog](#3-architecture-catalog)
   - 3.1 [Pipeline / Prompt Chain](#31-pipeline--prompt-chain)
   - 3.2 [Router](#32-router)
   - 3.3 [Parallelization (Sectioning, Voting, Map-Reduce)](#33-parallelization)
   - 3.4 [Evaluator-Optimizer Loop](#34-evaluator-optimizer-loop)
   - 3.5 [Tool-Use Agent](#35-tool-use-agent)
   - 3.6 [ReAct Agent](#36-react-agent)
   - 3.7 [Planning Agent](#37-planning-agent)
   - 3.8 [Reflection / Self-Critique Agent](#38-reflection--self-critique-agent)
   - 3.9 [RAG Agent](#39-rag-agent)
   - 3.10 [Orchestrator-Worker](#310-orchestrator-worker)
   - 3.11 [Multi-Agent Systems](#311-multi-agent-systems)
   - 3.12 [Human-in-the-Loop Agent](#312-human-in-the-loop-agent)
   - 3.13 [Agent with Memory](#313-agent-with-memory)
   - 3.14 [Code Generation Agent](#314-code-generation-agent)
   - 3.15 [Autonomous Agent](#315-autonomous-agent)
4. [Langfuse Observability for Agents](#4-langfuse-observability-for-agents)
5. [Lab Guide: Testing Each Architecture with Langfuse](#5-lab-guides)
6. [Architecture Selection Decision Framework](#6-architecture-selection-decision-framework)
7. [Framework Landscape](#7-framework-landscape)
8. [Sources & Further Reading](#8-sources--further-reading)

---

## 1. Executive Summary

Agentic AI has moved from research curiosity to production reality. This report catalogs **15 distinct architecture patterns** for building AI agent systems, organized from simplest (deterministic pipelines) to most complex (fully autonomous agents). For each pattern we provide:

- **How it works** -- components, data flow, and mechanics
- **When to use it** -- strengths, weaknesses, and ideal use cases
- **What to observe** -- failure modes and key metrics
- **Lab guide** -- a concrete, implementable exercise using Langfuse for observability

**Key findings from research:**

| Finding | Detail |
|---------|--------|
| Start simple | Anthropic recommends beginning with single LLM + retrieval + tools before considering agents |
| Error compounding | A 10-step agent with 99% per-step accuracy yields only ~90% end-to-end accuracy |
| Multi-agent failure rate | 40% of multi-agent pilots fail within 6 months of production deployment |
| Observability is critical | 67% of production AI failures stem from improper error handling, not algorithmic issues |
| OTEL convergence | The industry is converging on OpenTelemetry as the standard for agent telemetry |

**The Complexity Spectrum:**

```
Simpler / More predictable                              More complex / More autonomous
|                                                                                    |
Pipeline → Router → Parallel → Eval-Opt → Tool-Use → ReAct → Planning → Multi-Agent → Autonomous
   |         |         |          |          |         |         |           |              |
 Fixed    Static    Fixed      Fixed     Dynamic   Dynamic   Dynamic     Dynamic       Dynamic
 flow     routing   fan-out    loop      tools     reasoning planning    coordination  everything
```

---

## 2. Foundational Concepts

![The Augmented LLM](images/20-augmented-llm.svg)

### Workflows vs. Agents

Anthropic draws a critical distinction:

- **Workflows**: LLMs orchestrated through **predefined code paths**. The developer controls the flow. Predictable, testable, deterministic.
- **Agents**: LLMs **dynamically direct their own processes** and tool usage. The model controls the flow. Flexible but less predictable.

Most production systems exist on a spectrum between these two extremes. Architectures 3.1-3.4 in this report are workflows; 3.5-3.15 are agents.

### The Augmented LLM

Every agentic system is built from an LLM enhanced with:

1. **Retrieval** -- access to external knowledge (vector databases, search, documents)
2. **Tools** -- ability to execute actions (API calls, code execution, database queries)
3. **Memory** -- ability to persist and recall information across interactions

### Design Principle

> *"Begin with straightforward solutions; add complexity only when demonstrably beneficial."* -- Anthropic

Optimize single LLM calls with retrieval and in-context examples before adding agent loops. Use frameworks for prototyping but reduce abstraction layers for production.

### Langfuse Tracing Primitives

All labs in this report use these Langfuse SDK v4 building blocks:

| Primitive | Purpose | SDK Pattern |
|-----------|---------|-------------|
| **Trace** | Top-level container for one agent execution | `@observe()` on the entry function |
| **Span** | A step within a trace (planning, tool execution, retrieval) | `@observe()` on sub-functions |
| **Generation** | An LLM call with model/token/cost tracking | `@observe(as_type="generation")` |
| **Event** | A point-in-time marker (no duration) | `langfuse.event()` |
| **Score** | Evaluation result attached to trace/observation | `langfuse.create_score()` |
| **Session** | Groups related traces (e.g., a conversation thread) | `propagate_attributes(session_id=...)` |

```python
# Core imports for all labs
from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()
```

---

## 3. Architecture Catalog

---

### 3.1 Pipeline / Prompt Chain

**Complexity: Low** | **Control: Developer** | **Type: Workflow**

![Pipeline / Prompt Chain](images/01-pipeline-chain.svg)

#### How It Works

Decomposes a task into a fixed sequence of steps where each LLM call processes the output of the previous one. Optional validation gates between steps catch errors early.

```
Input → [Step 1: Parse] → gate → [Step 2: Extract] → gate → [Step 3: Summarize] → Output
```

#### Components

| Component | Role |
|-----------|------|
| Stage Agents | Specialized LLM calls per step |
| Validation Gates | Quality checkpoints between stages |
| State Transformer | Converts stage N output → stage N+1 input |
| Error Handler | Retry, skip, or abort on failure |

#### When to Use

| Strengths | Weaknesses |
|-----------|------------|
| Predictable, deterministic execution | Latency scales linearly with steps |
| Easy to debug (linear flow) | Rigid -- cannot adapt to surprises |
| Each step gets focused LLM attention | Early errors cascade downstream |
| Validation gates catch issues early | Cannot handle dynamic branching |

**Best for:** Document processing (parse → extract → summarize), content creation (outline → draft → edit), data transformation pipelines.

#### Variants

| Pattern | Description |
|---------|-------------|
| **Simple Chain** | Linear sequence, no gates |
| **Gated Chain** | Validation checkpoints between steps |
| **Branching Chain** | Conditional routing based on intermediate results |
| **Accumulation Chain** | Each step adds to a growing context object |

#### Failure Modes

- **Early-stage corruption**: Bad output from step 1 pollutes all downstream
- **Gate false positives**: Gate passes bad data through
- **Context overflow**: Growing context exceeds token limits in later stages

#### Real-World Examples

Anthropic's Prompt Chaining, LangChain LCEL, Google ADK SequentialAgent, Azure Logic Apps

---

### 3.2 Router

**Complexity: Low** | **Control: Developer** | **Type: Workflow**

![Router Architecture](images/02-router.svg)

#### How It Works

Classifies incoming queries and routes them to specialized handlers with tailored prompts, tools, and configurations.

```
Query → [Router/Classifier] → Handler A (general)
                             → Handler B (refunds)
                             → Handler C (tech support)
                             → Handler D (escalation)
```

#### Routing Approaches

| Approach | Speed | Cost | Flexibility |
|----------|-------|------|-------------|
| **LLM-based** | Slow (seconds) | High | Very flexible |
| **Embedding/semantic** | Fast (ms) | Low | Moderate |
| **Hybrid** | Fast + fallback | Medium | Best balance |
| **Rule-based** | Fastest | Minimal | Rigid |

#### When to Use

| Strengths | Weaknesses |
|-----------|------------|
| Cost optimization (route simple → cheap models) | Classification errors cascade |
| Specialized handlers outperform generalists | Handler registry maintenance |
| Fast classification for low latency | Edge cases spanning categories |

**Best for:** Customer service, multi-domain assistants, cost-optimized inference.

#### Failure Modes

- **Misclassification** cascades into wrong handler
- **Category drift** as user queries evolve over time
- **Missing categories** for new query types

---

### 3.3 Parallelization

**Complexity: Low-Medium** | **Control: Developer** | **Type: Workflow**

![Parallelization Patterns](images/03-parallelization.svg)

#### How It Works

Executes multiple LLM tasks simultaneously, then aggregates. Four sub-patterns:

**Sectioning** -- independent subtasks in parallel for speed:
```
Input → [Analysis] + [Safety check] + [Sentiment] → Aggregate → Output
```

**Voting** -- same task N times, majority wins:
```
Input → [LLM v1] + [LLM v2] + [LLM v3] → Vote → Output
```

**Scatter-Gather** -- coordinated distribution with aggregation:
```
Query → [Source A] + [Source B] + [Source C] → Synthesize → Output
```

**Map-Reduce** -- same operation on many items, then reduce:
```
[Doc1→Summary1] + [Doc2→Summary2] + ... + [DocN→SummaryN] → Synthesize → Final
```

#### When to Use

| Strengths | Weaknesses |
|-----------|------------|
| Dramatic latency reduction | Higher total token cost (N calls) |
| Quality through diversity (voting) | Aggregation logic can be complex |
| Natural scaling for multi-source tasks | Straggler problem (slowest branch) |
| Fault isolation | State corruption from parallel writes |

**Best for:** Content moderation (sectioning), vulnerability reviews (voting), federated search (scatter-gather), document summarization (map-reduce).

---

### 3.4 Evaluator-Optimizer Loop

**Complexity: Medium** | **Control: Developer** | **Type: Workflow**

![Evaluator-Optimizer Loop](images/04-evaluator-optimizer.svg)

#### How It Works

One LLM generates, another evaluates, in iterative cycles until quality threshold met.

```
Request → [Generator] → draft_v1
                ↓
         [Evaluator] → {score: 0.6, feedback: "Missing X"}
                ↓
         [Generator + feedback] → draft_v2
                ↓
         [Evaluator] → {score: 0.95, verdict: "PASS"}
                ↓
         Return draft_v2
```

#### Two Key Indicators (Anthropic)

1. LLM responses improve demonstrably when a human provides feedback
2. The LLM can provide meaningful, actionable critique

#### When to Use

| Strengths | Weaknesses |
|-----------|------------|
| Measurable quality improvement | 2-5x cost per evaluation cycle |
| Clear separation of concerns | Latency multiplied by iterations |
| Works with structured rubrics | Diminishing returns after 2-3 rounds |
| Quality gates prevent bad output | Evaluator may share generator's blind spots |

**Best for:** Literary translation, compliance-critical content, code with test suites, research with quality requirements.

#### Failure Modes

- **Score stagnation**: Quality plateaus but loop continues
- **Evaluator-generator collusion**: Both share blind spots
- **Over-refinement**: Marginal edits, continuing cost

---

### 3.5 Tool-Use Agent

**Complexity: Medium** | **Control: Model** | **Type: Agent**

![Tool-Use Agent](images/05-tool-use-agent.svg)

#### How It Works

Leverages the LLM's native function calling to interact with external systems via typed tool schemas.

```
Query + Tool Schemas → [LLM decides: respond OR call tool(s)]
                                         ↓
                               [Executor validates & runs]
                                         ↓
                               [Results injected back]
                                         ↓
                               [LLM responds or calls more tools]
```

#### Key Differences: OpenAI vs. Anthropic

| Aspect | OpenAI | Anthropic |
|--------|--------|-----------|
| Mechanism | Function calling + JSON schemas | Tool use + MCP |
| State | Isolated per call | Persistent protocol-based context |
| Parallel calls | Supported | Supported |

#### When to Use

| Strengths | Weaknesses |
|-----------|------------|
| Structured, typed interactions | Limited to predefined tools |
| Parallel tool calls reduce latency | Schema complexity confuses models with many tools |
| Clean reasoning/execution separation | Less transparent than ReAct |
| Native model support (no prompt engineering) | |

**Best for:** API integrations, CRUD operations, structured data retrieval, any task with clear schemas.

#### Failure Modes

- **Schema mismatch**: Model generates invalid arguments
- **Tool confusion**: Model picks wrong tool among similar ones
- **Cascading tool failures**: One failed call derails reasoning

---

### 3.6 ReAct Agent

**Complexity: Medium** | **Control: Model** | **Type: Agent**

![ReAct Agent](images/06-react-agent.svg)

#### How It Works

The foundational agentic pattern -- interleaves reasoning traces (Thought) with actions (tool calls) in a loop.

```
Query → [Thought: "I need to search for X"]
      → [Action: search("X")]
      → [Observation: "Results show Y"]
      → [Thought: "Now I need to calculate Z"]
      → [Action: calculate("Z")]
      → [Observation: "Result is 42"]
      → [Final Answer: "The answer is 42"]
```

#### Components

| Component | Role |
|-----------|------|
| LLM | Generates thoughts and selects actions |
| Tool Registry | Available tools with descriptions |
| Scratchpad | Accumulates chain of thoughts + observations |
| Loop Controller | Manages termination (max steps, final answer, error) |

#### When to Use

| Strengths | Weaknesses |
|-----------|------------|
| Transparent reasoning (each step interpretable) | Latency increases per iteration |
| Dynamic adaptation to new information | Token costs grow with scratchpad |
| Natural error recovery | Risk of infinite loops |
| Handles multi-step reasoning + tools | Depends on prompt quality |

**Best for:** Tasks requiring tool use + complex reasoning -- API interactions, multi-step research, calculations with verification.

#### Failure Modes

- **Infinite loops**: Agent oscillates without converging
- **Wrong tool selection**: Early bad choice derails reasoning
- **Scratchpad overflow**: Context fills, losing early reasoning
- **Hallucinated tool calls**: Agent invents nonexistent tools

---

### 3.7 Planning Agent

**Complexity: Medium-High** | **Control: Model** | **Type: Agent**

![Planning Agent](images/07-planning-agent.svg)

#### How It Works

Separates planning from execution -- LLM generates a multi-step plan, then executes each step.

```
Objective → [Planner: decompose into steps]
           → [Execute Step 1] → result_1
           → [Execute Step 2 (using result_1)] → result_2
           → [Optional: Replan based on results]
           → [Final synthesis]
```

#### Planning Approaches

| Approach | Description | Trade-offs |
|----------|-------------|------------|
| **Chain-of-Thought** | Linear step-by-step | Simple, no backtracking |
| **Plan-and-Execute** | Full plan upfront | Efficient but rigid |
| **ReWOO** | Plan with reasoning, execute without observation until end | Reduces tokens |
| **Tree-of-Thought** | Multiple reasoning branches | Thorough but expensive |
| **LATS** | Monte Carlo Tree Search | Best quality, very expensive |

#### Security Advantage

Plan-then-Execute locks in control flow **before** ingesting external data through tool calls, providing architectural mitigation against prompt injection.

#### When to Use

| Strengths | Weaknesses |
|-----------|------------|
| Systematic multi-step problem solving | Plans can become stale |
| Clear progress tracking | Upfront planning wasted if early steps fail |
| Separates strategy from tactics | Replanning adds latency/cost |
| Enables parallel sub-tasks | Quality depends on decomposition ability |

**Best for:** Complex research, multi-file code changes, project management, any task where strategy improves execution.

---

### 3.8 Reflection / Self-Critique Agent

**Complexity: Medium-High** | **Control: Model** | **Type: Agent**

![Reflection Agent](images/08-reflection-agent.svg)

#### How It Works

Agent generates output, then explicitly critiques and revises it in iterative loops.

```
Query → [Generate v1]
      → [Critique: "Missing X, unclear Y"]
      → [Store critique in episodic memory]
      → [Generate v2 using critique]
      → [Critique: "PASS"]
      → Return v2
```

#### Variants

| Variant | Innovation |
|---------|-----------|
| **Self-Refine** | Single model generates, critiques, and revises |
| **Reflexion** | Adds persistent episodic memory across attempts |
| **CRITIC** | Requires external tool verification before self-corrections |
| **Multi-Agent Reflexion (MAR)** | Multiple persona-guided critics debate |

#### Performance Impact

- Reflexion: GPT-4 HumanEval 80% → 91%
- Self-refinement: ~20 percentage point improvement across tasks
- MAR: HumanEval pass@1 76.4 → 82.6

#### Failure Modes

- **Superficial critique**: Model agrees with itself
- **Oscillating revisions**: Alternates without converging
- **Critique hallucination**: Invents nonexistent problems
- **Memory pollution**: Bad critiques mislead future attempts

---

### 3.9 RAG Agent

**Complexity: Medium-High** | **Control: Model** | **Type: Agent**

![RAG Agent](images/09-rag-agent.svg)

#### How It Works

Goes beyond static RAG by embedding autonomous agents into the retrieval pipeline -- dynamically decides what/where/how to retrieve.

```
Query → [Plan retrieval strategy]
      → [Retrieve from selected sources]
      → [Evaluate relevance]
      → [Below threshold? → Refine query → Re-retrieve]
      → [Synthesize answer from validated context]
```

#### RAG Agent Taxonomy

| Type | Architecture | Best For |
|------|-------------|----------|
| **Single-Agent (Router)** | One agent routes to sources | Simple, limited tools |
| **Multi-Agent** | Specialized agents per data source | Multi-domain data |
| **Corrective RAG** | Feedback loops validate relevance | High accuracy |
| **Adaptive RAG** | Classifier routes by complexity | Mixed query difficulty |
| **Graph-Based** | Knowledge graphs + documents | Relationship-heavy data |

#### Failure Modes

- **Retrieval drift**: Refined queries diverge from intent
- **Source bias**: Over-reliance on one source
- **Relevance miscalibration**: Too strict or too lenient thresholds
- **Index staleness**: Retrieving outdated information

---

### 3.10 Orchestrator-Worker

**Complexity: High** | **Control: Model** | **Type: Agent**

![Orchestrator-Worker Pattern](images/10-orchestrator-worker.svg)

#### How It Works

Central orchestrator dynamically decomposes tasks and delegates to worker LLMs that execute in parallel.

```
Complex Task → [Orchestrator: analyze & decompose]
             → [Worker 1] + [Worker 2] + [Worker 3] (parallel)
             → [Orchestrator: synthesize results]
             → [Optional: spawn more workers]
             → Final Output
```

#### Anthropic's Production Implementation

- Spawns 3-5 subagents in parallel; each uses 3+ tools simultaneously
- Cut research time by **up to 90%** for complex queries
- Saves research plans to external memory (context truncation at ~200K tokens)
- Resume-from-failure rather than full restarts

#### When to Use

| Strengths | Weaknesses |
|-----------|------------|
| Dynamic subtask determination | Orchestrator is single point of failure |
| Massive latency reduction via parallelism | Higher total token cost |
| Clean contexts per worker | Must reconcile conflicting worker outputs |
| Scales naturally (more workers for harder tasks) | Poor decomposition cascades |

**Best for:** Deep research, multi-file code modifications, multi-source data gathering.

---

### 3.11 Multi-Agent Systems

**Complexity: High** | **Control: Model** | **Type: Agent**

![Multi-Agent Topologies](images/11-multi-agent-topologies.svg)

#### Three Primary Topologies

**Supervisor** -- central coordinator delegates to specialists:
```
User → [Supervisor] → [Billing Agent] + [Tech Agent] → [Supervisor synthesizes] → Response
```

**Peer-to-Peer / Swarm** -- agents hand off directly based on context:
```
[Agent A] ←handoff→ [Agent B] ←handoff→ [Agent C]
                  Shared State
```

**Hierarchical** -- tiered organization with sub-teams:
```
              [Top Supervisor]
              /              \
    [Research Lead]    [Writing Lead]
    /          \        /          \
[Web Agent] [DB Agent] [Draft] [Edit]
```

#### Communication Models

| Model | When to Use |
|-------|-------------|
| **Shared scratchpad** | Full transparency needed |
| **Message passing** | Focused communication |
| **Centralized state** | Graph-based coordination |
| **Pub/sub** | Loose coupling, event-driven |
| **Orchestrator-mediated** | Governance and audit requirements |

#### Critical Statistics

- 40% of multi-agent pilots fail within 6 months of production deployment
- 3-5x longer debugging time compared to single-agent systems
- 200-500ms coordination delays compound across agents

#### Failure Modes

- **Coordination deadlocks**: Agents waiting on each other
- **Responsibility gaps**: No agent claims a sub-task
- **Echo chambers**: Agents reinforce each other's errors
- **Token explosion**: Shared context grows uncontrollably
- **Handoff loops**: Agents keep passing tasks back and forth

---

### 3.12 Human-in-the-Loop Agent

**Complexity: High** | **Control: Shared** | **Type: Agent**

![Human-in-the-Loop Agent](images/12-human-in-the-loop.svg)

#### How It Works

Establishes explicit boundaries between agent decisions and execution, with risk-tiered approval policies.

```
Agent → [Policy Check: is this risky?]
      → Low risk → Execute automatically
      → High risk → [Create approval request]
                   → [Human reviews]
                   → APPROVE → Execute
                   → REVISE → Agent refines → Resubmit
                   → REJECT → Halt, safe fallback
```

#### Risk Tiering

| Level | Behavior | Examples |
|-------|----------|----------|
| **Low** | Auto-execute | Read-only ops, lookups |
| **Medium** | Execute + post-audit | Data modifications, routine updates |
| **High** | Pre-approval required | Deletes, financial transactions, deployments |

#### Three Approval Patterns

| Pattern | Best For |
|---------|----------|
| **Approval Gate** | Content generation, financial transactions |
| **Escalation Trigger** | High-volume with occasional edge cases |
| **Collaborative Workspace** | Creative work, complex analysis |

---

### 3.13 Agent with Memory

**Complexity: High** | **Control: Model** | **Type: Agent**

![Agent with Memory](images/13-agent-with-memory.svg)

#### Memory Type Taxonomy

| Type | Analogous To | Storage | Purpose |
|------|-------------|---------|---------|
| **Short-term/Working** | Working memory | Context window | Current task state |
| **Episodic** | Personal experiences | Vector DB + event logs | Specific past interactions |
| **Semantic** | General knowledge | Structured DB + vector DB | Facts, profiles, domain knowledge |
| **Procedural** | Skills/habits | Workflow DB + code library | How to perform workflows |

#### Advanced Architectures (2025)

| Architecture | Innovation |
|-------------|-----------|
| **MemGPT** | Paged memory with explicit read/write like a virtual memory OS |
| **A-MEM** | Self-organizing memory that dynamically creates/links memory nodes |
| **ChatDB** | SQL-based state management for structured agent memory |
| **Voyager** | Procedural memory storing reusable code fragments as skills |

#### Failure Modes

- **Stale memories** override current context
- **Memory pollution**: Incorrect facts repeatedly retrieved
- **Context overflow**: Too many memories crowd out the query
- **Privacy leaks**: Cross-user contamination in multi-tenant systems

---

### 3.14 Code Generation Agent

**Complexity: High** | **Control: Model** | **Type: Agent**

![Code Generation Agent](images/14-code-generation-agent.svg)

#### How It Works

Write-execute-debug loop: generates code, runs it in a sandbox, analyzes failures, and iterates.

```
Task → [Plan] → [Write code_v1] → [Run tests]
     → Failures? → [Analyze errors] → [Write code_v2] → [Run tests]
     → All pass? → [Verify against acceptance criteria] → Done
```

#### Agent-Computer Interface (ACI)

SWE-Agent introduced the concept that LLM agents need their own interface for navigating repos:
- Curated shell commands (limited, well-documented action space)
- File navigation tools (search, open, scroll)
- Edit tools (replace specific lines, not rewrite files)
- Test execution tools (run specific tests, parse output)

#### 2025 Performance

Coding agents using frontier LLMs routinely complete **80%+ of SWE-Bench tasks**.

#### Real-World Examples

Devin, SWE-Agent, Claude Code, GitHub Copilot Workspace, Cursor, OpenHands

---

### 3.15 Autonomous Agent

**Complexity: Very High** | **Control: Model** | **Type: Agent**

![Autonomous Agent](images/15-autonomous-agent.svg)

#### How It Works

Self-directed task decomposition, execution, and prioritization with minimal human intervention.

```
High-Level Objective
  → [Create initial task list]
  → [Prioritize tasks]
  → [Execute highest-priority task]
  → [Store results in vector memory]
  → [Generate new tasks from results]
  → [Reprioritize]
  → Repeat until objective met or budget exhausted
```

#### Evolution

| System | Year | Innovation |
|--------|------|-----------|
| **AutoGPT** | 2023 | Hierarchical decomposition + web access |
| **BabyAGI** | 2023 | Task creation/execution/prioritization + vector memory |
| **BabyAGI 2** | 2024 | Functions stored in DB; agent builds itself |
| **Devin** | 2024-25 | Full autonomous software engineer |

#### When to Use

| Strengths | Weaknesses |
|-----------|------------|
| Handles open-ended objectives | High cost (unbounded loops) |
| Self-directed exploration | Error compounding |
| Continuous operation | Often gets stuck in loops |
| Memory accumulates over time | Requires sandboxed environments |

**Generally NOT recommended for production** without significant guardrails and human oversight.

---

## 4. Langfuse Observability for Agents

![Langfuse Trace Hierarchy](images/16-langfuse-trace-hierarchy.svg)

### Why Agent Observability Is Different

Traditional monitoring tracks logs, error rates, and latency. Agent observability must track **prompts, tool calls, decision paths, context relevance, and costs**. Agent failures are subtle -- a flawed retrieval in step 2 shapes reasoning in step 5, which determines the tool call in step 8.

### The Error Compounding Problem

![Error Compounding in Agent Systems](images/17-error-compounding.svg)

| Steps | Per-Step Accuracy | End-to-End Accuracy |
|-------|-------------------|---------------------|
| 5 | 99% | ~95% |
| 10 | 99% | ~90% |
| 10 | 97% | ~74% |
| 20 | 97% | ~54% |

### Langfuse Trace Architecture

```
Session (optional -- groups conversations)
  └── Trace (one per agent execution)
        ├── Span: "planning-phase"
        │     └── Generation: "plan-llm-call" (model, tokens, cost)
        ├── Span: "tool-execution"
        │     ├── Generation: "tool-selection-llm" (model, tokens, cost)
        │     ├── Span: "tool:search" (input args, output result)
        │     └── Generation: "process-result-llm" (model, tokens, cost)
        └── Span: "synthesis"
              └── Generation: "final-response" (model, tokens, cost)
```

### Three Evaluation Strategies

| Strategy | What It Evaluates | When to Use |
|----------|-------------------|-------------|
| **Black-Box (Final Response)** | Input + final answer only | Simple validation, user-facing quality |
| **Glass-Box (Trajectory)** | Full execution path vs. expected | Catching wrong routing, unnecessary steps |
| **White-Box (Single Step)** | Individual tool calls/decisions | Debugging specific failures |

### Three-Phase Evaluation Progression

1. **Phase 1 (Early Dev)**: Manual trace inspection in Langfuse UI
2. **Phase 2 (First Users)**: User feedback + LLM-as-a-Judge online evaluators
3. **Phase 3 (Scale)**: Offline benchmark datasets + CI/CD integration

### Key Metrics for Agent Observability

| Metric | Why It Matters |
|--------|---------------|
| Trace latency | End-to-end and per-step timing |
| Token usage | Per-generation and cumulative |
| Cost | Real-time with per-trace attribution |
| Tool call accuracy | Did the agent select the right tool? |
| Loop rate | Iterations per task; infinite loop detection |
| Error rate | Per-step and per-tool failure rates |
| User feedback | Thumbs up/down, corrections |
| Quality scores | LLM-as-a-Judge automated evaluation |

### SDK v4 Core Patterns

**Decorator-based tracing (recommended):**
```python
from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()

@observe(as_type="generation")
def call_llm(messages, model="gpt-4o"):
    response = client.chat.completions.create(model=model, messages=messages)
    langfuse.update_current_generation(
        model=model,
        usage_details={
            "input": response.usage.prompt_tokens,
            "output": response.usage.completion_tokens
        }
    )
    return response.choices[0].message

@observe()
def execute_tool(tool_name, args):
    return run_tool(tool_name, args)

@observe()
def agent_loop(user_input):
    with propagate_attributes(
        user_id="user_123", session_id="session_abc",
        tags=["agent", "v1"], metadata={"agent_type": "react"}
    ):
        # Agent logic here -- all nested @observe calls become child spans
        ...
```

**Scoring traces:**
```python
langfuse.create_score(
    trace_id=trace_id,
    name="correctness",
    value=0.9,
    data_type="NUMERIC",
    comment="Factually correct"
)
```

**Running experiments:**
```python
from langfuse import Evaluation

result = langfuse.run_experiment(
    name="Agent Accuracy Test",
    data=test_cases,
    task=my_agent_task,
    evaluators=[accuracy_evaluator],
    max_concurrency=5
)
print(result.format())
```

---

## 5. Lab Guides

Each lab is designed as a standalone exercise that can be implemented in this project using the existing `llm_client` and Langfuse infrastructure.

---

### Lab 1: Pipeline / Prompt Chain

**Objective:** Build a 3-stage document processing pipeline with validation gates, observe each stage in Langfuse.

**Architecture:** Sequential chain with gates

**What you'll build:**
```
Raw text → [Stage 1: Extract entities] → gate → [Stage 2: Classify] → gate → [Stage 3: Summarize] → Output
```

**Script:** `scripts/08_pipeline_chain.py`

**Steps:**

1. **Create three `@observe()` functions** -- one per stage (extract, classify, summarize)
2. **Add validation gates** between stages using a simple LLM call that returns PASS/FAIL
3. **Wire them in sequence** inside a main `@observe()` function
4. **Track per-stage metrics** -- latency, token usage, pass/fail rates

**Langfuse observability goals:**
- See the full pipeline as a nested trace tree
- Each stage is a span with its own generation
- Validation gates appear as separate spans with PASS/FAIL output
- Score the final output quality with LLM-as-a-Judge

**Key tracing pattern:**
```python
@observe()
def extract_entities(text):
    result = call_llm([...])
    return result

@observe()
def validate_extraction(entities):
    """Gate: returns {"pass": True/False, "reason": "..."}"""
    result = call_llm([...])
    return result

@observe()
def classify_entities(entities):
    result = call_llm([...])
    return result

@observe()
def pipeline(raw_text):
    with propagate_attributes(tags=["pipeline", "lab-01"]):
        entities = extract_entities(raw_text)
        gate_1 = validate_extraction(entities)
        if not gate_1["pass"]:
            return {"error": "Extraction failed", "reason": gate_1["reason"]}
        classified = classify_entities(entities)
        summary = summarize(classified)
        return summary
```

**Evaluation dataset:** Create 5 test documents with expected entities. Run as a Langfuse experiment. Score: entity recall, classification accuracy, summary quality.

---

### Lab 2: Router

**Objective:** Build a semantic router that classifies queries and routes to specialized handlers, then measure routing accuracy.

**Architecture:** LLM-based router with 3 handlers

**What you'll build:**
```
Query → [Router: classify intent] → "general" | "technical" | "billing"
                                   → [Handler for intent]
                                   → Response
```

**Script:** `scripts/09_router.py`

**Steps:**

1. **Build a router function** (`@observe()`) that classifies intent via LLM
2. **Create 3 handler functions** (`@observe()`), each with a specialized system prompt
3. **Route based on classification** and trace the routing decision
4. **Build a dataset** of 15 queries (5 per category) with expected intents
5. **Run experiment** measuring routing accuracy and per-route quality

**Langfuse observability goals:**
- Router decision visible as a generation with classification output
- See which handler was invoked per query
- Score routing accuracy (did it pick the right handler?)
- Track distribution of queries across handlers

**Key tracing pattern:**
```python
@observe()
def router(query):
    """Classify query intent"""
    response = call_llm([
        {"role": "system", "content": "Classify: general, technical, or billing"},
        {"role": "user", "content": query}
    ])
    return parse_intent(response)

@observe()
def handle_query(query):
    with propagate_attributes(tags=["router", "lab-02"]):
        intent = router(query)
        if intent == "technical":
            return technical_handler(query)
        elif intent == "billing":
            return billing_handler(query)
        else:
            return general_handler(query)
```

**Evaluation:** Score routing accuracy as BOOLEAN (correct intent?), response quality as NUMERIC (0-1).

---

### Lab 3: Parallelization (Sectioning + Voting)

**Objective:** Implement parallel content analysis and a voting mechanism for classification confidence.

**Architecture:** Sectioning (3 parallel analyzers) + Voting (3 independent classifiers)

**What you'll build:**
```
Article → [Sentiment analysis] + [Topic extraction] + [Readability score] → Aggregate
Article → [Classifier A] + [Classifier B] + [Classifier C] → Majority vote
```

**Script:** `scripts/10_parallelization.py`

**Steps:**

1. **Implement 3 parallel analysis functions** with `@observe()`
2. **Run them concurrently** using `asyncio.gather()` or `ThreadPoolExecutor`
3. **Implement voting** -- 3 different prompts classify the same input
4. **Aggregate** sectioning results and voting results
5. **Compare** parallel vs. sequential latency in Langfuse

**Langfuse observability goals:**
- See parallel branches as sibling spans under the root trace
- Compare per-branch latency (straggler detection)
- For voting: see all 3 classifications and the final vote
- Track total cost: parallel (3x calls) vs. sequential baseline

**Note on threading:** Use `ThreadingInstrumentor` for correct trace propagation:
```python
from opentelemetry.instrumentation.threading import ThreadingInstrumentor
ThreadingInstrumentor().instrument()
```

---

### Lab 4: Evaluator-Optimizer Loop

**Objective:** Build a generator-critic loop that iteratively improves a response until quality threshold met.

**Architecture:** Generator + Evaluator with structured rubric

**What you'll build:**
```
Question → [Generator: draft answer]
         → [Evaluator: score on accuracy, completeness, clarity]
         → Score < 0.8? → [Generator: revise with feedback]
         → Score >= 0.8? → Return answer
```

**Script:** `scripts/11_evaluator_optimizer.py`

**Steps:**

1. **Build a generator** (`@observe(as_type="generation")`) that produces answers
2. **Build an evaluator** (`@observe(as_type="generation")`) that scores on 3 dimensions
3. **Implement the loop** with max 3 iterations
4. **Track quality progression** -- score at each iteration
5. **Create Langfuse scores** for each evaluation round

**Langfuse observability goals:**
- See each generate-evaluate cycle as nested spans
- Track quality scores across iterations (visualize improvement)
- Measure cost per final output (including all iterations)
- Score final output with independent LLM-as-a-Judge

**Key tracing pattern:**
```python
@observe()
def eval_opt_loop(question, max_iterations=3):
    with propagate_attributes(tags=["eval-opt", "lab-04"]):
        draft = generate_answer(question)
        for i in range(max_iterations):
            evaluation = evaluate_answer(question, draft)
            langfuse.create_score(
                trace_id=langfuse.get_current_trace_id(),
                name=f"iteration-{i}-score",
                value=evaluation["score"],
                data_type="NUMERIC"
            )
            if evaluation["score"] >= 0.8:
                return draft
            draft = revise_answer(question, draft, evaluation["feedback"])
        return draft
```

---

### Lab 5: Tool-Use Agent

**Objective:** Build an agent with 3 tools (search, calculate, lookup) and trace every tool invocation.

**Architecture:** LLM with function calling + tool executor

**What you'll build:**
```
Query → [LLM: decide which tool(s)] → [Execute tool(s)] → [LLM: respond with results]
```

**Script:** `scripts/12_tool_use_agent.py`

**Steps:**

1. **Define 3 tools** with JSON schemas (search, calculate, lookup)
2. **Implement tool executor** that validates args and runs the function
3. **Build the agent loop** -- LLM decides tools, executor runs them, results fed back
4. **Trace each tool call** as a named span with input args and output
5. **Score tool selection accuracy** against expected tool for test queries

**Langfuse observability goals:**
- Each tool call appears as `tool:{name}` span with args and result
- LLM generation shows available tools in the trace
- Track tool selection patterns across queries
- Score: Did the agent use the correct tool? (BOOLEAN)

**Key tracing pattern:**
```python
@observe()
def execute_tool(tool_name, tool_args):
    """Each tool is a child span in the trace"""
    if tool_name == "search":
        return {"results": search_db(tool_args["query"])}
    elif tool_name == "calculate":
        return {"result": eval_math(tool_args["expression"])}
    elif tool_name == "lookup":
        return {"data": lookup_record(tool_args["id"])}
```

---

### Lab 6: ReAct Agent

**Objective:** Build a Thought/Action/Observation loop with explicit reasoning traces visible in Langfuse.

**Architecture:** ReAct loop with scratchpad

**What you'll build:**
```
Query → [Thought → Action → Observation] × N → Final Answer
```

**Script:** `scripts/13_react_agent.py`

**Steps:**

1. **Define the ReAct prompt** with Thought/Action/Observation format
2. **Implement the loop** with max 5 iterations
3. **Trace each iteration** as a numbered span containing a generation + tool call
4. **Track scratchpad growth** -- token count per iteration
5. **Detect termination** -- final answer vs. max iterations vs. error

**Langfuse observability goals:**
- Each iteration is a span: `react-step-{n}`
- Within each: generation (thought + action) and tool execution (observation)
- Track total iterations, scratchpad token growth, and termination reason
- Score: correctness of final answer, efficiency (iterations used)

**Evaluation dataset:** 5 questions requiring 2-4 tool calls each. Expected: correct answer + reasonable number of steps.

---

### Lab 7: Planning Agent

**Objective:** Build a plan-then-execute agent and trace the plan vs. execution in Langfuse.

**Architecture:** Planner LLM → Task queue → Executor

**What you'll build:**
```
Objective → [Planner: create 3-5 step plan]
           → [Execute step 1] → result
           → [Execute step 2] → result
           → [Optional: replan]
           → [Synthesize]
```

**Script:** `scripts/14_planning_agent.py`

**Steps:**

1. **Build a planner** that decomposes objectives into structured JSON steps
2. **Build an executor** that runs each step (LLM call or tool)
3. **Log the plan as trace metadata** for comparison with execution
4. **Track deviations** -- which steps were replanned?
5. **Score plan quality** -- did the plan cover all necessary steps?

**Langfuse observability goals:**
- Plan appears as a span with the full plan as output
- Each execution step is a child span with step number
- Replan events are visible as separate spans
- Score: plan completeness, execution success rate, deviation count

---

### Lab 8: Reflection Agent

**Objective:** Build a self-critiquing agent that iteratively improves code generation.

**Architecture:** Generate → Critique → Revise loop with episodic memory

**What you'll build:**
```
Coding task → [Generate code v1]
            → [Critique: "Missing error handling, no docstring"]
            → [Store critique in memory]
            → [Generate code v2 using critique]
            → [Critique: "PASS"]
            → Return code v2
```

**Script:** `scripts/15_reflection_agent.py`

**Steps:**

1. **Build a code generator** that writes Python functions
2. **Build a critic** that evaluates code quality on 4 dimensions (correctness, style, error handling, documentation)
3. **Implement episodic memory** -- store critiques for retrieval in future iterations
4. **Track improvement** -- score each version
5. **Limit to 3 iterations** to prevent over-refinement

**Langfuse observability goals:**
- Each generate-critique-revise cycle is a numbered span
- Critique content visible as span output
- Quality scores per iteration show improvement trajectory
- Memory operations (store/retrieve) visible as events

---

### Lab 9: RAG Agent

**Objective:** Build a corrective RAG agent that validates retrieval relevance and refines queries.

**Architecture:** Retrieve → Evaluate → Refine → Synthesize

**What you'll build:**
```
Question → [Retrieve docs] → [Score relevance]
         → Below threshold? → [Refine query] → [Re-retrieve]
         → [Synthesize answer from validated docs]
```

**Script:** `scripts/16_rag_agent.py`

**Steps:**

1. **Create a simple knowledge base** (JSON file with 10-15 entries)
2. **Build retrieval** using keyword matching (or embeddings if available)
3. **Build relevance evaluator** -- LLM scores each doc 0-1
4. **Build query refiner** -- LLM generates better query when relevance is low
5. **Build synthesizer** -- generates answer from validated docs only
6. **Track retrieval iterations** and relevance scores

**Langfuse observability goals:**
- Retrieval spans show query + returned docs
- Relevance scores attached to each retrieval span
- Query refinement visible as a separate generation
- Number of retrieval rounds tracked
- Final answer grounding: which docs supported the answer?

---

### Lab 10: Orchestrator-Worker

**Objective:** Build an orchestrator that decomposes research questions and delegates to parallel workers.

**Architecture:** Orchestrator → N parallel workers → Synthesis

**What you'll build:**
```
Research question → [Orchestrator: decompose into 3 sub-questions]
                  → [Worker 1] + [Worker 2] + [Worker 3] (parallel)
                  → [Orchestrator: synthesize into comprehensive answer]
```

**Script:** `scripts/17_orchestrator_worker.py`

**Steps:**

1. **Build orchestrator** that decomposes a question into sub-questions
2. **Build worker function** that answers a single sub-question
3. **Run workers in parallel** using threading
4. **Build synthesizer** that combines worker outputs
5. **Compare latency** -- parallel vs. sequential execution

**Langfuse observability goals:**
- Orchestrator decomposition visible as a span with sub-questions
- Each worker is a parallel sibling span
- Per-worker latency, tokens, and success/failure
- Synthesis span shows how results were combined
- Total latency vs. sum of individual worker latencies

---

### Lab 11: Multi-Agent System (Supervisor)

**Objective:** Build a supervisor agent with 2 specialist agents and trace the full delegation flow.

**Architecture:** Supervisor → Specialist A (research) + Specialist B (writing)

**What you'll build:**
```
Request → [Supervisor: analyze + delegate]
        → [Research Agent: gather information]
        → [Writing Agent: create content using research]
        → [Supervisor: review + finalize]
```

**Script:** `scripts/18_multi_agent_supervisor.py`

**Steps:**

1. **Build supervisor** with routing logic (decides which specialist to invoke)
2. **Build research agent** with specialized system prompt
3. **Build writing agent** with specialized system prompt
4. **Implement message passing** between agents via shared state
5. **Track handoff sequences** and per-agent costs

**Langfuse observability goals:**
- Supervisor decisions visible as generations with routing rationale
- Each specialist agent is a child span with its own generations
- Handoff sequence and timing between agents
- Per-agent token usage and cost breakdown
- Session-level score for overall quality

---

### Lab 12: Human-in-the-Loop

**Objective:** Build an agent with risk-tiered approval gates and trace approval workflows.

**Architecture:** Agent → Policy check → Auto-execute or Human approval

**What you'll build:**
```
Action request → [Risk classifier: low/medium/high]
               → Low: execute immediately
               → High: pause, show approval request, wait for input
               → User approves/rejects
               → Execute or abort
```

**Script:** `scripts/19_human_in_the_loop.py`

**Steps:**

1. **Define risk policies** (read=low, write=medium, delete=high)
2. **Build risk classifier** that categorizes proposed actions
3. **Implement approval gate** (simulated with console input)
4. **Track approval rate, latency, and override patterns**
5. **Log audit trail** as Langfuse events

**Langfuse observability goals:**
- Risk classification visible as a span
- Approval requests logged as events with full context
- Approval/rejection decisions with reasoning
- Time-to-approval metrics
- Audit trail of all decisions

---

### Lab 13: Agent with Memory

**Objective:** Build an agent with short-term and long-term memory, trace memory read/write operations.

**Architecture:** Agent + working memory (context) + long-term memory (JSON store)

**What you'll build:**
```
Query → [Retrieve relevant memories]
      → [Augment context with memories]
      → [LLM processes augmented context]
      → [Store new memories from interaction]
      → Response
```

**Script:** `scripts/20_agent_with_memory.py`

**Steps:**

1. **Implement simple long-term memory** as a JSON file with semantic search (keyword-based)
2. **Build memory controller** -- decides what to store and retrieve
3. **Build agent loop** that retrieves, processes, and stores
4. **Run a multi-turn conversation** (3 turns) with memory persistence
5. **Track memory growth** and retrieval relevance

**Langfuse observability goals:**
- Memory retrieval as spans showing query + retrieved items + relevance scores
- Memory write as events showing what was stored
- Session grouping for multi-turn conversation
- Memory size over time
- Impact of memory on response quality

---

### Lab 14: Code Generation Agent

**Objective:** Build a write-test-debug loop agent and trace each iteration.

**Architecture:** Plan → Write → Test → Debug → Repeat

**What you'll build:**
```
Task: "Write a function that..." → [Plan approach]
  → [Generate code v1] → [Run tests] → Fail
  → [Analyze error] → [Generate code v2] → [Run tests] → Pass
  → Return code
```

**Script:** `scripts/21_code_gen_agent.py`

**Steps:**

1. **Build code generator** that writes Python functions from descriptions
2. **Build test runner** that executes the generated code against test cases
3. **Build error analyzer** that parses test failures and suggests fixes
4. **Implement the debug loop** (max 3 iterations)
5. **Track iterations to success** and types of errors encountered

**Langfuse observability goals:**
- Each write-test-debug cycle as a numbered span
- Code diff between iterations (in span metadata)
- Test results (pass/fail counts) per iteration
- Error types encountered and resolution strategies
- Total iterations and cost to working solution

---

### Lab 15: Autonomous Agent (Mini BabyAGI)

**Objective:** Build a minimal autonomous task loop and observe task creation, execution, and prioritization.

**Architecture:** Task creation → Execution → Prioritization loop

**What you'll build:**
```
Objective → [Create tasks] → [Prioritize] → [Execute top task]
          → [Generate new tasks from result] → [Reprioritize]
          → Repeat (max 5 iterations, budget limit)
```

**Script:** `scripts/22_autonomous_agent.py`

**Steps:**

1. **Implement task creation agent** -- generates sub-tasks from objective
2. **Implement task executor** -- completes one task at a time
3. **Implement prioritizer** -- reorders task queue
4. **Add budget controller** -- max iterations and token limit
5. **Track goal alignment** -- are tasks still serving the objective?

**Langfuse observability goals:**
- Each create-execute-prioritize cycle as a numbered span
- Task queue state visible in span metadata
- Budget consumption (tokens, cost) per iteration
- Goal drift detection (tag tasks as "aligned" / "tangential")
- Loop detection (repeated or circular task patterns)
- Session grouping for the full autonomous run

---

## 6. Architecture Selection Decision Framework

![Architecture Complexity Spectrum](images/18-complexity-spectrum.svg)

![Architecture Selection Decision Tree](images/19-decision-framework.svg)

### Quick Selection Guide

| If you need... | Start with... | Upgrade to... |
|----------------|---------------|---------------|
| Deterministic processing | **Pipeline** (3.1) | Add gates for quality |
| Category-based handling | **Router** (3.2) | Hybrid routing for edge cases |
| Speed from independence | **Parallelization** (3.3) | Scatter-gather for sources |
| Quality improvement | **Eval-Optimizer** (3.4) | Add reflection memory |
| API/tool integration | **Tool-Use Agent** (3.5) | ReAct for complex reasoning |
| Multi-step reasoning + tools | **ReAct** (3.6) | Planning for complex tasks |
| Complex multi-step objectives | **Planning Agent** (3.7) | Hierarchical for long-horizon |
| Iterative quality | **Reflection** (3.8) | Multi-agent debate |
| Knowledge-grounded answers | **RAG Agent** (3.9) | Corrective/Adaptive for accuracy |
| Dynamic task decomposition | **Orchestrator-Worker** (3.10) | Multi-agent for specialization |
| Multiple specialized domains | **Multi-Agent** (3.11) | Hierarchical for scale |
| Safety-critical operations | **Human-in-the-Loop** (3.12) | Combine with any other pattern |
| Cross-session continuity | **Agent with Memory** (3.13) | Combine with any agent pattern |
| Code writing + verification | **Code Gen Agent** (3.14) | Full IDE integration |
| Open-ended exploration | **Autonomous** (3.15) | Add HITL guardrails |

### Decision Tree

```
Is the task decomposition known in advance?
├── YES: Can steps run independently?
│   ├── YES → Parallelization (3.3)
│   └── NO → Pipeline (3.1)
└── NO: Does it require external tools?
    ├── NO: Does it need iterative improvement?
    │   ├── YES → Eval-Optimizer (3.4) or Reflection (3.8)
    │   └── NO → Router (3.2) if categorizable, else single LLM call
    └── YES: How complex is the reasoning?
        ├── Simple (1-2 tool calls) → Tool-Use Agent (3.5)
        ├── Moderate (multi-step) → ReAct Agent (3.6)
        ├── Complex (needs strategy) → Planning Agent (3.7)
        └── Very complex (multiple domains) → Multi-Agent (3.11) or Orchestrator-Worker (3.10)
```

### Complexity vs. Capability Trade-off

```
Capability ↑
           |                                          * Autonomous (3.15)
           |                                    * Multi-Agent (3.11)
           |                              * Orchestrator-Worker (3.10)
           |                         * Planning (3.7)    * Code Gen (3.14)
           |                    * ReAct (3.6)  * RAG Agent (3.9)
           |               * Reflection (3.8)
           |          * Tool-Use (3.5)  * Eval-Opt (3.4)
           |     * Parallel (3.3)
           |  * Router (3.2)
           | * Pipeline (3.1)
           +--------------------------------------------------→ Complexity
```

---

## 7. Framework Landscape

### Major Frameworks (2025-2026)

| Framework | Creator | Style | Multi-Agent | Production Ready |
|-----------|---------|-------|-------------|-----------------|
| **LangGraph** | LangChain | Graph-based state machines | Supervisor, swarm, hierarchical | Yes (~400 companies) |
| **OpenAI Agents SDK** | OpenAI | Lightweight, Python-first | Handoffs, guardrails | Yes |
| **CrewAI** | CrewAI | Role-based tasks | Hierarchical, flows | Moderate |
| **AutoGen (AG2)** | Microsoft | Async event-driven | SelectorGroupChat, swarm | Yes (v0.4+) |
| **Google ADK** | Google | Agent type hierarchy | Sequential, parallel, coordinator | Yes |
| **Anthropic MCP** | Anthropic | Protocol-based tools | Via orchestration | Yes |
| **Semantic Kernel** | Microsoft | Skill-based | Via orchestration | Yes |

### Langfuse Integration Methods

| Framework | Integration Method | Auto-Captured |
|-----------|-------------------|---------------|
| **LangChain/LangGraph** | `CallbackHandler` | LLM calls, tools, retrievers |
| **OpenAI Agents SDK** | `OpenAIAgentsInstrumentor` (OTEL) | Agent spans, tools, handoffs |
| **LlamaIndex** | `LlamaIndexInstrumentor` (OTEL) | LLM calls, retrievers |
| **Pydantic AI** | `Agent.instrument_all()` (native OTEL) | LLM calls, tools |
| **CrewAI** | `CrewAIInstrumentor` (OTEL) | Agent execution, tasks |
| **Any OTEL app** | OTLP endpoint | Whatever you instrument |
| **Custom Python** | `@observe()` decorator | Whatever you decorate |

### Key 2025 Trends

1. **OpenTelemetry convergence** -- frameworks emit traces via OTEL for vendor-neutral observability
2. **Swarm pattern adoption** -- agent-initiated handoffs replacing centralized routing
3. **Graph-based orchestration** -- shift from linear chains to stateful graphs
4. **MCP ecosystem growth** -- standardized tool integration across frameworks
5. **Code-as-action** -- shift from JSON function calling to Python code execution

---

## 8. Sources & Further Reading

### Primary Sources

**Anthropic**
- [Building Effective AI Agents](https://www.anthropic.com/research/building-effective-agents)
- [Multi-Agent Research System](https://www.anthropic.com/engineering/multi-agent-research-system)
- [Advanced Tool Use](https://www.anthropic.com/engineering/advanced-tool-use)

**Langfuse**
- [AI Agent Observability](https://langfuse.com/blog/2024-07-ai-agent-observability-with-langfuse)
- [Langfuse for Agents](https://langfuse.com/changelog/2025-11-05-langfuse-for-agents)
- [SDK Instrumentation Guide](https://langfuse.com/docs/observability/sdk/instrumentation)
- [Evaluation Overview](https://langfuse.com/docs/evaluation/overview)
- [Experiments via SDK](https://langfuse.com/docs/evaluation/experiments/experiments-via-sdk)

**LangChain / LangGraph**
- [Multi-Agent Workflows](https://blog.langchain.com/langgraph-multi-agent-workflows/)
- [Benchmarking Multi-Agent Architectures](https://blog.langchain.com/benchmarking-multi-agent-architectures/)
- [Reflection Agents](https://blog.langchain.com/reflection-agents/)

**Google**
- [Developer's Guide to Multi-Agent Patterns in ADK](https://developers.googleblog.com/developers-guide-to-multi-agent-patterns-in-adk/)

**Microsoft**
- [Multi-Agent Reference Architecture Patterns](https://microsoft.github.io/multi-agent-reference-architecture/docs/reference-architecture/Patterns.html)
- [AI Agent Design Patterns (Azure)](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/ai-agent-design-patterns)

**AWS**
- [Parallelization and Scatter-Gather Patterns](https://docs.aws.amazon.com/prescriptive-guidance/latest/agentic-ai-patterns/parallelization-and-scatter-gather-patterns.html)
- [Evaluator Reflect-Refine Loop Patterns](https://docs.aws.amazon.com/prescriptive-guidance/latest/agentic-ai-patterns/evaluator-reflect-refine-loop-patterns.html)

### Academic Papers

- [Agentic AI: Architectures, Taxonomies, and Evaluation (arXiv:2601.12560)](https://arxiv.org/html/2601.12560v1)
- [Agentic AI: Comprehensive Survey (arXiv:2510.25445)](https://arxiv.org/html/2510.25445v1)
- [Agentic RAG Survey (arXiv:2501.09136)](https://arxiv.org/abs/2501.09136)
- [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)
- [Multi-Agent Reflexion (MAR)](https://arxiv.org/html/2512.20845)
- [SHIELDA: Exception Handling in LLM-Driven Agentic Workflows](https://arxiv.org/pdf/2508.07935)
- [Memory in the Age of AI Agents (arXiv:2512.13564)](https://arxiv.org/abs/2512.13564)
- [Brain-Inspired Agentic Architecture (Nature Communications 2025)](https://www.nature.com/articles/s41467-025-63804-5)
- [Characterizing Faults in Agentic AI (arXiv:2603.06847)](https://arxiv.org/html/2603.06847v1)

### Companion Documents in This Repository

- [`docs/agentic-architectures-reference.md`](agentic-architectures-reference.md) -- Full deep-dive into all 15 architectures with detailed data flows, component tables, and 50+ sources
- [`docs/langfuse-agentic-observability-research.md`](langfuse-agentic-observability-research.md) -- Complete Langfuse SDK v4 reference for agent tracing, evaluation, cost tracking, sessions, prompts, and framework integrations
