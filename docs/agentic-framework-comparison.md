# Agentic AI Framework Comparison for Educational Labs

> **Research Date:** April 2, 2026
> See the [framework upgrade guide](framework-upgrade.md) for the current workshop versions.
> **Purpose:** Comprehensive framework comparison for building educational labs that demonstrate agentic architecture patterns
> **Companion documents:** [`agentic-architectures-report.md`](agentic-architectures-report.md) | [`agentic-architectures-reference.md`](agentic-architectures-reference.md) | [`langfuse-agentic-observability-research.md`](langfuse-agentic-observability-research.md)

---

## Table of Contents

1. [Executive Summary & Recommendation](#1-executive-summary--recommendation)
2. [Framework-by-Framework Analysis](#2-framework-by-framework-analysis)
   - 2.1 [LangGraph](#21-langgraph)
   - 2.2 [OpenAI Agents SDK](#22-openai-agents-sdk)
   - 2.3 [CrewAI](#23-crewai)
   - 2.4 [AutoGen / AG2 / Microsoft Agent Framework](#24-autogen--ag2--microsoft-agent-framework)
   - 2.5 [Google ADK](#25-google-adk)
   - 2.6 [Anthropic Claude Agent SDK](#26-anthropic-claude-agent-sdk)
   - 2.7 [Semantic Kernel (Microsoft)](#27-semantic-kernel-microsoft)
   - 2.8 [Pydantic AI](#28-pydantic-ai)
   - 2.9 [smolagents (HuggingFace)](#29-smolagents-huggingface)
   - 2.10 [LlamaIndex Workflows](#210-llamaindex-workflows)
   - 2.11 [Strands Agents SDK (AWS)](#211-strands-agents-sdk-aws)
   - 2.12 [Agno](#212-agno)
3. [Architecture Pattern Coverage Matrix](#3-architecture-pattern-coverage-matrix)
4. [Langfuse Integration Comparison](#4-langfuse-integration-comparison)
5. [Community & Ecosystem Metrics](#5-community--ecosystem-metrics)
6. [Educational Suitability Analysis](#6-educational-suitability-analysis)
7. [Benchmark & Performance Data](#7-benchmark--performance-data)
8. [Decision Framework for Lab Selection](#8-decision-framework-for-lab-selection)
9. [Final Recommendation](#9-final-recommendation)
10. [Sources](#10-sources)

---

## 1. Executive Summary & Recommendation

![Framework Recommendation Tiers](images/framework-recommendation-tiers.svg)

After researching 12 major agentic AI frameworks across 10 evaluation dimensions, the recommendation for building educational labs that demonstrate agentic architecture patterns is a **tiered approach using three frameworks**:

| Tier | Framework | Role in Labs | Why |
|------|-----------|-------------|-----|
| **Primary** | **Pydantic AI** | Most labs (prompt chaining, routing, parallelization, tool use, evaluator-optimizer, multi-agent) | Minimal abstraction, type-safe, all patterns visible in plain Python, best Langfuse OTEL integration, broadest LLM provider support (25+) |
| **Secondary** | **LangGraph** | Complex stateful patterns (ReAct, planning, multi-agent supervisor, human-in-the-loop) | Graph-based state machines make control flow explicit and visual; dominant in educational courses; best for showing how state transitions work |
| **Supplementary** | **smolagents** | Code-as-action pattern, minimal-code demonstrations | ~1,000 lines of core code; students can read the entire framework source; perfect for "how does an agent actually work" lessons |
| **Production** | **Google ADK** | Gemini/Vertex AI-first deployments, multimodal agents | LiteLlm adapter means ADK code ported from any provider deploys unchanged to Vertex AI; `types.Blob` multimodal is simpler than most alternatives |

**Key finding:** No single framework excels at all patterns while also being transparent enough for teaching. The four frameworks above cover all 8 target architecture patterns while keeping the underlying mechanics visible to students, and ADK adds a clean Google-cloud production path.

All four frameworks are implemented side-by-side in this repo's labs (see `labs/lab*/<framework>_*.py` for each). See [`guide-adk.md`](guide-adk.md) for the ADK-specific deep dive.

**Runner-up for consideration:** OpenAI Agents SDK -- excellent simplicity and the handoff pattern is elegantly demonstrated, but it is OpenAI-centric despite claiming provider-agnosticism, and hides more of the agent loop than Pydantic AI.

---

## 2. Framework-by-Framework Analysis

### 2.1 LangGraph

| Dimension | Details |
|-----------|---------|
| **Creator** | LangChain (Harrison Chase) |
| **Current version** | v0.3.x (Python), GA since May 2025 |
| **GitHub stars** | ~28,100 |
| **License** | MIT |
| **Languages** | Python, JavaScript/TypeScript |

**Core philosophy:** Agent workflows as explicit directed graphs with typed state, nodes (functions), and edges (transitions). The developer defines the graph topology; the LLM makes decisions at conditional edge points.

**Supported architecture patterns:**
- Prompt chaining: Nodes in sequence
- Routing: Conditional edges based on LLM output or classifier
- Parallelization: `Send()` API for fan-out/fan-in
- ReAct: Built-in `create_react_agent()` utility
- Planning: Custom graph with plan-and-execute nodes
- Multi-agent (supervisor): First-class supervisor pattern with sub-graph delegation
- Multi-agent (peer-to-peer): Swarm pattern with agent handoffs
- Evaluator-optimizer: Cycles in the graph (node evaluates, edge routes back to optimizer)
- Tool use: Native tool node integration
- Human-in-the-loop: `interrupt()` primitive with checkpointing

**Ease of learning:** Steep learning curve. Requires understanding graph theory concepts (nodes, edges, state). The graph abstraction is powerful but adds cognitive overhead for simple patterns. However, once grasped, it makes complex patterns more understandable than other frameworks.

**Code complexity:**
- Simple chain: ~30-40 lines (more than needed due to graph boilerplate)
- ReAct agent: ~15 lines with `create_react_agent()` helper
- Multi-agent supervisor: ~80-120 lines
- The graph definition is verbose but explicit -- every state transition is visible

**LLM provider flexibility:** Model-agnostic through LangChain's model connectors. Works with OpenAI, Anthropic, Google, Bedrock, Ollama, and dozens more. However, requires LangChain's abstraction layer for model access.

**Observability:**
- Native LangSmith integration (deep, automatic)
- Langfuse integration via `CallbackHandler` -- captures LLM calls, tools, retrievers, nested spans
- One of the best-traced frameworks overall

**Production readiness:** Yes. ~400 companies in production. Durable execution, checkpointing, long-running workflows. LangChain has publicly stated: "Use LangGraph for agents, not LangChain."

**Unique strengths:**
- Graph visualization makes complex flows debuggable
- Checkpointing enables pause/resume and time-travel debugging
- Richest educational course ecosystem (Coursera, Udemy, DataCamp, Udacity -- 200+ courses)
- Lowest latency and token usage across benchmarks

**Unique weaknesses:**
- Graph boilerplate for simple patterns (overkill for a prompt chain)
- Tied to LangChain ecosystem abstractions
- Steep initial learning curve
- LangSmith is the "blessed" observability tool; Langfuse is secondary

---

### 2.2 OpenAI Agents SDK

| Dimension | Details |
|-----------|---------|
| **Creator** | OpenAI |
| **Current version** | v0.13.3 (March 2026) |
| **GitHub stars** | ~20,500 |
| **License** | MIT |
| **Languages** | Python, TypeScript |

**Core philosophy:** Minimal primitives -- Agents, Handoffs, Guardrails, and Tracing. Production evolution of the educational Swarm project. "Close to the metal" with deliberate simplicity.

**Supported architecture patterns:**
- Prompt chaining: Sequential agent runs
- Routing: Via handoffs (agent delegates to specialized agent)
- Parallelization: Manual with asyncio
- ReAct: Implicit in agent loop (tool calling + reasoning)
- Multi-agent (handoffs): First-class handoff primitive
- Tool use: `@function_tool` decorator
- Guardrails: Input/output validation

**Ease of learning:** Very beginner-friendly. The original Swarm was explicitly educational. The Agents SDK retains that simplicity. Excellent documentation with clear examples.

**Code complexity:**
- Simple agent: ~10-15 lines
- Multi-agent handoff: ~30-40 lines
- Very low boilerplate; Python functions become tools via decorators

**LLM provider flexibility:** Technically provider-agnostic via Chat Completions API compatibility (100+ models documented). In practice, optimized for OpenAI models. Non-OpenAI providers may lack full feature parity.

**Observability:**
- Built-in tracing system
- Langfuse integration via `OpenAIAgentsInstrumentor` (OTEL) -- captures agent spans, tools, handoffs, LLM calls
- OpenAI's own tracing dashboard

**Production readiness:** Yes. Released March 2025 as production-ready.

**Unique strengths:**
- Handoff pattern is the clearest of any framework
- Minimal API surface area -- easy to learn the whole thing in an afternoon
- Built-in guardrails concept
- Realtime voice agent support

**Unique weaknesses:**
- OpenAI-centric despite provider-agnostic claims
- No built-in graph or state machine -- complex patterns require custom code
- No native planning agent support
- No native parallelization primitive
- Evaluator-optimizer loops require manual implementation

---

### 2.3 CrewAI

| Dimension | Details |
|-----------|---------|
| **Creator** | CrewAI Inc. (Joao Moura) |
| **Current version** | v1.10.1 (March 2026) |
| **GitHub stars** | ~46,900 (highest of all agent frameworks) |
| **License** | MIT |
| **Languages** | Python |

**Core philosophy:** Role-based multi-agent orchestration. Agents have roles, goals, and backstories. Tasks define work with expected outputs. Crews coordinate agent teams. Flows add event-driven workflow control.

**Supported architecture patterns:**
- Prompt chaining: Sequential task execution
- Routing: Via crew delegation and conditional flows
- Parallelization: Parallel task execution in crews
- Multi-agent (supervisor): Hierarchical process
- Multi-agent (peer-to-peer): Collaborative process with delegation
- Tool use: Extensive built-in tool library + custom tools
- Evaluator-optimizer: Via flows with conditional logic

**Ease of learning:** Very beginner-friendly for simple multi-agent scenarios. The role/task/crew metaphor is intuitive. Gets complex quickly for advanced patterns.

**Code complexity:**
- Simple crew: ~30 lines (very readable)
- Multi-agent system: ~50-80 lines
- The metaphor is clean but becomes constraining for patterns that don't fit the role/task model

**LLM provider flexibility:** Supports 25+ providers natively. Model-agnostic. Good Bedrock and Ollama support.

**Observability:**
- Langfuse via `CrewAIInstrumentor` (OTEL)
- AgentOps integration
- Built-in verbose logging

**Production readiness:** Moderate. Powers 12M+ daily agent executions. A2A (Agent-to-Agent) and MCP support added. However, multiple teams report hitting walls at 6-12 months when patterns don't fit the crew metaphor.

**Unique strengths:**
- Fastest path from zero to working multi-agent demo
- Intuitive role-based metaphor great for non-technical stakeholders
- Largest GitHub community
- Native A2A protocol support

**Unique weaknesses:**
- **Opinionated design becomes constraining** -- custom orchestration patterns are difficult or impossible
- Abstracts away too much for educational purposes -- students can't see how routing or planning actually works
- Rewrites to LangGraph are common after 6-12 months
- ReAct and planning patterns are hidden behind the framework
- Not ideal for teaching architecture patterns because the framework imposes its own pattern

---

### 2.4 AutoGen / AG2 / Microsoft Agent Framework

| Dimension | Details |
|-----------|---------|
| **Creator** | Microsoft Research |
| **Current version** | AutoGen v0.4 (maintenance mode); Microsoft Agent Framework RC (targeting 1.0 GA Q1 2026) |
| **GitHub stars** | AutoGen: ~52,900; AG2 (community fork): ~4,200 |
| **License** | CC-BY-4.0 (AutoGen), varies (AG2) |
| **Languages** | Python, .NET |

**Core philosophy:** Multi-agent conversation framework. Agents communicate through structured messaging. AutoGen v0.4 adopted async, event-driven architecture. Now merging with Semantic Kernel into the unified "Microsoft Agent Framework."

**Supported architecture patterns:**
- Prompt chaining: Sequential agent conversations
- Routing: SelectorGroupChat with LLM-based speaker selection
- Parallelization: Async message passing
- ReAct: Via conversable agent configuration
- Multi-agent (supervisor): Orchestrator agent pattern
- Multi-agent (peer-to-peer): GroupChat, Swarm patterns
- Human-in-the-loop: Built-in UserProxyAgent
- Tool use: Agent-attached tools

**Ease of learning:** Moderate to difficult. Requires understanding async patterns and agent conversation protocols. The v0.2 to v0.4 migration broke many tutorials. The framework is in transition (AutoGen -> Microsoft Agent Framework), creating confusion about which API to use.

**Code complexity:**
- Simple agent: ~25-30 lines
- GroupChat: ~50-70 lines
- Requires "thorough algorithmic prompts" which adds complexity

**LLM provider flexibility:** Model-agnostic. Works with OpenAI, Anthropic, Bedrock, and local models.

**Observability:**
- No built-in Langfuse integration documented
- OTEL support via Microsoft Agent Framework
- "Lacks verbose mode for observability" in AutoGen v0.2/v0.4

**Production readiness:** Yes (v0.4+). Enterprise-focused with Azure integration. Microsoft Agent Framework targeting production certification.

**Unique strengths:**
- Popular in academic/training environments
- Strong human-in-the-loop patterns
- Enterprise Azure ecosystem
- Deep research backing from Microsoft Research

**Unique weaknesses:**
- **Framework in transition** -- confusing for students (AutoGen vs AG2 vs Microsoft Agent Framework)
- Susceptible to conversation loops during debugging
- High token consumption with multiple agents
- Complex prompt engineering requirements
- Limited Langfuse integration

---

### 2.5 Google ADK

| Dimension | Details |
|-----------|---------|
| **Creator** | Google |
| **Current version** | Python v1.31.0 (April 2026); Java v1.0.0; TypeScript available |
| **GitHub stars** | ~17,200 |
| **License** | Apache 2.0 |
| **Languages** | Python, TypeScript, Java, Go |
| **This repo** | Implemented in all 14 labs via `LlmAgent` + `LiteLlm` + `InMemoryRunner`. See [`guide-adk.md`](guide-adk.md). |

**Core philosophy:** Code-first, modular agent framework. Agent type hierarchy with workflow agents (Sequential, Parallel, Loop) and LLM-driven dynamic routing. Gemini-optimized but model-agnostic.

**Supported architecture patterns:**
- Prompt chaining: SequentialAgent
- Routing: LLM-based dynamic routing
- Parallelization: ParallelAgent
- Planning: Via LLM agent with sub-task delegation
- Multi-agent (supervisor): Coordinator agents
- Multi-agent (peer-to-peer): Agent composition
- Tool use: Rich tool ecosystem (MCP, OpenAPI, custom)
- Human-in-the-loop: ToolConfirmation workflows

**Ease of learning:** Moderate. Good documentation with Developer UI for visual debugging. The agent type hierarchy is logical but requires learning Google-specific concepts.

**Code complexity:**
- Simple agent: ~20 lines
- Multi-agent: ~60-80 lines
- Clean API design; moderate boilerplate

**LLM provider flexibility:** Model-agnostic by design. Optimized for Gemini 3 Pro/Flash. Supports OpenAI, Anthropic, and others. Broadest language support (Python, TypeScript, Java, Go).

**Observability:**
- Built-in Developer UI for step inspection, event logs, state changes
- OTEL support for external observability
- No documented first-class Langfuse integration (OTEL passthrough possible)

**Production readiness:** Yes. Vertex AI Agent Builder deployment. Google Cloud enterprise support.

**Unique strengths:**
- **Only framework with 4-language support** (Python, TS, Java, Go)
- Built-in Developer UI for visual debugging
- Event compaction for context window management
- Native Google Cloud deployment path
- Maps grounding, URL context tools

**Unique weaknesses:**
- Gemini-first optimization can bias behavior
- Newer framework with smaller community
- Less educational content available compared to LangGraph
- Langfuse integration is OTEL-passthrough only (not first-class), but works well via `@observe` wrappers as this repo demonstrates
- Async event-generator runner is less ergonomic than `agent.run(...)` — this repo wraps it in `run_adk_agent_sync` (see `labs/_lab_common.py`)

---

### 2.6 Anthropic Claude Agent SDK

| Dimension | Details |
|-----------|---------|
| **Creator** | Anthropic |
| **Current version** | v0.1.54 (April 2026) |
| **GitHub stars** | ~6,100 |
| **License** | MIT |
| **Languages** | Python, TypeScript/JavaScript (npm) |

**Core philosophy:** Deep integration with Claude's capabilities including tool use, computer use, MCP, and Agent Skills. The SDK wraps Claude Code's agentic capabilities for programmatic use.

**Supported architecture patterns:**
- Tool use: First-class, deeply integrated with Claude's native tool calling
- Orchestration loops: Built-in agent loop
- Multi-agent: Via orchestration and MCP
- Computer use: Unique capability for UI automation

**Ease of learning:** Early stage; documentation is improving. The SDK bundles Claude Code CLI which adds complexity. Relatively new (March 2025).

**Code complexity:**
- Simple agent: ~15-20 lines
- The SDK is focused on Claude-specific capabilities rather than generic patterns

**LLM provider flexibility:** **Claude-only.** This is not a general-purpose agent framework -- it is specifically for building Claude-powered agents.

**Observability:**
- Built-in tracing
- MCP tracing support
- Langfuse integration via general OTEL or `@observe()` decorator

**Production readiness:** Emerging. Active development (v0.1.x suggests pre-1.0).

**Unique strengths:**
- Deepest Claude integration possible
- Computer use capability (unique)
- Agent Skills system for extending capabilities
- Structured outputs with validation

**Unique weaknesses:**
- **Claude-only** -- not suitable as a general educational framework
- Pre-1.0 with rapid API changes
- Small community
- Does not demonstrate architecture patterns generically
- Not suitable for comparing patterns across providers

---

### 2.7 Semantic Kernel (Microsoft)

| Dimension | Details |
|-----------|---------|
| **Creator** | Microsoft |
| **Current version** | v1.45 (.NET), v1.27 (Python) |
| **GitHub stars** | ~22,000+ (microsoft/semantic-kernel) |
| **License** | MIT |
| **Languages** | .NET (C#), Python, Java |

**Core philosophy:** Lightweight SDK for AI plugin-based integration. Automatic orchestration via planner. Being subsumed into Microsoft Agent Framework (considered "Semantic Kernel v2.0").

**Supported architecture patterns:**
- Prompt chaining: Function pipeline
- Routing: Planner-based orchestration
- Tool use: Plugin/skill system
- Multi-agent: Via Agent Framework layer
- Planning: Stepwise and sequential planners

**Ease of learning:** Enterprise-focused. Requires understanding the plugin/skill model. .NET-first design means Python API feels secondary.

**Code complexity:**
- Simple agent: ~30-40 lines
- Enterprise-grade with formal planner abstractions
- More boilerplate than Python-first frameworks

**LLM provider flexibility:** Good. Connectors for OpenAI, Azure OpenAI, Anthropic, Google, Hugging Face.

**Observability:**
- Azure Monitor integration
- OTEL support via Microsoft Agent Framework
- No first-class Langfuse integration

**Production readiness:** Yes. Powers Microsoft 365 Copilot and Bing.

**Unique strengths:**
- Enterprise .NET ecosystem
- Powers Microsoft's own products
- Strong Azure integration
- Contextual function selection

**Unique weaknesses:**
- .NET-first; Python is secondary
- Framework in transition to Microsoft Agent Framework
- Not Pythonic; feels enterprise-heavy for educational use
- Plugin/skill model adds abstraction that hides patterns
- Limited educational content for agent patterns

---

### 2.8 Pydantic AI

| Dimension | Details |
|-----------|---------|
| **Creator** | Pydantic team (Samuel Colvin) |
| **Current version** | v1.74.0 (March 2026); V1 stable since September 2025 |
| **GitHub stars** | ~16,000 |
| **License** | MIT |
| **Languages** | Python |

**Core philosophy:** Type-safe AI agents "the Pydantic way." Minimal magic, transparent execution, dependency injection, and validated outputs. Built by the team whose validation layer underpins OpenAI SDK, Anthropic SDK, LangChain, LlamaIndex, CrewAI, and Google ADK.

**Supported architecture patterns:**
- Prompt chaining: Sequential agent runs with validated outputs
- Routing: LLM-based or classifier-based routing with type-safe dispatch
- Parallelization: Orchestrator-worker pattern with async
- ReAct: Agent loop with tool calling (implicit ReAct)
- Planning: Deep agents with planning and progress tracking
- Multi-agent (supervisor): Agent delegation via tools
- Multi-agent (peer-to-peer): Programmatic hand-off between agents
- Evaluator-optimizer: Retry with validation + feedback loops
- Tool use: `@agent.tool` decorator with RunContext
- Human-in-the-loop: Via deep agents
- Graph-based control flow: Pydantic Graph for complex state machines

**Ease of learning:** Good for Python developers. Requires understanding type hints and dependency injection. Excellent documentation with cookbook-style tutorials. Not beginner-beginner friendly (type system knowledge helps).

**Code complexity:**
- Simple agent: ~15-20 lines
- Routing workflow: ~25-30 lines
- Multi-agent delegation: ~40-60 lines
- Minimal boilerplate; code reads like standard Python with type annotations

**LLM provider flexibility:** **Best-in-class.** 25+ providers: OpenAI, Anthropic, Gemini, DeepSeek, Grok, Cohere, Mistral, Perplexity, Azure AI Foundry, Amazon Bedrock, Google Vertex AI, Ollama, LiteLLM, Groq, OpenRouter, Together AI.

**Observability:**
- `Agent.instrument_all()` for automatic OTEL tracing
- **First-class Langfuse integration** via OTEL
- Native Pydantic Logfire integration
- Captures LLM calls, tools, per-agent traces

**Production readiness:** Yes. V1 API stability guarantee. Composable capabilities architecture.

**Unique strengths:**
- **Most transparent framework** -- no magic, every step visible in code
- Type safety catches errors at write-time, not runtime
- Broadest LLM provider support
- Validated structured outputs (uniquely robust via Pydantic)
- Dependency injection makes testing trivial
- Community tutorials covering all major agentic patterns explicitly (prompt chaining, routing, parallelization, orchestrator-workers)
- The Pydantic team's validation layer is the foundation of most other frameworks

**Unique weaknesses:**
- Smaller community than LangGraph or CrewAI
- No built-in graph visualization (LangGraph has this)
- Requires comfort with Python type system
- Less educational course content than LangGraph (no Coursera/Udemy ecosystem yet)
- Graph-based patterns require separate Pydantic Graph library

---

### 2.9 smolagents (HuggingFace)

| Dimension | Details |
|-----------|---------|
| **Creator** | Hugging Face |
| **Current version** | Active development (March 2026) |
| **GitHub stars** | ~26,300 |
| **License** | Apache 2.0 |
| **Languages** | Python |

**Core philosophy:** "A barebones library for agents that think in code." The entire agent logic fits in ~1,000 lines. Code-as-action: agents write and execute Python code rather than generating JSON tool calls.

**Supported architecture patterns:**
- Tool use: CodeAgent writes Python to call tools; ToolCallingAgent uses JSON
- ReAct: Built into the agent loop (thought -> code -> observation)
- Multi-agent: ManagedAgent for delegation
- Routing: Via code execution (natural Python conditionals)
- Parallelization: Via Python code (asyncio, threading)

**Ease of learning:** **Most beginner-friendly.** Build an agent in <30 lines. The entire framework source is readable in an afternoon. Minimal concepts to learn.

**Code complexity:**
- Simple agent: ~5-10 lines
- Multi-step agent: ~15-20 lines
- Minimal boilerplate; feels like writing plain Python

**LLM provider flexibility:** Good. HuggingFace Inference API, local transformers, OpenAI, Anthropic, DeepSeek, any provider via LiteLLM.

**Observability:**
- `SmolagentsInstrumentor` for OTEL tracing
- Langfuse integration via OTEL
- Built-in verbose logging

**Production readiness:** Moderate. Sandboxing support (E2B, Docker, Pyodide). Not enterprise-focused.

**Unique strengths:**
- **Students can read the entire framework source** (~1,000 lines)
- Code-as-action paradigm demonstrates what agent actions really are
- Agents share tools via HuggingFace Hub
- CLI tools for zero-boilerplate agent running
- Gradio Spaces integration for quick demos

**Unique weaknesses:**
- Limited architecture pattern support beyond CodeAgent
- No graph-based orchestration
- No formal planning agent support
- No supervisor/hierarchical patterns
- Less structured for complex multi-agent systems
- Code execution introduces security considerations

---

### 2.10 LlamaIndex Workflows

| Dimension | Details |
|-----------|---------|
| **Creator** | LlamaIndex (Jerry Liu) |
| **Current version** | Workflows 1.0; Python SDK active development |
| **GitHub stars** | ~46,100 (llama_index overall) |
| **License** | MIT |
| **Languages** | Python, TypeScript |

**Core philosophy:** Data-centric framework. Excels at ingestion, indexing, and querying from diverse sources. Workflows add event-driven agent orchestration on top of the RAG foundation.

**Supported architecture patterns:**
- Prompt chaining: Workflow steps
- Routing: Event-driven routing
- Parallelization: Async workflow steps
- RAG: **Best-in-class** -- the core strength
- Tool use: Function tools
- Multi-agent: Agent workflows with ACP integration

**Ease of learning:** Good. High-level APIs for beginners, low-level APIs for experts. Workflow Debugger provides visual inspection.

**Code complexity:**
- Simple RAG agent: ~20-30 lines
- Workflow: ~40-60 lines

**LLM provider flexibility:** Good. Multiple LLM providers through flexible query interfaces.

**Observability:**
- `LlamaIndexInstrumentor` for OTEL tracing
- Langfuse integration well-documented
- Built-in Workflow Debugger

**Production readiness:** Yes. LlamaCloud for enterprise deployment.

**Unique strengths:**
- **Best RAG framework** -- superior multi-document performance
- Pre-built document agent templates
- ACP (Agent Client Protocol) integration
- Multiple indexing strategies (vector, tree, keyword, knowledge graph)

**Unique weaknesses:**
- RAG-centric; agent patterns beyond retrieval feel bolted on
- Limited multi-agent architecture support
- Not the right tool for teaching non-RAG agentic patterns
- Narrow focus on search/retrieval use cases

---

### 2.11 Strands Agents SDK (AWS)

| Dimension | Details |
|-----------|---------|
| **Creator** | AWS |
| **Current version** | Active development (2026); 14M+ downloads |
| **GitHub stars** | ~7,000+ |
| **License** | Apache 2.0 |
| **Languages** | Python, TypeScript |

**Core philosophy:** Model-first design. The foundation model is the core intelligence. Simplifies agent development by embracing model capabilities for planning, chaining, tool calling, and reflection. Deep AWS service integration.

**Supported architecture patterns:**
- Tool use: First-class with Bedrock integration
- ReAct: Model-driven reasoning + acting
- Multi-agent: Swarm, Graph, and Workflow patterns
- Parallelization: Via async patterns
- Planning: Model-driven decomposition

**Ease of learning:** Good for AWS users. Clear documentation. "A few lines of code" for basic agents.

**Code complexity:**
- Simple agent: ~10-15 lines
- Multi-agent: ~40-60 lines

**LLM provider flexibility:** Model-agnostic. Amazon Bedrock, Anthropic, OpenAI, Ollama via LiteLLM.

**Observability:**
- **First-class OpenTelemetry tracing**
- **Excellent Langfuse integration** -- documented by both AWS and Langfuse teams
- Amazon Bedrock AgentCore observability

**Production readiness:** Yes. Enterprise AWS integration. AgentCore for managed deployment.

**Unique strengths:**
- Best AWS ecosystem integration
- Excellent Langfuse documentation (cookbook, blog posts, official guides)
- Strands Labs for experimental features (robotics, AI functions, steering)
- Long-running tasks (up to 8 hours)

**Unique weaknesses:**
- AWS-centric; may feel vendor-locked
- Newer framework with smaller community
- Less educational content available
- Not ideal for provider-agnostic teaching

---

### 2.12 Agno

| Dimension | Details |
|-----------|---------|
| **Creator** | Agno AGI |
| **Current version** | v2.5.13 (March 2026) |
| **GitHub stars** | ~39,100 |
| **License** | Apache 2.0 |
| **Languages** | Python |

**Core philosophy:** High-performance agent framework with AgentOS control plane. Focuses on speed and production deployment. Agents, teams, and workflows with memory, knowledge, and guardrails.

**Supported architecture patterns:**
- Tool use: 100+ integrations
- Multi-agent: Teams with coordination
- Memory: User memories, session memories, knowledge bases
- Human-in-the-loop: Built-in HITL workflows
- ReAct: Agent reasoning loop

**Ease of learning:** Good. Clean API. Faster instantiation than competitors.

**Code complexity:**
- Simple agent: ~10-15 lines
- Team: ~30-50 lines

**LLM provider flexibility:** Good. 23+ providers including OpenAI, Anthropic, Gemini.

**Observability:**
- AgentOS monitoring
- OTEL support
- Langfuse integration possible via OTEL

**Production readiness:** Yes. AgentOS for enterprise deployment.

**Unique strengths:**
- **Fastest instantiation** -- 529x faster than LangGraph, 57x faster than Pydantic AI
- Built-in memory system (you own the data)
- AgentOS control plane for production management

**Unique weaknesses:**
- Performance focus is less relevant for educational labs
- Architecture patterns are not as explicitly visible as Pydantic AI or LangGraph
- Less transparent -- more "batteries included" than "see how it works"
- Less Langfuse documentation

---

## 3. Architecture Pattern Coverage Matrix

![Pattern Coverage Matrix](images/framework-pattern-coverage.svg)

How well does each framework **natively support** and **make visible** each target architecture pattern?

Rating scale: **Native** = built-in, first-class | **Possible** = achievable with custom code | **Limited** = awkward or partial | **None** = not supported

| Pattern | Pydantic AI | LangGraph | OpenAI Agents | CrewAI | smolagents | Google ADK | AutoGen | Strands | Agno |
|---------|------------|-----------|--------------|--------|-----------|------------|---------|---------|------|
| **Prompt Chaining** | Native | Native | Native | Native | Possible | Native (Sequential) | Native | Possible | Possible |
| **Routing** | Native | Native (conditional edges) | Native (handoffs) | Possible | Possible (code) | Native (LLM routing) | Native (Selector) | Possible | Possible |
| **Parallelization** | Native (async) | Native (Send) | Possible (asyncio) | Native | Possible (code) | Native (Parallel) | Native (async) | Possible | Possible |
| **ReAct** | Native (agent loop) | Native (create_react_agent) | Native (implicit) | Limited (hidden) | Native (CodeAgent) | Native | Native | Native | Native |
| **Planning** | Native (deep agents) | Native (custom graph) | Limited | Limited | Limited | Possible | Possible | Native (model) | Possible |
| **Multi-agent Supervisor** | Native (delegation) | Native (first-class) | Possible | Native (hierarchical) | Limited | Native (coordinator) | Native (orchestrator) | Native | Native (teams) |
| **Multi-agent Peer-to-Peer** | Native (hand-off) | Native (swarm) | Native (handoffs) | Native (collaborative) | Native (ManagedAgent) | Native | Native (GroupChat) | Native (swarm) | Native |
| **Evaluator-Optimizer** | Native (retry+feedback) | Native (graph cycles) | Possible | Possible (flows) | Possible | Possible | Possible | Possible | Possible |
| **Tool Use** | Native | Native | Native | Native | Native | Native | Native | Native | Native |

### Pattern Visibility Score (How well students can see the pattern working)

![Transparency Ranking](images/framework-transparency-ranking.svg)

| Framework | Transparency | Reasoning |
|-----------|-------------|-----------|
| **Pydantic AI** | 9/10 | Plain Python with type annotations; no magic; every step is a function |
| **smolagents** | 9/10 | ~1,000 lines of source; code-as-action shows exactly what agents do |
| **LangGraph** | 8/10 | Graph structure makes flow explicit; state transitions visible; some LangChain abstraction |
| **OpenAI Agents SDK** | 7/10 | Simple but agent loop internals hidden; handoffs are very clear |
| **Google ADK** | 7/10 | Agent type hierarchy is logical; Developer UI helps; some Google-specific abstraction |
| **Strands** | 6/10 | Model-first means the model decides; less developer visibility into the why |
| **AutoGen** | 6/10 | Conversation-based; can be hard to trace why an agent spoke |
| **CrewAI** | 5/10 | Role/task metaphor hides orchestration mechanics; good for demos, bad for learning internals |
| **Agno** | 5/10 | Performance-optimized; abstracts away details |

---

## 4. Langfuse Integration Comparison

![Langfuse Integration Comparison](images/framework-langfuse-integration.svg)

| Framework | Integration Method | Quality | Auto-Captured | Documentation |
|-----------|-------------------|---------|---------------|---------------|
| **LangGraph** | `CallbackHandler` (LangChain callback) | Excellent | LLM calls, tools, retrievers, nested spans | Cookbook, guides |
| **Pydantic AI** | `Agent.instrument_all()` (native OTEL) | Excellent | LLM calls, tools, per-agent traces | Official docs, cookbook |
| **OpenAI Agents SDK** | `OpenAIAgentsInstrumentor` (OTEL) | Excellent | Agent spans, tools, handoffs, LLM calls | Cookbook, OpenAI cookbook |
| **CrewAI** | `CrewAIInstrumentor` (OTEL) | Good | Agent execution, tasks, LLM calls | Official docs |
| **Strands Agents** | Native OTEL export | Excellent | Full execution path, API calls, model responses | AWS blog, Langfuse cookbook, official guides |
| **smolagents** | `SmolagentsInstrumentor` (OTEL) | Good | Agent steps, tool calls | Mentioned in docs |
| **LlamaIndex** | `LlamaIndexInstrumentor` (OTEL) | Good | LLM calls, retrievers | Cookbook |
| **Google ADK** | OTEL passthrough | Basic | Manual instrumentation needed | Not documented |
| **AutoGen** | OTEL passthrough | Basic | Manual instrumentation needed | Not documented |
| **Semantic Kernel** | OTEL passthrough | Basic | Manual instrumentation needed | Not documented |
| **Agno** | OTEL passthrough | Basic | Manual instrumentation needed | Not documented |
| **Claude Agent SDK** | `@observe()` decorator | Basic | Manual instrumentation needed | Not documented |

### Best Langfuse Integration (Ranked)

1. **LangGraph** -- Most mature, callback-based, deeply tested
2. **Pydantic AI** -- Cleanest OTEL integration, one-line setup
3. **Strands Agents** -- Official AWS + Langfuse collaboration
4. **OpenAI Agents SDK** -- Well-documented with evaluation cookbook
5. **CrewAI** -- Good OTEL integration

---

## 5. Community & Ecosystem Metrics

![Ecosystem Comparison](images/framework-ecosystem-comparison.svg)

| Framework | GitHub Stars | PyPI Downloads | Courses | Active Development | Commit Recency |
|-----------|-------------|---------------|---------|-------------------|---------------|
| **AutoGen** | ~52,900 | High | Moderate | Transitioning to MS Agent Framework | Active |
| **CrewAI** | ~46,900 | Very High | Moderate | Very Active | March 2026 |
| **LlamaIndex** | ~46,100 | Very High | Moderate | Very Active | March 2026 |
| **Agno** | ~39,100 | High | Low | Very Active | March 2026 |
| **LangGraph** | ~28,100 | High | **200+ courses** | Very Active | March 2026 |
| **smolagents** | ~26,300 | Moderate | Low-Moderate | Very Active | March 2026 |
| **Semantic Kernel** | ~22,000 | Moderate (.NET high) | Moderate | Transitioning to MS Agent Framework | Active |
| **OpenAI Agents SDK** | ~20,500 | High | Moderate | Active | March 2026 |
| **Google ADK** | ~17,200 | Growing | Low | Very Active | March 2026 |
| **Pydantic AI** | ~16,000 | Growing Fast | Low-Moderate | Very Active | March 2026 |
| **Strands Agents** | ~7,000 | 14M+ downloads | Low | Active | March 2026 |
| **Claude Agent SDK** | ~6,100 | Growing | Low | Active | April 2026 |

**Note:** GitHub stars do not perfectly correlate with adoption or quality. AutoGen's high star count reflects historical accumulation; the framework is now in maintenance mode. Download rates and commit activity are better indicators of current momentum.

---

## 6. Educational Suitability Analysis

### Which framework is most commonly used in educational/teaching contexts?

**LangGraph** dominates educational content with 200+ courses on Coursera, Udemy, DataCamp, and Udacity. It is used in:
- IBM's Coursera course on Agentic AI
- Harrison Chase's (LangChain founder) agent-building courses
- DataCamp's multi-agent systems course
- Udacity's AI Agents program
- Multiple university-adjacent bootcamps

**AutoGen** has historical presence in academic settings and Microsoft Research publications.

**CrewAI** is popular in YouTube tutorials and blog posts for its quick-to-demo nature.

### Which framework best demonstrates patterns with minimal abstraction?

**Tier 1 -- Maximum transparency:**
- **smolagents**: ~1,000 lines of source code. Students can literally read the entire framework. The CodeAgent shows exactly how an agent decides what to do and executes actions. Best for answering "what IS an agent?"
- **Pydantic AI**: No magic. Every step is a typed Python function. Dependency injection makes the data flow explicit. Tutorials exist for prompt chaining, routing, parallelization, and orchestrator-workers as distinct, visible patterns.

**Tier 2 -- High transparency with some abstraction:**
- **LangGraph**: The graph structure makes control flow explicit and visual (literally draw the graph). State transitions are visible. Some LangChain abstraction layer between you and the LLM.
- **OpenAI Agents SDK**: Very simple API. Handoff pattern is crystal clear. But the internal agent loop is opaque.

**Tier 3 -- Significant abstraction:**
- **CrewAI**: The role/task/crew metaphor is great for demos but hides how routing, planning, and orchestration actually work.
- **Google ADK**: Clean but introduces Google-specific concepts.

### Which frameworks have the best Langfuse integration?

See Section 4 above. Top 3: **LangGraph**, **Pydantic AI**, **Strands Agents**.

### Recent benchmark comparisons (2025-2026)

A 2,000-run benchmark (5 tasks, 100 runs each per framework) found:
- **LangGraph** delivers the **lowest latency and token usage** across all tasks
- **LangChain** (non-graph) has the highest latency and token usage
- **CrewAI** offers the fastest prototyping speed but higher per-run costs
- **Agno** claims 529x faster instantiation than LangGraph (but instantiation speed is not the bottleneck in educational settings)

---

## 7. Benchmark & Performance Data

### Latency & Token Efficiency (2025-2026 Benchmark)

| Metric | LangGraph | CrewAI | OpenAI Agents | Pydantic AI |
|--------|-----------|--------|--------------|-------------|
| **Relative Latency** | Lowest | Moderate | Low | Low |
| **Token Usage** | Lowest | High | Low-Moderate | Low |
| **Setup Time** | High (graph design) | Low (30 lines) | Very Low | Low-Moderate |
| **Pattern Flexibility** | Highest | Low (constrained) | Moderate | High |

### Langfuse Observability Overhead

Langfuse adds ~15% overhead to execution time -- a reasonable trade-off for the visibility it provides. All OTEL-based integrations perform similarly.

---

## 8. Decision Framework for Lab Selection

![Framework Decision Tree](images/framework-decision-tree.svg)

### Decision Tree for Choosing a Framework per Lab

![Decision Tree for Choosing a Framework per Lab](images/framework-lab-decision-tree.svg)

### Lab-to-Framework Mapping

Labs 1-7 are implemented in `labs/` with all 3 frameworks. See [Labs Guide](labs-guide.md) for details.

| Lab Topic | Primary Framework | Alternative | Implementation |
|-----------|------------------|-------------|----------------|
| **Lab 1: Pipeline Chain** | Pydantic AI | LangGraph | `labs/lab01_pipeline_chain/` |
| **Lab 2: Router** | Pydantic AI | LangGraph (conditional edges) | `labs/lab02_router/` |
| **Lab 3: Parallelization** | Pydantic AI (async) | LangGraph (fan-out/fan-in) | `labs/lab03_parallelization/` |
| **Lab 4: Evaluator-Optimizer** | Pydantic AI (retry + validation) | LangGraph (graph cycles) | `labs/lab04_evaluator_optimizer/` |
| **Lab 5: Tool Use** | Pydantic AI | smolagents | `labs/lab05_tool_use/` |
| **Lab 6: ReAct Agent** | LangGraph (think-act cycle) | Pydantic AI (agent loop) | `labs/lab06_react_agent/` |
| **Lab 7: Planning Agent** | LangGraph (plan-execute graph) | Pydantic AI (deep agents) | `labs/lab07_planning_agent/` |
| Lab 8: Multi-Agent Supervisor | LangGraph (supervisor pattern) | Pydantic AI (delegation) | *planned* |
| Lab 9: Multi-Agent Peer-to-Peer | OpenAI Agents SDK (handoffs) | LangGraph (swarm) | *planned* |
| Lab 10: Agent Fundamentals | smolagents | (read the framework source) | *planned* |

---

## 9. Final Recommendation

### For Educational Labs Demonstrating Agentic Architecture Patterns

**Primary recommendation: Pydantic AI + LangGraph + smolagents**

This combination is recommended because:

**Pydantic AI (6 of 10 labs):**
- Most transparent framework -- students see exactly what happens, no magic
- Type safety catches errors at write-time, teaching good engineering practices
- Broadest LLM provider support (swap between OpenAI, Anthropic, Bedrock, Ollama without code changes)
- Excellent Langfuse OTEL integration (one-line setup: `Agent.instrument_all()`)
- Explicit tutorials exist for prompt chaining, routing, parallelization, and orchestrator-workers
- V1 API stability guarantee -- labs won't break with updates
- The validation layer of Pydantic is already the foundation of most other frameworks

**LangGraph (3 of 10 labs):**
- Graph visualization makes stateful patterns (ReAct, planning, supervisor) tangible
- Checkpointing lets students pause/inspect/resume agent execution
- Richest educational course ecosystem -- students have abundant supplementary material
- Best for complex patterns where explicit state management matters
- Excellent Langfuse integration via CallbackHandler

**smolagents (1 lab, plus supplementary):**
- Students can read the entire framework source (~1,000 lines)
- Perfect for the "how does an agent actually work?" foundational lesson
- Code-as-action paradigm demystifies what tool use really is
- Build an agent in <10 lines for instant gratification

### Why Not Other Frameworks?

| Framework | Why Not Primary | When To Consider |
|-----------|----------------|-----------------|
| **OpenAI Agents SDK** | OpenAI-centric; limited pattern coverage | Great for a supplementary handoff lab |
| **CrewAI** | Hides too much behind role/task metaphor | Quick demo for stakeholders, not for teaching internals |
| **Google ADK** | Gemini-first; smaller educational ecosystem | If targeting Google Cloud specifically |
| **AutoGen** | Framework in transition; confusing API landscape | Historical reference for conversation-based agents |
| **Strands Agents** | AWS-centric | If all labs target Bedrock |
| **Agno** | Performance focus irrelevant for education; abstracts patterns | Production deployment discussions |
| **Semantic Kernel** | .NET-first; enterprise-heavy | If teaching .NET developers |
| **LlamaIndex** | RAG-centric; limited agent pattern coverage | RAG-specific labs |
| **Claude Agent SDK** | Claude-only; pre-1.0 | Claude-specific integration demos |

### Key Implementation Notes

1. **All labs should use Langfuse for observability** -- it is the common thread across frameworks
2. **Use `@observe()` decorator** for custom Python code that wraps framework calls
3. **Pydantic AI's `Agent.instrument_all()`** provides the cleanest Langfuse setup
4. **LangGraph's `CallbackHandler`** provides the deepest trace detail
5. **Every lab should be runnable with at least 2 LLM providers** (e.g., OpenAI + Ollama) to demonstrate provider-agnosticism
6. **Start each lab with the simplest possible version**, then add complexity -- this mirrors Anthropic's design principle: "Begin with straightforward solutions; add complexity only when demonstrably beneficial"

---

## 10. Sources

### Framework Official Documentation
- [LangGraph](https://www.langchain.com/langgraph) | [GitHub](https://github.com/langchain-ai/langgraph)
- [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) | [GitHub](https://github.com/openai/openai-agents-python)
- [CrewAI](https://docs.crewai.com/) | [GitHub](https://github.com/crewAIInc/crewAI)
- [AutoGen](https://microsoft.github.io/autogen/) | [GitHub](https://github.com/microsoft/autogen)
- [Google ADK](https://google.github.io/adk-docs/) | [GitHub](https://github.com/google/adk-python)
- [Claude Agent SDK](https://platform.claude.com/docs/en/agent-sdk/overview) | [GitHub](https://github.com/anthropics/claude-agent-sdk-python)
- [Semantic Kernel](https://learn.microsoft.com/en-us/semantic-kernel/) | [GitHub](https://github.com/microsoft/semantic-kernel)
- [Pydantic AI](https://ai.pydantic.dev/) | [GitHub](https://github.com/pydantic/pydantic-ai)
- [smolagents](https://huggingface.co/docs/smolagents/index) | [GitHub](https://github.com/huggingface/smolagents)
- [LlamaIndex](https://www.llamaindex.ai/) | [GitHub](https://github.com/run-llama/llama_index)
- [Strands Agents](https://strandsagents.com/) | [GitHub (AWS)](https://aws.amazon.com/blogs/opensource/introducing-strands-agents-an-open-source-ai-agents-sdk/)
- [Agno](https://docs.agno.com/) | [GitHub](https://github.com/agno-agi/agno)

### Comparison Articles & Benchmarks
- [Langfuse: Comparing Open-Source AI Agent Frameworks](https://langfuse.com/blog/2025-03-19-ai-agent-comparison)
- [Turing: A Detailed Comparison of Top 6 AI Agent Frameworks in 2026](https://www.turing.com/resources/ai-agent-frameworks)
- [SoftmaxData: Definitive Guide to Agentic Frameworks in 2026](https://softmaxdata.com/blog/definitive-guide-to-agentic-frameworks-in-2026-langgraph-crewai-ag2-openai-and-more/)
- [Intuz: Top 5 AI Agent Frameworks 2026](https://www.intuz.com/blog/top-5-ai-agent-frameworks-2025)
- [Agentailor: Top 10 Most Starred AI Agent Frameworks on GitHub 2026](https://blog.agentailor.com/posts/top-ai-agent-frameworks-github-2026)
- [AIMultiple: Top 5 Open-Source Agentic AI Frameworks in 2026](https://aimultiple.com/agentic-frameworks)
- [Instaclustr: Agentic AI Frameworks Top 10 Options in 2026](https://www.instaclustr.com/education/agentic-ai/agentic-ai-frameworks-top-10-options-in-2026/)
- [Rhesis AI: How to Pick an Agentic Framework in 2026](https://rhesis.ai/post/picking-agentic-framework-2026)
- [AI Haven: Best Open Source AI Agent Frameworks 2026](https://aihaven.com/guides/best-open-source-ai-agent-frameworks-2026/)
- [Calmops: AI Agent Frameworks & SDKs Complete Comparison 2026](https://calmops.com/ai/ai-agent-frameworks-sdk-comparison/)

### Pydantic AI Pattern Tutorials
- [Prompt Chaining with Pydantic AI](https://dylancastillo.co/til/prompt-chaining-pydantic-ai.html)
- [Routing Workflow with Pydantic AI](https://dylancastillo.co/til/routing-pydantic-ai.html)
- [Parallelization and Orchestrator-Workers with Pydantic AI](https://dylancastillo.co/til/parallelization-orchestrator-workers-pydantic-ai.html)
- [Pydantic AI Multi-Agent Applications](https://ai.pydantic.dev/multi-agent-applications/)

### Langfuse Integration Guides
- [Langfuse: LangChain/LangGraph Integration](https://langfuse.com/integrations/frameworks/langchain)
- [Langfuse: OpenAI Agents Integration](https://langfuse.com/integrations/frameworks/openai-agents)
- [Langfuse: Pydantic AI Integration](https://langfuse.com/integrations/frameworks/pydantic-ai)
- [Langfuse: CrewAI Integration](https://langfuse.com/integrations/frameworks/crewai)
- [Langfuse: LlamaIndex Integration](https://langfuse.com/integrations/frameworks/llamaindex)
- [Langfuse: Strands Agents Integration](https://langfuse.com/integrations/frameworks/strands-agents)
- [Langfuse: Amazon Bedrock AgentCore](https://langfuse.com/integrations/frameworks/amazon-agentcore)
- [AWS Blog: AgentCore Observability with Langfuse](https://aws.amazon.com/blogs/machine-learning/amazon-bedrock-agentcore-observability-with-langfuse/)

### Educational Courses
- [Coursera: Agentic AI with LangChain and LangGraph (IBM)](https://www.coursera.org/learn/agentic-ai-with-langchain-and-langgraph)
- [Coursera: AI Agents in LangGraph](https://www.coursera.org/projects/ai-agents-in-langgraph)
- [Udacity: AI Agents with LangChain and LangGraph](https://www.udacity.com/course/ai-agents-with-langchain-and-langgraph--cd13764)
- [Udacity: Agentic AI Nanodegree](https://www.udacity.com/course/agentic-ai--nd900)
- [DataCamp: Multi-Agent Systems with LangGraph](https://www.datacamp.com/courses/multi-agent-systems-with-langgraph)

### Community & Market Data
- [Stack Overflow Developer Survey 2025](https://stackoverflow.blog/2025/12/29/developers-remain-willing-but-reluctant-to-use-ai-the-2025-developer-survey-results-are-here/)
- [Microsoft Agent Framework Overview](https://learn.microsoft.com/en-us/agent-framework/overview/)
- [Microsoft: Semantic Kernel + AutoGen Convergence](https://visualstudiomagazine.com/articles/2025/10/01/semantic-kernel-autogen--open-source-microsoft-agent-framework.aspx)
- [AWS: Strands Agents Technical Deep Dive](https://aws.amazon.com/blogs/machine-learning/strands-agents-sdk-a-technical-deep-dive-into-agent-architectures-and-observability/)
- [Google: Multi-Agent Patterns in ADK](https://developers.googleblog.com/developers-guide-to-multi-agent-patterns-in-adk/)
- [mem0: OpenAI Agents SDK Review](https://mem0.ai/blog/openai-agents-sdk-review)
- [Pydantic AI Decision Crafters Profile](https://www.decisioncrafters.com/pydanticai-type-safe-ai-agent-framework-with-16k-github-stars/)
- [smolagents Decision Crafters Profile](https://www.decisioncrafters.com/smolagents-build-powerful-ai-agents-in-1-000-lines-of-code-with-26-3k-github-stars/)
