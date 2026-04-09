#!/usr/bin/env python3
"""Generate the A2A (Agent-to-Agent) Protocol Deep Dive presentation."""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# -- Color palette --
BG_DARK = RGBColor(0x1A, 0x1A, 0x2E)
BG_CARD = RGBColor(0x25, 0x25, 0x40)
ACCENT = RGBColor(0x6C, 0x5C, 0xE7)
ACCENT_LIGHT = RGBColor(0xA2, 0x9B, 0xFE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GRAY = RGBColor(0xB0, 0xB0, 0xC0)
GREEN = RGBColor(0x00, 0xD2, 0xB4)
ORANGE = RGBColor(0xFD, 0x79, 0x44)
YELLOW = RGBColor(0xFD, 0xCB, 0x6E)
BLUE = RGBColor(0x60, 0xA5, 0xFA)
PURPLE = RGBColor(0xA7, 0x8B, 0xFA)
TEAL = RGBColor(0x6E, 0xE7, 0xB7)
RED_LIGHT = RGBColor(0xFC, 0x84, 0x84)


def add_bg(slide):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG_DARK


def tb(slide, left, top, width, height, text, size=18, color=WHITE, bold=False,
       align=PP_ALIGN.LEFT):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = "Segoe UI"
    p.alignment = align
    return tf


def bullets(slide, left, top, width, height, items, size=16, color=GRAY):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.font.name = "Segoe UI"
        p.space_after = Pt(6)
    return tf


def card(slide, left, top, width, height, color=BG_CARD):
    s = slide.shapes.add_shape(1, Inches(left), Inches(top), Inches(width), Inches(height))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    s.shadow.inherit = False
    return s


# =====================================================================
# SLIDE 1 -- Title
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 1, 1.5, 11.3, 1, "Agent-to-Agent (A2A) Protocol", 44, WHITE, True, PP_ALIGN.CENTER)
tb(s, 1, 2.8, 11.3, 0.6, "Deep Dive", 40, ACCENT_LIGHT, True, PP_ALIGN.CENTER)
tb(s, 1, 3.8, 11.3, 0.5, "Connecting agents to agents for collaborative task execution", 22, GRAY, False, PP_ALIGN.CENTER)
tb(s, 1, 5.0, 11.3, 0.5, "Google Open Protocol  |  Labs 12-14  |  FastAPI A2A Server  |  Langfuse Observability", 18, GREEN, False, PP_ALIGN.CENTER)
tb(s, 1, 6.0, 11.3, 0.5, "A2A complements MCP: MCP connects agents to tools, A2A connects agents to agents", 14, GRAY, False, PP_ALIGN.CENTER)

# =====================================================================
# SLIDE 2 -- What is A2A
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "What is A2A?", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Google's open protocol for agent-to-agent interoperability", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 6.0, 2.4, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 5.6, 0.4, "The Problem", 22, ORANGE, True)
bullets(s, 0.7, 2.1, 5.6, 1.7, [
    "  Agents built with different frameworks cannot talk to each other",
    "  No standard way for agents to discover capabilities",
    "  No standard task lifecycle across agent boundaries",
    "  MCP solves tool access, but not agent-to-agent collaboration",
], 14)

card(s, 6.8, 1.5, 6.0, 2.4, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 7.0, 1.6, 5.6, 0.4, "The Solution: A2A", 22, GREEN, True)
bullets(s, 7.0, 2.1, 5.6, 1.7, [
    "  Open protocol: JSON over HTTP, framework-agnostic",
    "  Agent Cards: self-describing capability discovery",
    "  Task lifecycle: submitted > working > completed/failed",
    "  Artifacts: structured results returned to callers",
], 14)

card(s, 0.5, 4.2, 12.3, 2.6, BG_CARD)
tb(s, 0.7, 4.3, 11.9, 0.4, "A2A vs MCP -- Complementary Protocols", 22, YELLOW, True)
bullets(s, 0.7, 4.8, 5.8, 1.9, [
    "  MCP (Model Context Protocol)",
    "    Connects agents to tools and data sources",
    "    Tool definitions + invocation over JSON-RPC",
    "    Single agent consumes external capabilities",
], 14)
bullets(s, 6.8, 4.8, 5.8, 1.9, [
    "  A2A (Agent-to-Agent)",
    "    Connects agents to other agents",
    "    Task delegation + artifact exchange over HTTP",
    "    Multiple agents collaborate on complex work",
], 14)

# =====================================================================
# SLIDE 3 -- Core Concepts
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Core A2A Concepts", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Three building blocks: Agent Cards, Tasks, and Artifacts", 18, ACCENT_LIGHT)

# Agent Cards
card(s, 0.5, 1.5, 3.9, 5.2, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 3.5, 0.5, "Agent Cards", 24, BLUE, True, PP_ALIGN.CENTER)
tb(s, 0.7, 2.1, 3.5, 0.3, "Capability Discovery", 14, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 0.7, 2.5, 3.5, 4.0, [
    "  JSON metadata describing an agent",
    "  Name, description, capabilities[]",
    "  Served at /.well-known/agent.json",
    "  Enables dynamic registration",
    "  Clients discover agents before",
    "  sending tasks",
    "",
    "  Like OpenAPI specs, but for agents",
], 14)

# Tasks
card(s, 4.7, 1.5, 3.9, 5.2, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 4.9, 1.6, 3.5, 0.5, "Tasks", 24, PURPLE, True, PP_ALIGN.CENTER)
tb(s, 4.9, 2.1, 3.5, 0.3, "Units of Work", 14, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 4.9, 2.5, 3.5, 4.0, [
    "  Central work unit in A2A",
    "  Lifecycle: submitted > working",
    "    > completed | failed",
    "  Contains input text + sender",
    "  Assigned to a specific agent",
    "  Synchronous execution in our",
    "  implementation",
    "",
    "  Like function calls between agents",
], 14)

# Artifacts
card(s, 8.9, 1.5, 3.9, 5.2, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 9.1, 1.6, 3.5, 0.5, "Artifacts", 24, GREEN, True, PP_ALIGN.CENTER)
tb(s, 9.1, 2.1, 3.5, 0.3, "Task Results", 14, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 9.1, 2.5, 3.5, 4.0, [
    "  Structured results from agents",
    "  Content + type + metadata",
    "  Returned inside TaskResponse",
    "  Can carry KB doc references",
    "  Metadata tracks agent name,",
    "  docs used, elapsed time",
    "",
    "  Like return values with provenance",
], 14)

# =====================================================================
# SLIDE 4 -- Agent Cards Detail
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Agent Cards", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "JSON metadata for capability discovery and dynamic registration", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 6.0, 4.5, BG_CARD)
tb(s, 0.7, 1.6, 5.6, 0.4, "AgentCard Dataclass", 22, BLUE, True)
bullets(s, 0.7, 2.1, 5.6, 3.7, [
    "  @dataclass",
    "  class AgentCard:",
    "      name: str",
    "      description: str",
    "      capabilities: list[str]",
    "      input_schema: dict = {}",
    "      output_schema: dict = {}",
    "      version: str = '1.0'",
    "      agent_id: str = uuid4()[:8]",
    "",
    "  def matches_capability(required):",
    "      # Fuzzy match on capability tags",
], 13, GREEN)

card(s, 6.8, 1.5, 6.0, 4.5, BG_CARD)
tb(s, 7.0, 1.6, 5.6, 0.4, "Registration Flow", 22, YELLOW, True)
bullets(s, 7.0, 2.1, 5.6, 3.7, [
    "  1. Lab script defines agent capabilities:",
    '     {"name": "researcher",',
    '      "description": "Technical research specialist",',
    '      "capabilities": ["research", "analysis"]}',
    "",
    "  2. POST /agents sends AgentRegistration",
    "     Server assigns agent_id, stores in registry",
    "",
    "  3. GET /agents returns all AgentCards",
    "     Client discovers who can do what",
    "",
    "  4. DELETE /agents clears between lab runs",
], 13, GRAY)

card(s, 0.5, 6.2, 12.3, 0.8, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 6.25, 12, 0.3, "Real A2A: agents serve cards at /.well-known/agent.json -- our project uses a central registry for simplicity", 14, GRAY, False, PP_ALIGN.CENTER)

# =====================================================================
# SLIDE 5 -- Task Lifecycle
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Task Lifecycle", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Every A2A task follows the same state machine: submitted > working > completed | failed", 18, ACCENT_LIGHT)

# State diagram as cards
card(s, 0.8, 1.7, 2.2, 1.0, RGBColor(0x2A, 0x2A, 0x55))
tb(s, 0.8, 1.8, 2.2, 0.5, "submitted", 20, BLUE, True, PP_ALIGN.CENTER)
tb(s, 0.8, 2.2, 2.2, 0.4, "Task received", 12, GRAY, False, PP_ALIGN.CENTER)

tb(s, 3.1, 2.1, 0.8, 0.4, ">>>", 20, ACCENT_LIGHT, True, PP_ALIGN.CENTER)

card(s, 4.0, 1.7, 2.2, 1.0, RGBColor(0x2A, 0x35, 0x1A))
tb(s, 4.0, 1.8, 2.2, 0.5, "working", 20, YELLOW, True, PP_ALIGN.CENTER)
tb(s, 4.0, 2.2, 2.2, 0.4, "KB search + LLM", 12, GRAY, False, PP_ALIGN.CENTER)

tb(s, 6.3, 2.1, 0.8, 0.4, ">>>", 20, ACCENT_LIGHT, True, PP_ALIGN.CENTER)

card(s, 7.2, 1.5, 2.2, 1.0, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 7.2, 1.6, 2.2, 0.5, "completed", 20, GREEN, True, PP_ALIGN.CENTER)
tb(s, 7.2, 2.0, 2.2, 0.4, "Artifacts returned", 12, GRAY, False, PP_ALIGN.CENTER)

card(s, 7.2, 2.7, 2.2, 0.8, RGBColor(0x45, 0x1A, 0x1A))
tb(s, 7.2, 2.8, 2.2, 0.4, "failed", 20, RED_LIGHT, True, PP_ALIGN.CENTER)
tb(s, 7.2, 3.15, 2.2, 0.3, "Error captured", 12, GRAY, False, PP_ALIGN.CENTER)

# Execution detail
card(s, 0.5, 3.8, 6.0, 3.2, BG_CARD)
tb(s, 0.7, 3.9, 5.6, 0.4, "Server-Side Execution (_execute_task)", 20, ORANGE, True)
bullets(s, 0.7, 4.4, 5.6, 2.4, [
    "  1. Look up agent by name (or fuzzy capability match)",
    "  2. search_kb(input_text) -- keyword search, top-3 docs",
    "  3. Build messages: system_prompt + user input + KB context",
    "  4. call_ollama(messages) -- LLM inference",
    "  5. Return TaskResponse with artifacts",
    "  6. On error: state='failed', error message captured",
    "  7. Langfuse: a2a-task (agent) > search-kb > call-ollama",
], 13)

card(s, 6.8, 3.8, 6.0, 3.2, BG_CARD)
tb(s, 7.0, 3.9, 5.6, 0.4, "Client-Side Usage (A2AClient)", 20, GREEN, True)
bullets(s, 7.0, 4.4, 5.6, 2.4, [
    "  a2a_client = A2AClient()  # default localhost:8003",
    "",
    "  # Register agents",
    "  a2a_client.register_agent(name, desc, caps, prompt)",
    "",
    "  # Discover agents",
    "  agents = a2a_client.discover_agents()",
    "",
    "  # Send task -- synchronous, returns TaskResponse",
    "  result = a2a_client.send_task(agent_name, input_text)",
    "  content = result['artifacts'][0]['content']",
], 13)

# =====================================================================
# SLIDE 6 -- Multi-Agent Topologies
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Multi-Agent Topologies", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Three patterns for organizing agent collaboration -- all implemented in Labs 12-14", 18, ACCENT_LIGHT)

# Supervisor (Lab 12)
card(s, 0.5, 1.5, 3.9, 5.2, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 3.5, 0.5, "Supervisor", 24, BLUE, True, PP_ALIGN.CENTER)
tb(s, 0.7, 2.1, 3.5, 0.3, "Lab 12 -- A2A Communication", 14, ACCENT_LIGHT, False, PP_ALIGN.CENTER)
bullets(s, 0.7, 2.5, 3.5, 4.0, [
    "  Central coordinator routes queries",
    "  to specialist agents",
    "",
    "  Flow:",
    "    Query > Analyze > Route",
    "    > Specialist executes",
    "    > Coordinator synthesizes",
    "",
    "  Best for: clear domains,",
    "  predictable routing rules",
], 14)

# Orchestrator-Worker (Lab 13)
card(s, 4.7, 1.5, 3.9, 5.2, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 4.9, 1.6, 3.5, 0.5, "Orchestrator-Worker", 22, PURPLE, True, PP_ALIGN.CENTER)
tb(s, 4.9, 2.1, 3.5, 0.3, "Lab 13 -- A2A Orchestrator", 14, ACCENT_LIGHT, False, PP_ALIGN.CENTER)
bullets(s, 4.9, 2.5, 3.5, 4.0, [
    "  Orchestrator decomposes tasks",
    "  into sub-tasks for workers",
    "",
    "  Flow:",
    "    Complex task > Decompose",
    "    > Spawn workers per sub-task",
    "    > Dispatch > Synthesize",
    "",
    "  Best for: complex tasks needing",
    "  dynamic breakdown",
], 14)

# Debate (Lab 14)
card(s, 8.9, 1.5, 3.9, 5.2, RGBColor(0x35, 0x2A, 0x1A))
tb(s, 9.1, 1.6, 3.5, 0.5, "Debate", 24, ORANGE, True, PP_ALIGN.CENTER)
tb(s, 9.1, 2.1, 3.5, 0.3, "Lab 14 -- A2A Debate", 14, ACCENT_LIGHT, False, PP_ALIGN.CENTER)
bullets(s, 9.1, 2.5, 3.5, 4.0, [
    "  Multiple perspective agents",
    "  argue, then a judge decides",
    "",
    "  Flow:",
    "    Topic > Register perspectives",
    "    > Each proposes argument",
    "    > Judge evaluates all",
    "    > Format verdict",
    "",
    "  Best for: nuanced topics,",
    "  reducing single-model bias",
], 14)

# =====================================================================
# SLIDE 7 -- Architecture in This Project
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "A2A in This Project -- Architecture", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Lab script (client) <-> A2A Server (FastAPI) <-> Ollama -- both report independently to Langfuse", 18, ACCENT_LIGHT)

# Lab Script box
card(s, 0.5, 1.7, 3.5, 4.5, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.8, 3.1, 0.5, "Lab Script", 22, BLUE, True, PP_ALIGN.CENTER)
tb(s, 0.7, 2.3, 3.1, 0.3, "(Client Side)", 14, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 0.7, 2.7, 3.1, 3.2, [
    "  Pydantic AI / LangGraph /",
    "  smolagents agent",
    "  A2AClient HTTP calls",
    "  Coordinator logic",
    "  @observe tracing",
    "  score_trace() scoring",
    "  Tags: lab-12, pydantic-ai",
], 13)

# Arrow
tb(s, 4.1, 3.4, 1.0, 0.4, ">>>", 24, ACCENT_LIGHT, True, PP_ALIGN.CENTER)
tb(s, 4.1, 3.9, 1.0, 0.3, "HTTP", 12, GRAY, False, PP_ALIGN.CENTER)

# A2A Server box
card(s, 5.0, 1.7, 3.5, 4.5, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 5.2, 1.8, 3.1, 0.5, "A2A Server", 22, PURPLE, True, PP_ALIGN.CENTER)
tb(s, 5.2, 2.3, 3.1, 0.3, "(Docker: port 8003)", 14, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 5.2, 2.7, 3.1, 3.2, [
    "  FastAPI + Uvicorn",
    "  Agent registry (in-memory)",
    "  14-doc knowledge base",
    "  search_kb() retriever",
    "  call_ollama() generation",
    "  @observe tracing",
    "  Tags: a2a-server, agent-name",
], 13)

# Arrow
tb(s, 8.6, 3.4, 1.0, 0.4, ">>>", 24, ACCENT_LIGHT, True, PP_ALIGN.CENTER)
tb(s, 8.6, 3.9, 1.0, 0.3, "HTTP", 12, GRAY, False, PP_ALIGN.CENTER)

# Ollama box
card(s, 9.5, 1.7, 3.3, 2.3, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 9.7, 1.8, 2.9, 0.5, "Ollama", 22, GREEN, True, PP_ALIGN.CENTER)
tb(s, 9.7, 2.3, 2.9, 0.3, "(port 11434)", 14, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 9.7, 2.7, 2.9, 1.0, [
    "  gemma4:e2b",
    "  /api/chat endpoint",
    "  Token counting",
], 13)

# Langfuse box
card(s, 9.5, 4.4, 3.3, 1.8, RGBColor(0x35, 0x2A, 0x1A))
tb(s, 9.7, 4.5, 2.9, 0.4, "Langfuse", 22, ORANGE, True, PP_ALIGN.CENTER)
tb(s, 9.7, 5.0, 2.9, 0.3, "(port 3000)", 14, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 9.7, 5.4, 2.9, 0.6, [
    "  Independent traces from",
    "  lab + server (2 pipelines)",
], 13)

card(s, 0.5, 6.5, 12.3, 0.6, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 6.55, 12, 0.4, "Key insight: Lab and A2A server trace independently to Langfuse -- two separate trace trees per query", 15, YELLOW, False, PP_ALIGN.CENTER)

# =====================================================================
# SLIDE 8 -- A2A Server
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "A2A Server -- Implementation", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "FastAPI on port 8003 with Ollama inference, 14-doc knowledge base, full Langfuse tracing", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 6.0, 3.0, BG_CARD)
tb(s, 0.7, 1.6, 5.6, 0.4, "Server Configuration", 22, BLUE, True)
bullets(s, 0.7, 2.1, 5.6, 2.3, [
    "  a2a_server/server.py  (single-file FastAPI app)",
    "  a2a_server/Dockerfile  (containerized in docker-compose)",
    "  Port: 8003  |  Docs: http://localhost:8003/docs",
    "  OLLAMA_BASE_URL: http://ollama:11434 (Docker network)",
    "  OLLAMA_MODEL: gemma4:e2b (configurable via .env)",
    "  OLLAMA_THINK: false (configurable for reasoning mode)",
    "  MAX_TOKENS: 2048 (via A2A_MAX_TOKENS env var)",
], 13)

card(s, 6.8, 1.5, 6.0, 3.0, BG_CARD)
tb(s, 7.0, 1.6, 5.6, 0.4, "Knowledge Base (14 docs)", 22, GREEN, True)
bullets(s, 7.0, 2.1, 5.6, 2.3, [
    "  Built-in KNOWLEDGE_BASE list of dicts:",
    "    kb01-kb08: Agent frameworks & protocols",
    "      asyncio, FastAPI, Docker, REST, LangGraph,",
    "      Pydantic AI, A2A Protocol, Multi-Agent",
    "    kb09-kb14: Software engineering",
    "      Python perf, DB design, API security,",
    "      Cloud architecture, Testing, CI/CD",
    "  Keyword search: search_kb(query, top_k=3)",
], 13)

card(s, 0.5, 4.8, 6.0, 2.4, BG_CARD)
tb(s, 0.7, 4.9, 5.6, 0.4, "Agent Registry", 22, YELLOW, True)
bullets(s, 0.7, 5.4, 5.6, 1.7, [
    "  In-memory dict: agent_id -> agent data",
    "  Labs register agents at startup, clear between runs",
    "  Stores: name, description, capabilities, system_prompt",
    "  Lookup: by exact name or fuzzy capability match",
], 13)

card(s, 6.8, 4.8, 6.0, 2.4, BG_CARD)
tb(s, 7.0, 4.9, 5.6, 0.4, "Docker Setup", 22, PURPLE, True)
bullets(s, 7.0, 5.4, 5.6, 1.7, [
    "  Service: a2a-server in docker-compose.yml",
    "  Build context: ./a2a_server",
    "  Depends on: ollama (for LLM), langfuse-server (tracing)",
    "  Start with: docker compose up -d a2a-server",
], 13)

# =====================================================================
# SLIDE 9 -- API Endpoints
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "A2A Server -- API Endpoints", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "REST API with Swagger docs at http://localhost:8003/docs", 18, ACCENT_LIGHT)

endpoints = [
    ("POST", "/agents", "Register a new agent", "AgentRegistration (name, desc, caps, prompt)", "AgentCard (agent_id, name, desc, caps)", GREEN),
    ("GET", "/agents", "List all registered agents", "None", "list[AgentCard]", BLUE),
    ("DELETE", "/agents", "Clear all agents", "None", '{"cleared": true, "removed": N}', RED_LIGHT),
    ("POST", "/tasks/send", "Submit task to an agent", "TaskRequest (agent_name, input_text, sender)", "TaskResponse (task_id, state, artifacts)", PURPLE),
    ("GET", "/health", "Health check", "None", '{"status":"ok", agents, model, url}', GRAY),
]

# Header
card(s, 0.5, 1.5, 12.3, 0.45, ACCENT)
tb(s, 0.6, 1.52, 0.8, 0.35, "Method", 12, WHITE, True)
tb(s, 1.5, 1.52, 1.5, 0.35, "Path", 12, WHITE, True)
tb(s, 3.1, 1.52, 2.5, 0.35, "Description", 12, WHITE, True)
tb(s, 5.7, 1.52, 3.3, 0.35, "Request Body", 12, WHITE, True)
tb(s, 9.1, 1.52, 3.5, 0.35, "Response", 12, WHITE, True)

for i, (method, path, desc, req, resp, clr) in enumerate(endpoints):
    y = 2.0 + i * 0.55
    bg = BG_CARD if i % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
    card(s, 0.5, y, 12.3, 0.50, bg)
    tb(s, 0.6, y + 0.05, 0.8, 0.35, method, 12, clr, True)
    tb(s, 1.5, y + 0.05, 1.5, 0.35, path, 12, ACCENT_LIGHT, True)
    tb(s, 3.1, y + 0.05, 2.5, 0.35, desc, 11, WHITE)
    tb(s, 5.7, y + 0.05, 3.3, 0.35, req, 10, GRAY)
    tb(s, 9.1, y + 0.05, 3.5, 0.35, resp, 10, GRAY)

card(s, 0.5, 4.9, 6.0, 2.3, BG_CARD)
tb(s, 0.7, 5.0, 5.6, 0.4, "TaskRequest Model", 20, ORANGE, True)
bullets(s, 0.7, 5.5, 5.6, 1.6, [
    "  agent_name: str   -- target agent's registered name",
    "  input_text: str    -- the sub-task to execute",
    "  sender: str        -- who is sending (default: coordinator)",
    "  Server finds agent by name or fuzzy capability match",
], 13)

card(s, 6.8, 4.9, 6.0, 2.3, BG_CARD)
tb(s, 7.0, 5.0, 5.6, 0.4, "TaskResponse Model", 20, GREEN, True)
bullets(s, 7.0, 5.5, 5.6, 1.6, [
    "  task_id: str       -- unique task identifier",
    "  state: str         -- completed | failed",
    "  artifacts: list    -- [{content, type, metadata}]",
    "  error: str | None  -- error message if failed",
    "  elapsed_s: float   -- execution time in seconds",
], 13)

# =====================================================================
# SLIDE 10 -- A2A Client Usage
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "A2A Client Usage", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "labs/_a2a_protocol.py -- A2AClient wraps HTTP calls to the A2A server", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 6.0, 5.5, BG_CARD)
tb(s, 0.7, 1.6, 5.6, 0.4, "Complete Workflow", 22, BLUE, True)
bullets(s, 0.7, 2.1, 5.6, 4.7, [
    "  from labs._a2a_protocol import A2AClient",
    "",
    "  client = A2AClient()  # localhost:8003",
    "",
    "  # 1. Clear previous agents",
    "  client.clear_agents()",
    "",
    "  # 2. Register specialists",
    "  client.register_agent(",
    '      name="researcher",',
    '      description="Technical research",',
    '      capabilities=["research", "analysis"],',
    '      system_prompt="You are a research agent..."',
    "  )",
    "",
    "  # 3. Discover available agents",
    "  agents = client.discover_agents()",
    "",
    "  # 4. Send task and extract result",
    '  resp = client.send_task("researcher", "Explain asyncio")',
    '  answer = resp["artifacts"][0]["content"]',
], 13, GREEN)

card(s, 6.8, 1.5, 6.0, 3.0, BG_CARD)
tb(s, 7.0, 1.6, 5.6, 0.4, "A2AClient Methods", 22, YELLOW, True)

methods = [
    ("register_agent()", "POST /agents -- register with capabilities"),
    ("discover_agents()", "GET /agents -- list all agent cards"),
    ("clear_agents()", "DELETE /agents -- remove all agents"),
    ("send_task()", "POST /tasks/send -- execute synchronously"),
]
for i, (method, desc) in enumerate(methods):
    y = 2.15 + i * 0.62
    card(s, 6.9, y, 5.8, 0.52, RGBColor(0x2A, 0x2A, 0x45))
    tb(s, 7.1, y + 0.02, 2.5, 0.28, method, 14, GREEN, True)
    tb(s, 7.1, y + 0.24, 5.4, 0.28, desc, 12, GRAY)

card(s, 6.8, 4.8, 6.0, 2.2, BG_CARD)
tb(s, 7.0, 4.9, 5.6, 0.4, "Error Handling", 22, RED_LIGHT, True)
bullets(s, 7.0, 5.4, 5.6, 1.4, [
    "  Agent not found: HTTP 404 (name mismatch)",
    "  Ollama timeout: 300s default, returns failed state",
    "  Server down: requests.ConnectionError on client side",
    "  All failures tracked in Langfuse with error metadata",
], 13)

# =====================================================================
# SLIDE 11 -- Lab 12: A2A Communication
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Lab 12 -- A2A Communication", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Coordinator routes queries to specialist agents via A2A protocol", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 7.8, 2.8, BG_CARD)
tb(s, 0.7, 1.6, 7.4, 0.4, "Workflow: Coordinator > Discover > Route > Execute > Synthesize", 20, BLUE, True)
bullets(s, 0.7, 2.1, 7.4, 1.9, [
    "  1. Register 3 specialist agents: frameworks, protocols, architecture (from lab12_a2a_communication.json)",
    "  2. Coordinator agent receives user query",
    "  3. Coordinator calls route_to_specialist tool -- analyzes query, picks best specialist",
    "  4. A2AClient.send_task() dispatches to remote A2A server -- specialist searches KB + calls Ollama",
    "  5. Coordinator synthesizes specialist's artifact into final answer",
], 14)

card(s, 8.6, 1.5, 4.2, 2.8, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 8.8, 1.6, 3.8, 0.4, "3 Specialists", 20, PURPLE, True)
bullets(s, 8.8, 2.1, 3.8, 1.9, [
    "  frameworks-specialist",
    "    Pydantic AI, LangGraph, smolagents",
    "  protocols-specialist",
    "    A2A, MCP, REST, Docker",
    "  architecture-specialist",
    "    Multi-agent patterns, topologies",
], 13)

card(s, 0.5, 4.6, 6.0, 2.6, BG_CARD)
tb(s, 0.7, 4.7, 5.6, 0.4, "Prompts Used", 20, YELLOW, True)
bullets(s, 0.7, 5.2, 5.6, 1.9, [
    "  lab12_coordinator.txt  -- system prompt for coordinator agent",
    "  lab12_route_task.txt   -- routing analysis prompt",
    "  lab12_specialist.txt   -- specialist agent system prompt",
    "  lab12_synthesize.txt   -- synthesis prompt for final answer",
], 13)

card(s, 6.8, 4.6, 6.0, 2.6, BG_CARD)
tb(s, 7.0, 4.7, 5.6, 0.4, "Langfuse Trace Shape", 20, GREEN, True)
bullets(s, 7.0, 5.2, 5.6, 1.9, [
    "  Root: a2a-communication (lab script)",
    "    > coordinator agent run",
    "    > route_to_specialist (tool call)",
    "    > synthesize result",
    "  Scores: routing-accuracy, task-completion",
], 13)

# =====================================================================
# SLIDE 12 -- Lab 13: A2A Orchestrator
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Lab 13 -- A2A Orchestrator-Worker", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Dynamic task decomposition: complex tasks split into sub-tasks for parallel worker agents", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 7.8, 2.8, BG_CARD)
tb(s, 0.7, 1.6, 7.4, 0.4, "Workflow: Decompose > Register Workers > Dispatch > Synthesize", 20, PURPLE, True)
bullets(s, 0.7, 2.1, 7.4, 1.9, [
    "  1. Orchestrator agent receives complex task (from lab13_a2a_orchestrator.json)",
    "  2. Agent calls decompose_task tool -- breaks into independent sub-tasks",
    "  3. Agent calls spawn_worker tool for each sub-task -- registers on A2A server",
    "  4. Agent calls dispatch_subtask tool -- sends each sub-task to its worker via send_task()",
    "  5. Agent synthesizes all worker results into comprehensive final answer",
], 14)

card(s, 8.6, 1.5, 4.2, 2.8, RGBColor(0x1A, 0x30, 0x55))
tb(s, 8.8, 1.6, 3.8, 0.4, "Dynamic Workers", 20, BLUE, True)
bullets(s, 8.8, 2.1, 3.8, 1.9, [
    "  Workers created per sub-task",
    "  Not pre-defined like Lab 12",
    "  Names derived from sub-task",
    "  6-doc KB for software eng",
    "  _run_state tracks progress",
    "  across tool calls",
], 13)

card(s, 0.5, 4.6, 6.0, 2.6, BG_CARD)
tb(s, 0.7, 4.7, 5.6, 0.4, "Agent Tools", 20, YELLOW, True)
bullets(s, 0.7, 5.2, 5.6, 1.9, [
    "  decompose_task(task_description: str)",
    "    Breaks complex task into 2-4 independent sub-tasks",
    "  spawn_worker(subtask_name: str, subtask_desc: str)",
    "    Registers a new worker agent on A2A server",
    "  dispatch_subtask(worker_name: str, subtask_input: str)",
    "    Sends sub-task to worker, returns result artifact",
], 13)

card(s, 6.8, 4.6, 6.0, 2.6, BG_CARD)
tb(s, 7.0, 4.7, 5.6, 0.4, "Langfuse Trace Shape", 20, GREEN, True)
bullets(s, 7.0, 5.2, 5.6, 1.9, [
    "  Root: a2a-orchestrator (lab script)",
    "    > orchestrator agent run",
    "    > decompose_task (tool call)",
    "    > spawn_worker x N (tool calls)",
    "    > dispatch_subtask x N (tool calls)",
    "  Scores: decomposition-quality, worker-completion",
], 13)

# =====================================================================
# SLIDE 13 -- Lab 14: A2A Debate
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Lab 14 -- A2A Multi-Agent Debate", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Multiple perspective agents argue, then a judge evaluates and synthesizes a verdict", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 7.8, 2.8, BG_CARD)
tb(s, 0.7, 1.6, 7.4, 0.4, "Workflow: Register Perspectives > Propose > Judge > Format Verdict", 20, ORANGE, True)
bullets(s, 0.7, 2.1, 7.4, 1.9, [
    "  1. For each debate topic: register 2-3 perspective agents on A2A server (from lab14_a2a_debate.json)",
    "  2. Agent calls submit_argument tool for each perspective -- sends to A2A server for LLM argument generation",
    "  3. Agent calls judge_arguments tool -- local LLM evaluates all arguments, picks winner, scores each",
    "  4. Agent returns synthesized verdict incorporating strongest points from all perspectives",
    "  5. Topics include: monoliths vs microservices, testing strategies, AI in education, etc.",
], 14)

card(s, 8.6, 1.5, 4.2, 2.8, RGBColor(0x35, 0x2A, 0x1A))
tb(s, 8.8, 1.6, 3.8, 0.4, "Debate Structure", 20, ORANGE, True)
bullets(s, 8.8, 2.1, 3.8, 1.9, [
    "  Per topic: 2-3 perspectives",
    "  Each perspective argues via",
    "  remote A2A agent",
    "  Judge runs locally (not A2A)",
    "  _debate_arguments tracks",
    "  all arguments for judging",
], 13)

card(s, 0.5, 4.6, 6.0, 2.6, BG_CARD)
tb(s, 0.7, 4.7, 5.6, 0.4, "Agent Tools", 20, YELLOW, True)
bullets(s, 0.7, 5.2, 5.6, 1.9, [
    "  submit_argument(perspective: str, topic: str)",
    "    Registers perspective agent on A2A server",
    "    Sends argument request, returns generated argument",
    "  judge_arguments(topic: str)",
    "    Collects all arguments from _debate_arguments",
    "    Local LLM scores each and synthesizes verdict",
], 13)

card(s, 6.8, 4.6, 6.0, 2.6, BG_CARD)
tb(s, 7.0, 4.7, 5.6, 0.4, "Langfuse Trace Shape", 20, GREEN, True)
bullets(s, 7.0, 5.2, 5.6, 1.9, [
    "  Root: a2a-debate (lab script)",
    "    > debate coordinator agent run",
    "    > submit_argument x N (tool calls)",
    "    > judge_arguments (tool call)",
    "    > verdict synthesis",
    "  Scores: debate-coverage, judge-quality, answer-grounded",
], 13)

# =====================================================================
# SLIDE 14 -- Langfuse Observability
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Langfuse Observability for A2A", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Two independent trace pipelines: lab-side and server-side, connected by task context", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 6.0, 3.0, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 5.6, 0.4, "Lab-Side Tracing", 22, BLUE, True)
bullets(s, 0.7, 2.1, 5.6, 2.3, [
    "  Source: lab script (@observe decorators)",
    "  Root trace: a2a-communication / a2a-orchestrator / a2a-debate",
    "  Observations: agent runs, tool calls, synthesis",
    "  Tags: lab-12/13/14, pydantic-ai/langgraph/smolagents",
    "  Scores: routing-accuracy, decomposition-quality, etc.",
    "  Metadata: pattern, framework, query, elapsed",
], 14)

card(s, 6.8, 1.5, 6.0, 3.0, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 7.0, 1.6, 5.6, 0.4, "Server-Side Tracing", 22, PURPLE, True)
bullets(s, 7.0, 2.1, 5.6, 2.3, [
    "  Source: A2A server (@observe decorators)",
    "  Root trace: a2a-task (per task execution)",
    "  Observations: search-kb (retriever), call-ollama (generation)",
    "  Tags: a2a-server, agent-name",
    "  Metadata: task_id, agent_id, capabilities, KB docs used",
    "  Token usage: prompt_eval_count, eval_count from Ollama",
], 14)

card(s, 0.5, 4.8, 12.3, 2.4, BG_CARD)
tb(s, 0.7, 4.9, 11.9, 0.4, "Filtering Traces in Langfuse", 22, YELLOW, True)

filters = [
    ("By lab", "lab-12 | lab-13 | lab-14", "See all runs for a specific lab"),
    ("By framework", "pydantic-ai | langgraph | smolagents", "Compare framework overhead"),
    ("By server", "a2a-server", "See all server-side task executions"),
    ("By agent", "researcher | architect | protocols-specialist", "See specific agent's work"),
    ("By pattern", "pattern: a2a-communication", "Filter via metadata key"),
]

for i, (ftype, tags, desc) in enumerate(filters):
    y = 5.4 + i * 0.38
    bg = BG_CARD if i % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
    card(s, 0.6, y, 12.1, 0.33, bg)
    tb(s, 0.8, y + 0.02, 1.5, 0.28, ftype, 12, ACCENT_LIGHT, True)
    tb(s, 2.4, y + 0.02, 4.5, 0.28, tags, 12, GREEN)
    tb(s, 7.0, y + 0.02, 5.5, 0.28, desc, 12, GRAY)

# =====================================================================
# SLIDE 15 -- Server Trace Structure
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Server Trace Structure", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Every A2A server task produces a consistent 3-level trace tree", 18, ACCENT_LIGHT)

# Trace tree visualization
card(s, 0.5, 1.5, 12.3, 3.5, BG_CARD)
tb(s, 0.7, 1.6, 11.9, 0.3, "Trace Tree: POST /tasks/send", 22, YELLOW, True)

# Level 1
card(s, 1.0, 2.1, 4.0, 0.7, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 1.2, 2.15, 3.6, 0.3, "a2a-task", 16, PURPLE, True)
tb(s, 1.2, 2.4, 3.6, 0.3, "type: agent | input: task + sender", 11, GRAY)

tb(s, 5.2, 2.4, 0.5, 0.3, "->", 16, ACCENT_LIGHT, True)

# Level 2a
card(s, 5.8, 2.1, 3.0, 0.7, RGBColor(0x1A, 0x30, 0x55))
tb(s, 6.0, 2.15, 2.6, 0.3, "search-kb", 16, BLUE, True)
tb(s, 6.0, 2.4, 2.6, 0.3, "type: retriever | top-3 docs", 11, GRAY)

tb(s, 9.0, 2.4, 0.5, 0.3, "->", 16, ACCENT_LIGHT, True)

# Level 2b
card(s, 9.5, 2.1, 3.0, 0.7, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 9.7, 2.15, 2.6, 0.3, "call-ollama", 16, GREEN, True)
tb(s, 9.7, 2.4, 2.6, 0.3, "type: generation | tokens", 11, GRAY)

# Details
tb(s, 1.0, 3.0, 3.8, 0.3, "a2a-task (agent)", 16, PURPLE, True)
bullets(s, 1.0, 3.4, 3.8, 1.2, [
    "  input: task_id, agent, input, sender",
    "  output: state (completed/failed), chars",
    "  metadata: agent_id, capabilities",
], 12)

tb(s, 5.0, 3.0, 3.8, 0.3, "search-kb (retriever)", 16, BLUE, True)
bullets(s, 5.0, 3.4, 3.8, 1.2, [
    "  input: query, top_k",
    "  output: doc IDs, count",
    "  keyword scoring, min(count, 3)",
], 12)

tb(s, 9.0, 3.0, 3.8, 0.3, "call-ollama (generation)", 16, GREEN, True)
bullets(s, 9.0, 3.4, 3.8, 1.2, [
    "  input: messages array",
    "  output: LLM response text",
    "  usage: prompt + completion tokens",
], 12)

# propagate_attributes context
card(s, 0.5, 5.3, 12.3, 2.0, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.7, 5.4, 11.9, 0.4, "How Server Tracing Works", 20, ORANGE, True)
bullets(s, 0.7, 5.9, 11.9, 1.2, [
    "  with propagate_attributes(tags=['a2a-server', agent_name], metadata={'task_id': task_id}):",
    "      result = _execute_task(agent, task_id, input_text, sender)    # @observe(name='a2a-task', as_type='agent')",
    "  Inside _execute_task: search_kb() and call_ollama() are auto-nested as child spans via @observe",
    "  langfuse.flush() called after each task to ensure traces are sent before HTTP response",
], 13)

# =====================================================================
# SLIDE 16 -- Key Scores
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Key Scores for A2A Labs", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Scores attached to traces via score_trace() for quality monitoring and comparison", 18, ACCENT_LIGHT)

scores = [
    ("Lab 12", "routing-accuracy", "BOOLEAN", "Specialist matched the query domain?", BLUE),
    ("Lab 12", "task-completion", "BOOLEAN", "A2A task returned completed state?", BLUE),
    ("Lab 13", "decomposition-quality", "NUMERIC", "Sub-tasks independent and complete? (0-1)", PURPLE),
    ("Lab 13", "worker-completion", "NUMERIC", "Workers completed / workers spawned (0-1)", PURPLE),
    ("Lab 14", "debate-coverage", "NUMERIC", "All perspectives represented? (0-1)", ORANGE),
    ("Lab 14", "judge-quality", "NUMERIC", "Judge addressed all arguments? (0-1)", ORANGE),
    ("Lab 14", "answer-grounded", "BOOLEAN", "Verdict grounded in arguments?", ORANGE),
]

# Header
card(s, 0.5, 1.5, 12.3, 0.45, ACCENT)
tb(s, 0.6, 1.52, 1.2, 0.35, "Lab", 12, WHITE, True)
tb(s, 1.9, 1.52, 2.8, 0.35, "Score Name", 12, WHITE, True)
tb(s, 4.8, 1.52, 1.3, 0.35, "Type", 12, WHITE, True)
tb(s, 6.2, 1.52, 6.4, 0.35, "Description", 12, WHITE, True)

for i, (lab, name, dtype, desc, clr) in enumerate(scores):
    y = 2.0 + i * 0.50
    bg = BG_CARD if i % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
    card(s, 0.5, y, 12.3, 0.45, bg)
    tb(s, 0.6, y + 0.05, 1.2, 0.35, lab, 13, clr, True)
    tb(s, 1.9, y + 0.05, 2.8, 0.35, name, 13, GREEN)
    tb(s, 4.8, y + 0.05, 1.3, 0.35, dtype, 12, GRAY)
    tb(s, 6.2, y + 0.05, 6.4, 0.35, desc, 13, WHITE)

card(s, 0.5, 5.7, 6.0, 1.5, BG_CARD)
tb(s, 0.7, 5.8, 5.6, 0.4, "Scoring in Code", 20, YELLOW, True)
bullets(s, 0.7, 6.3, 5.6, 0.8, [
    '  score_trace("routing-accuracy", 1)',
    '  score_trace("decomposition-quality", 0.85)',
    "  # Attached to current trace via Langfuse SDK",
], 13, GREEN)

card(s, 6.8, 5.7, 6.0, 1.5, BG_CARD)
tb(s, 7.0, 5.8, 5.6, 0.4, "Using Scores in Langfuse", 20, YELLOW, True)
bullets(s, 7.0, 6.3, 5.6, 0.8, [
    "  Filter traces by score name and value",
    "  Track quality trends over time per lab",
    "  Compare frameworks on same score metrics",
], 13)

# =====================================================================
# SLIDE 17 -- MCP vs A2A Comparison
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "MCP vs A2A -- Comparison & Best Practices", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Complementary protocols: use MCP for tools, A2A for agent collaboration", 18, ACCENT_LIGHT)

# Comparison table
dimensions = [
    ("Purpose", "Connect agents to tools/data", "Connect agents to agents", BLUE, PURPLE),
    ("Transport", "JSON-RPC over stdio/HTTP", "JSON over HTTP (REST)", BLUE, PURPLE),
    ("Discovery", "Tool definitions in server", "Agent Cards (/.well-known/agent.json)", BLUE, PURPLE),
    ("Work Unit", "Tool call (request/response)", "Task (submitted > working > completed)", BLUE, PURPLE),
    ("Results", "Tool output (structured)", "Artifacts (content + metadata)", BLUE, PURPLE),
    ("Statefulness", "Stateless tool calls", "Task lifecycle with state machine", BLUE, PURPLE),
    ("Actors", "1 agent + N tool servers", "N agents collaborating", BLUE, PURPLE),
    ("In Project", "Lab 09 (8 tools, MCP server)", "Labs 12-14 (A2A server + clients)", BLUE, PURPLE),
]

# Header
card(s, 0.5, 1.5, 12.3, 0.45, ACCENT)
tb(s, 0.6, 1.52, 2.0, 0.35, "Dimension", 12, WHITE, True)
tb(s, 2.7, 1.52, 4.8, 0.35, "MCP (Model Context Protocol)", 12, WHITE, True)
tb(s, 7.6, 1.52, 5.0, 0.35, "A2A (Agent-to-Agent)", 12, WHITE, True)

for i, (dim, mcp, a2a, mcp_clr, a2a_clr) in enumerate(dimensions):
    y = 2.0 + i * 0.42
    bg = BG_CARD if i % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
    card(s, 0.5, y, 12.3, 0.40, bg)
    tb(s, 0.6, y + 0.03, 2.0, 0.32, dim, 12, YELLOW, True)
    tb(s, 2.7, y + 0.03, 4.8, 0.32, mcp, 12, mcp_clr)
    tb(s, 7.6, y + 0.03, 5.0, 0.32, a2a, 12, a2a_clr)

# Best practices
card(s, 0.5, 5.5, 6.0, 1.7, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 5.6, 5.6, 0.4, "When to Use MCP", 20, BLUE, True)
bullets(s, 0.7, 6.1, 5.6, 1.0, [
    "  Agent needs to call external tools (calculator, DB, API)",
    "  Structured tool definitions with input/output schemas",
    "  Single agent orchestrating tool calls",
], 13)

card(s, 6.8, 5.5, 6.0, 1.7, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 7.0, 5.6, 5.6, 0.4, "When to Use A2A", 20, PURPLE, True)
bullets(s, 7.0, 6.1, 5.6, 1.0, [
    "  Multiple agents with different expertise must collaborate",
    "  Dynamic task decomposition and delegation",
    "  Cross-framework or cross-team agent interoperability",
], 13)

# =====================================================================
ROOT = Path(__file__).resolve().parent.parent
out = str(ROOT / "langfuse-a2a-deep-dive.pptx")
prs.save(out)
print(f"Presentation saved to: {out}")
