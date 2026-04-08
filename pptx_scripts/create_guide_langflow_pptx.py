#!/usr/bin/env python3
"""Generate the Langflow Guide presentation — visual AI workflow builder with Langfuse."""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).resolve().parent.parent

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

BG = RGBColor(0x1A, 0x1A, 0x2E); CARD = RGBColor(0x25, 0x25, 0x40)
ACCENT = RGBColor(0xFF, 0x6B, 0x35); ALIGHT = RGBColor(0xFF, 0x9F, 0x76)
W = RGBColor(0xFF, 0xFF, 0xFF); G = RGBColor(0xB0, 0xB0, 0xC0)
GR = RGBColor(0x00, 0xD2, 0xB4); OR = RGBColor(0xFD, 0x79, 0x44)
YE = RGBColor(0xFD, 0xCB, 0x6E); BL = RGBColor(0x60, 0xA5, 0xFA)
PU = RGBColor(0xA7, 0x8B, 0xFA); RD = RGBColor(0xFC, 0x84, 0x84)
TL = RGBColor(0x6E, 0xE7, 0xB7)

def bg(s): f = s.background.fill; f.solid(); f.fore_color.rgb = BG
def tb(s, l, t, w, h, txt, sz=18, c=W, b=False, a=PP_ALIGN.LEFT):
    tx = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tx.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = txt; p.font.size = Pt(sz)
    p.font.color.rgb = c; p.font.bold = b; p.font.name = "Segoe UI"; p.alignment = a; return tf
def bl(s, l, t, w, h, items, sz=15, c=G):
    tx = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tx.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = it; p.font.size = Pt(sz); p.font.color.rgb = c; p.font.name = "Segoe UI"; p.space_after = Pt(5)
    return tf
def cd(s, l, t, w, h, c=CARD):
    sh = s.shapes.add_shape(1, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = c; sh.line.fill.background(); sh.shadow.inherit = False; return sh
def code_block(s, l, t, w, h, lines, sz=11):
    cd(s, l, t, w, h, RGBColor(0x15, 0x15, 0x25))
    tx = s.shapes.add_textbox(Inches(l + 0.15), Inches(t + 0.1), Inches(w - 0.3), Inches(h - 0.2))
    tf = tx.text_frame; tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.font.size = Pt(sz); p.font.color.rgb = TL; p.font.name = "Consolas"; p.space_after = Pt(2)
    return tf
def section_divider(title, subtitle, color):
    s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
    cd(s, 0, 3.0, 13.333, 0.06, color)
    tb(s, 1, 2.0, 11.3, 0.8, title, 40, color, True, PP_ALIGN.CENTER)
    tb(s, 1, 3.3, 11.3, 0.5, subtitle, 18, G, False, PP_ALIGN.CENTER); return s
def lab_card(s, x, y, w, h, num, title, pattern, nodes, color):
    cd(s, x, y, w, h, CARD)
    tb(s, x + 0.1, y + 0.05, 0.5, 0.3, f"{num:02d}", 14, color, True)
    tb(s, x + 0.55, y + 0.05, w - 0.7, 0.3, title, 13, W, True)
    tb(s, x + 0.1, y + 0.4, w - 0.2, 0.25, pattern, 10, G)
    tb(s, x + 0.1, y + 0.65, w - 0.2, 0.25, f"{nodes} nodes", 10, color)

# ======================================================================
# SLIDE 1 — Title
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 1, 1.0, 11.3, 1, "Langflow — Visual AI Workflow Builder", 44, W, True, PP_ALIGN.CENTER)
tb(s, 1, 2.2, 11.3, 0.8, "14 Agentic Architecture Labs with Langfuse Observability", 28, ACCENT, False, PP_ALIGN.CENTER)
tb(s, 1, 3.3, 11.3, 0.5, "No-Code Flows  |  Agent Components  |  Custom Tools  |  Automatic Tracing", 18, G, False, PP_ALIGN.CENTER)
cd(s, 3.0, 4.5, 7.3, 0.5, RGBColor(0x30, 0x1A, 0x15))
tb(s, 3.0, 4.53, 7.3, 0.4, "Langflow 1.8.4  |  Ollama  |  Langfuse v3  |  Docker Compose", 14, ACCENT, False, PP_ALIGN.CENTER)

# URLs
cd(s, 2.5, 5.5, 4, 0.7, CARD)
tb(s, 2.7, 5.55, 3.6, 0.3, "Langflow UI", 14, YE, True)
tb(s, 2.7, 5.85, 3.6, 0.3, "http://localhost:7860", 14, BL)

cd(s, 6.8, 5.5, 4, 0.7, CARD)
tb(s, 7.0, 5.55, 3.6, 0.3, "Langfuse Traces", 14, YE, True)
tb(s, 7.0, 5.85, 3.6, 0.3, "http://localhost:3000", 14, BL)

# ======================================================================
# SLIDE 2 — Architecture
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "Stack Architecture", 36, ACCENT, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Langflow joins the existing Docker Compose stack alongside Langfuse and Ollama", 18, ALIGHT)

# Docker services
services = [
    ("Langflow", ":7860", "Visual flow builder + API", ACCENT),
    ("Langfuse Web", ":3000", "Observability UI + API", PU),
    ("Langfuse Worker", ":3030", "Async event processing", PU),
    ("Ollama", ":11434", "Local LLM inference (GPU)", GR),
    ("PostgreSQL", ":5432", "Transactional data (shared)", BL),
    ("ClickHouse", ":8123", "OLAP for traces/scores", BL),
    ("Redis", ":6379", "Cache + queue", BL),
    ("MinIO", ":9090", "S3-compatible blob storage", BL),
]
for i, (name, port, desc, color) in enumerate(services):
    row = i // 2
    col = i % 2
    x = 0.5 + col * 6.4
    y = 1.5 + row * 0.9
    cd(s, x, y, 6.1, 0.75, CARD)
    tb(s, x + 0.15, y + 0.05, 2.5, 0.3, name, 16, color, True)
    tb(s, x + 2.8, y + 0.05, 1.2, 0.3, port, 13, YE)
    tb(s, x + 0.15, y + 0.4, 5.8, 0.25, desc, 12, G)

# Connection arrows
cd(s, 0.5, 5.3, 12.3, 1.8, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.7, 5.35, 12, 0.35, "Data Flow", 18, YE, True)
bl(s, 0.9, 5.75, 11.5, 1.2, [
    "Langflow --[LANGFUSE_BASE_URL]--> Langfuse Web (automatic trace export)",
    "Langflow --[OLLAMA_BASE_URL]--> Ollama (LLM inference for Agent nodes)",
    "Langflow --[DATABASE_URL]--> PostgreSQL (flow storage, separate 'langflow' database)",
    "All traces from Langflow flows appear in Langfuse alongside Python lab traces",
], 13, G)

# ======================================================================
# SLIDE 3 — Setup Steps
# ======================================================================
section_divider("Setup", "From zero to running flows in 4 steps", ACCENT)

s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "Setup — 4 Steps", 36, ACCENT, True)

steps = [
    ("1", "Start the Stack", "docker compose up -d", "Starts all 8 services including Langflow"),
    ("2", "Create Lab Flows", "uv run python scripts/create_langflow_labs.py", "Uploads 14 flows to 'Agentic Architecture Labs' folder"),
    ("3", "Set Global Variable", "Settings > Global Variables > Add", "OLLAMA_BASE_URL = http://ollama:11434"),
    ("4", "Select Model", "Click Agent node > Language Model dropdown", "Choose your Ollama model (e.g., gemma4:e2b)"),
]
for i, (num, title, cmd, detail) in enumerate(steps):
    y = 0.9 + i * 1.5
    cd(s, 0.5, y, 12.3, 1.3, CARD)
    cd(s, 0.5, y, 0.6, 1.3, ACCENT)
    tb(s, 0.55, y + 0.4, 0.5, 0.4, num, 28, W, True, PP_ALIGN.CENTER)
    tb(s, 1.3, y + 0.1, 4, 0.35, title, 20, W, True)
    code_block(s, 1.3, y + 0.5, 10.7, 0.35, [cmd], 12)
    tb(s, 1.3, y + 0.95, 10.7, 0.3, detail, 13, G)

# ======================================================================
# SLIDE 4 — Component Types
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "Langflow Components Used", 36, ACCENT, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Every lab flow is built from these 5 component types", 18, ALIGHT)

components = [
    ("ChatInput", "User message entry point", "Playground text input", GR),
    ("Agent", "LLM reasoning with system prompt", "Configurable model, tools, iterations", PU),
    ("PythonCodeStructuredTool", "Custom Python tool for agents", "Inline code: KB lookup, search, calc", YE),
    ("ConditionalRouter", "If-else branching on text", "Pattern matching: contains, equals, regex", BL),
    ("ChatOutput", "Final response to user", "Displayed in Playground", GR),
]
for i, (name, desc, detail, color) in enumerate(components):
    y = 1.4 + i * 1.1
    cd(s, 0.5, y, 12.3, 0.95, CARD)
    tb(s, 0.7, y + 0.05, 4.5, 0.35, name, 20, color, True)
    tb(s, 0.7, y + 0.45, 5.0, 0.35, desc, 14, W)
    tb(s, 5.8, y + 0.05, 6.8, 0.35, detail, 13, G)

# Also CombineText and CalculatorTool
cd(s, 0.5, 6.9, 6.1, 0.4, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.7, 6.92, 5.8, 0.3, "Also: CombineText (merge outputs), CalculatorTool (math)", 13, G)

# ======================================================================
# SLIDE 5 — Lab Overview Grid
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "14 Labs — All Agentic Patterns", 36, ACCENT, True)

labs = [
    (1, "Pipeline Chain", "Sequential", 5, GR),
    (2, "Router", "Conditional", 8, BL),
    (3, "Parallelization", "Fan-out/in", 8, PU),
    (4, "Eval-Optimizer", "Iterative", 6, YE),
    (5, "Tool Use", "Agent+tools", 5, GR),
    (6, "ReAct Agent", "Reason-Act", 5, OR),
    (7, "Planning Agent", "Plan+execute", 6, BL),
    (8, "RAG", "Retrieval", 4, PU),
    (9, "Tool Calling", "Multi-tool", 8, YE),
    (10, "RAG+Rerank", "Retrieve-rerank", 4, GR),
    (11, "GraphRAG", "Graph traversal", 5, OR),
    (12, "A2A Comms", "Multi-agent", 6, BL),
    (13, "A2A Orchestrator", "Decompose", 6, PU),
    (14, "A2A Debate", "Adversarial", 5, RD),
]
for i, (num, title, pattern, nodes, color) in enumerate(labs):
    row = i // 4
    col = i % 4
    x = 0.4 + col * 3.2
    y = 0.9 + row * 1.1
    lab_card(s, x, y, 3.0, 0.95, num, title, pattern, nodes, color)

# ======================================================================
# SLIDE 6 — Labs 01-04 (Basic Patterns)
# ======================================================================
section_divider("Labs 01-04", "Foundational patterns: Chain, Router, Parallel, Loop", GR)

s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "Labs 01-04 — Agent Chain Patterns", 36, GR, True)

# Lab 01
cd(s, 0.5, 0.9, 6.1, 1.4, CARD)
tb(s, 0.7, 0.95, 5.7, 0.3, "Lab 01 — Pipeline Chain", 18, GR, True)
tb(s, 0.7, 1.3, 5.7, 0.3, "ChatInput > Extract > Classify > Summarize > ChatOutput", 12, TL)
tb(s, 0.7, 1.65, 5.7, 0.5, "3 Agents in sequence. Each processes the previous output. System prompts define each stage's behavior.", 13, G)

# Lab 02
cd(s, 6.8, 0.9, 6.1, 1.4, CARD)
tb(s, 7.0, 0.95, 5.7, 0.3, "Lab 02 — Router", 18, BL, True)
tb(s, 7.0, 1.3, 5.7, 0.3, "Router > ConditionalRouter > Tech/Billing/General", 12, TL)
tb(s, 7.0, 1.65, 5.7, 0.5, "Classifier Agent + cascading if-else routing. Only one handler activates per query.", 13, G)

# Lab 03
cd(s, 0.5, 2.5, 6.1, 1.4, CARD)
tb(s, 0.7, 2.55, 5.7, 0.3, "Lab 03 — Parallelization", 18, PU, True)
tb(s, 0.7, 2.9, 5.7, 0.3, "3x Analyzer > CombineText > CombineText > Aggregator", 12, TL)
tb(s, 0.7, 3.25, 5.7, 0.5, "Fan-out to 3 independent Agents, merge via CombineText nodes, then aggregate.", 13, G)

# Lab 04
cd(s, 6.8, 2.5, 6.1, 1.4, CARD)
tb(s, 7.0, 2.55, 5.7, 0.3, "Lab 04 — Evaluator-Optimizer", 18, YE, True)
tb(s, 7.0, 2.9, 5.7, 0.3, "Generate > Evaluate > Optimize > Re-evaluate", 12, TL)
tb(s, 7.0, 3.25, 5.7, 0.5, "4 Agents in sequence. Evaluator scores quality, Optimizer rewrites, then re-scored.", 13, G)

# Key insight
cd(s, 0.5, 4.2, 12.3, 1.0, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.7, 4.25, 12, 0.35, "Pattern: Agent Chains", 16, ACCENT, True)
tb(s, 0.7, 4.65, 12, 0.4, "Labs 01-04 use Agent components chained via response > input_value connections. Each Agent has its own system prompt defining its role. A single shared Ollama model powers all Agents (configured per-node).", 14, G)

# ======================================================================
# SLIDE 7 — Labs 05-09 (Tool Patterns)
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "Labs 05-09 — Agent + Tool Patterns", 36, OR, True)

tool_labs = [
    ("Lab 05 — Tool Use", "Calculator + knowledge_lookup + text_analyzer", "Agent selects tools autonomously", GR, 3),
    ("Lab 06 — ReAct", "search_facts + verify_claim", "Think-search-verify-conclude loop", OR, 2),
    ("Lab 07 — Planning", "research_topic + compare_items", "Planner Agent > Executor Agent with tools", BL, 2),
    ("Lab 08 — RAG", "search_documents (15-doc KB)", "Retrieve, evaluate, refine, answer with citations", PU, 1),
    ("Lab 09 — MCP", "6 tools: calc, KB, text, units, format, date", "Multi-domain tool orchestration", YE, 6),
]
for i, (title, tools, desc, color, tool_count) in enumerate(tool_labs):
    y = 0.9 + i * 1.2
    cd(s, 0.5, y, 12.3, 1.05, CARD)
    tb(s, 0.7, y + 0.05, 4.5, 0.3, title, 18, color, True)
    tb(s, 0.7, y + 0.4, 6.5, 0.3, tools, 12, TL)
    tb(s, 0.7, y + 0.7, 6.5, 0.25, desc, 13, G)
    cd(s, 10.5, y + 0.15, 2.0, 0.7, RGBColor(0x20, 0x20, 0x35))
    tb(s, 10.5, y + 0.2, 2.0, 0.3, f"{tool_count} tools", 16, color, True, PP_ALIGN.CENTER)

# ======================================================================
# SLIDE 8 — Labs 10-14 (Advanced Patterns)
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "Labs 10-14 — Advanced Patterns", 36, PU, True)

adv_labs = [
    ("Lab 10 — RAG + Rerank", "BM25 broad retrieval > rerank by relevance > top-3 answer", BL),
    ("Lab 11 — GraphRAG", "Knowledge graph traversal (2 hops) + community detection", OR),
    ("Lab 12 — A2A Comms", "Coordinator discovers specialists (researcher/coder/analyst), routes tasks", GR),
    ("Lab 13 — A2A Orchestrator", "Decompose complex tasks > dispatch typed workers > synthesize", PU),
    ("Lab 14 — A2A Debate", "Multiple perspectives argue > judge scores > verdict + winner", RD),
]
for i, (title, desc, color) in enumerate(adv_labs):
    y = 0.9 + i * 1.2
    cd(s, 0.5, y, 12.3, 1.05, CARD)
    tb(s, 0.7, y + 0.1, 5.5, 0.35, title, 20, color, True)
    tb(s, 0.7, y + 0.55, 11.8, 0.35, desc, 15, G)

# ======================================================================
# SLIDE 9 — Langfuse Integration
# ======================================================================
section_divider("Langfuse Integration", "Automatic tracing from every flow execution", PU)

s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "Langfuse Integration — Automatic Tracing", 36, PU, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Every Langflow execution creates a trace in Langfuse — no code changes needed", 18, ALIGHT)

# Config
cd(s, 0.5, 1.4, 6.1, 2.5, CARD)
tb(s, 0.7, 1.45, 5.7, 0.35, "Configuration (docker-compose.yml)", 16, YE, True)
code_block(s, 0.7, 1.9, 5.6, 1.8, [
    "# Set in langflow service environment:",
    "LANGFUSE_SECRET_KEY: sk-lf-hello-world",
    "LANGFUSE_PUBLIC_KEY: pk-lf-hello-world",
    "LANGFUSE_BASE_URL: http://langfuse-web:3000",
    "",
    "# Pre-configured — no manual setup needed",
], 12)

# What appears
cd(s, 6.8, 1.4, 6.1, 2.5, CARD)
tb(s, 7.0, 1.45, 5.7, 0.35, "What Appears in Langfuse", 16, GR, True)
bl(s, 7.0, 1.9, 5.7, 2.0, [
    "Root span: full flow execution",
    "Child spans: one per component (Agent, Tool, etc.)",
    "Input/Output: data at each step",
    "Latency: time per component",
    "Model info: LLM calls, token counts",
    "Langflow + Python traces in same dashboard",
], 14, G)

# Comparison
cd(s, 0.5, 4.2, 12.3, 3.0, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.7, 4.25, 12, 0.35, "Langflow vs Python Labs — Tracing Comparison", 18, ACCENT, True)

headers = ["Dimension", "Python Labs", "Langflow Labs"]
rows = [
    ("Setup", "@observe decorators + SDK init", "Env vars in docker-compose (automatic)"),
    ("Trace structure", "Manual span hierarchy", "Follows visual flow topology"),
    ("Tool visibility", "Decorated functions", "PythonCodeStructuredTool components"),
    ("Model config", ".env + _lab_common.py", "Per-node dropdown selection"),
    ("Debugging", "Code + Langfuse traces", "Canvas visualization + Langfuse traces"),
]
for j, h in enumerate(headers):
    tb(s, 0.7 + j * 4.0, 4.7, 3.8, 0.3, h, 14, YE, True)
for i, (dim, py, lf) in enumerate(rows):
    y = 5.1 + i * 0.4
    tb(s, 0.7, y, 3.8, 0.3, dim, 12, BL)
    tb(s, 4.7, y, 3.8, 0.3, py, 12, G)
    tb(s, 8.7, y, 3.8, 0.3, lf, 12, G)

# ======================================================================
# SLIDE 10 — Troubleshooting
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "Troubleshooting", 36, RD, True)

issues = [
    ("OLLAMA_BASE_URL not found", "Settings > Global Variables > Add: OLLAMA_BASE_URL = http://ollama:11434", YE),
    ("No model options in Agent", "docker exec ollama ollama list  (pull model if empty)", GR),
    ("Database error on start", "docker exec postgres psql -U postgres -c 'CREATE DATABASE langflow;'", BL),
    ("Traces missing in Langfuse", "docker exec langflow env | grep LANGFUSE  (check env vars)", PU),
    ("Connections removed", "Re-run: uv run python scripts/create_langflow_labs.py", OR),
]
for i, (problem, solution, color) in enumerate(issues):
    y = 0.9 + i * 1.2
    cd(s, 0.5, y, 12.3, 1.05, CARD)
    tb(s, 0.7, y + 0.1, 12, 0.35, problem, 18, color, True)
    code_block(s, 0.7, y + 0.5, 11.8, 0.4, [solution], 12)

# ======================================================================
# SLIDE 11 — Summary
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 1, 1.2, 11.3, 1, "Langflow + Langfuse", 44, W, True, PP_ALIGN.CENTER)
tb(s, 1, 2.3, 11.3, 0.8, "Visual AI Workflows with Full Observability", 28, ACCENT, False, PP_ALIGN.CENTER)

summary_items = [
    ("14 Labs", "Every agentic pattern — from simple chains to multi-agent debate"),
    ("Visual Canvas", "See architecture topology, modify prompts, swap models instantly"),
    ("Automatic Tracing", "Every flow execution traced in Langfuse — zero config"),
    ("Same Patterns", "Mirror of Python labs — compare visual vs code approaches"),
    ("Local Stack", "Ollama + Langfuse + Langflow — fully self-hosted, no API keys needed"),
]
for i, (title, desc) in enumerate(summary_items):
    y = 3.3 + i * 0.7
    cd(s, 2, y, 0.3, 0.3, ACCENT)
    tb(s, 2.5, y, 3.5, 0.3, title, 18, ACCENT, True)
    tb(s, 6.0, y, 6.0, 0.3, desc, 15, G)

# ======================================================================
# Save
# ======================================================================
out = ROOT / "langfuse-guide-langflow.pptx"
prs.save(str(out))
print(f"Saved: {out}")
