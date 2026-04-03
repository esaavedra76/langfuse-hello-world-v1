#!/usr/bin/env python3
"""Generate the Framework Introduction presentation (Pydantic AI, LangGraph, smolagents)."""

import io
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from svglib.svglib import svg2rlg
from reportlab.graphics import renderPM

IMAGES = Path("docs/images")


def svg_to_png(svg_path: str, dpi: int = 150) -> io.BytesIO:
    """Convert an SVG file to a PNG BytesIO with transparent background.

    Uses a chroma-key technique: renders with a magenta background, then
    replaces magenta pixels with full transparency so the slide background
    shows through instead of an opaque white rectangle.
    """
    from PIL import Image, ImageChops

    drawing = svg2rlg(str(IMAGES / svg_path))
    if drawing is None:
        raise FileNotFoundError(f"Could not parse SVG: {svg_path}")

    raw = renderPM.drawToString(drawing, fmt="PNG", dpi=dpi, bg=0xFF00FF)
    img = Image.open(io.BytesIO(raw)).convert("RGBA")

    r, g, b, a = img.split()
    mr = r.point(lambda x: 1 if x == 255 else 0, "1")
    mg = g.point(lambda x: 1 if x == 0 else 0, "1")
    mb = b.point(lambda x: 1 if x == 255 else 0, "1")
    mask = ImageChops.logical_and(ImageChops.logical_and(mr, mg), mb)
    mask_l = mask.convert("L").point(lambda x: 255 if x else 0)
    a = Image.composite(Image.new("L", img.size, 0), a, mask_l)
    img = Image.merge("RGBA", (r, g, b, a))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def add_svg(slide, svg_path: str, left, top, width, dpi=300, max_height=None):
    """Add an SVG image to a slide (converted to PNG).

    If *max_height* is given (inches), the image is scaled down so it fits.
    By default max_height keeps the image within the 7.5" slide bottom.
    """
    if max_height is None:
        max_height = 7.5 - top - 0.1
    try:
        png = svg_to_png(svg_path, dpi=dpi)
        from PIL import Image as _PILImage
        png.seek(0)
        img = _PILImage.open(png)
        nat_w, nat_h = img.size
        aspect = nat_h / nat_w if nat_w else 1
        rendered_h = width * aspect
        if rendered_h > max_height:
            width = max_height / aspect
        png.seek(0)
        slide.shapes.add_picture(png, Inches(left), Inches(top), Inches(width))
    except Exception as e:
        tb(slide, left, top, width, 0.3, f"[diagram: {svg_path}]", 10, G)


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

BG = RGBColor(0x1A, 0x1A, 0x2E)
CARD = RGBColor(0x25, 0x25, 0x40)
ACCENT = RGBColor(0x6C, 0x5C, 0xE7)
ALIGHT = RGBColor(0xA2, 0x9B, 0xFE)
W = RGBColor(0xFF, 0xFF, 0xFF)
G = RGBColor(0xB0, 0xB0, 0xC0)
GR = RGBColor(0x00, 0xD2, 0xB4)
OR = RGBColor(0xFD, 0x79, 0x44)
YE = RGBColor(0xFD, 0xCB, 0x6E)
BL = RGBColor(0x60, 0xA5, 0xFA)
PU = RGBColor(0xA7, 0x8B, 0xFA)
RD = RGBColor(0xFC, 0x84, 0x84)
TL = RGBColor(0x6E, 0xE7, 0xB7)


def bg(s):
    f = s.background.fill; f.solid(); f.fore_color.rgb = BG


def tb(s, l, t, w, h, txt, sz=18, c=W, b=False, a=PP_ALIGN.LEFT):
    tx = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tx.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = txt; p.font.size = Pt(sz)
    p.font.color.rgb = c; p.font.bold = b; p.font.name = "Segoe UI"; p.alignment = a
    return tf


def bl(s, l, t, w, h, items, sz=15, c=G):
    tx = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tx.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = it; p.font.size = Pt(sz); p.font.color.rgb = c
        p.font.name = "Segoe UI"; p.space_after = Pt(5)
    return tf


def cd(s, l, t, w, h, c=CARD):
    sh = s.shapes.add_shape(1, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = c
    sh.line.fill.background(); sh.shadow.inherit = False
    return sh


def code_block(s, l, t, w, h, lines, sz=11):
    """Add a dark code block with monospace text."""
    cd(s, l, t, w, h, RGBColor(0x15, 0x15, 0x25))
    tx = s.shapes.add_textbox(Inches(l + 0.15), Inches(t + 0.1), Inches(w - 0.3), Inches(h - 0.2))
    tf = tx.text_frame; tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.font.size = Pt(sz); p.font.color.rgb = TL
        p.font.name = "Consolas"; p.space_after = Pt(2)
    return tf


# ══════════════════════════════════════════════════════════════════════════
# SLIDE 1 — Title
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 1, 1.0, 11.3, 1, "Introduction to Three Agentic Frameworks", 44, W, True, PP_ALIGN.CENTER)
tb(s, 1, 2.3, 11.3, 0.8, "Pydantic AI  |  LangGraph  |  smolagents", 30, ALIGHT, False, PP_ALIGN.CENTER)
tb(s, 1, 3.5, 11.3, 0.5, "From type-safe agents to graph-based orchestration to minimal ReAct loops", 18, G, False, PP_ALIGN.CENTER)

# Three colored badges
cd(s, 2.5, 4.8, 2.5, 0.6, RGBColor(0x1E, 0x30, 0x50))
tb(s, 2.5, 4.83, 2.5, 0.5, "Pydantic AI", 18, BL, True, PP_ALIGN.CENTER)
cd(s, 5.4, 4.8, 2.5, 0.6, RGBColor(0x25, 0x1A, 0x40))
tb(s, 5.4, 4.83, 2.5, 0.5, "LangGraph", 18, PU, True, PP_ALIGN.CENTER)
cd(s, 8.3, 4.8, 2.5, 0.6, RGBColor(0x1A, 0x30, 0x25))
tb(s, 8.3, 4.83, 2.5, 0.5, "smolagents", 18, TL, True, PP_ALIGN.CENTER)

tb(s, 1, 5.8, 11.3, 0.3, "Primary", 13, BL, False, PP_ALIGN.CENTER)
tb(s, 1, 6.15, 11.3, 0.4, "7 labs  |  42 implementations (21 standard + 21 barebone)  |  Full Langfuse observability", 16, GR, False, PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 2 — Why Three Frameworks?
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Why Three Frameworks?", 36, W, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Each framework teaches a different approach to building agentic applications", 18, ALIGHT)

# Pydantic AI card
cd(s, 0.5, 1.4, 3.9, 3.0, RGBColor(0x1E, 0x30, 0x50))
tb(s, 0.7, 1.45, 3.5, 0.4, "Pydantic AI", 22, BL, True)
tb(s, 0.7, 1.9, 3.5, 0.3, "PRIMARY FRAMEWORK", 12, BL, True)
bl(s, 0.7, 2.25, 3.5, 2.0, [
    "  Type-safe agent I/O with Pydantic models",
    "  Transparent loop: inspect every message",
    "  20+ LLM providers (Ollama, OpenAI, Azure...)",
    "  OTEL-native: zero-config Langfuse tracing",
    "  Dependency injection for clean testing",
], 13, G)

# LangGraph card
cd(s, 4.6, 1.4, 3.9, 3.0, RGBColor(0x25, 0x1A, 0x40))
tb(s, 4.8, 1.45, 3.5, 0.4, "LangGraph", 22, PU, True)
tb(s, 4.8, 1.9, 3.5, 0.3, "SECONDARY FRAMEWORK", 12, PU, True)
bl(s, 4.8, 2.25, 3.5, 2.0, [
    "  Graph-based: nodes + edges = workflow",
    "  Cyclic graphs for loops and iteration",
    "  Conditional routing via edge functions",
    "  TypedDict state flows through the graph",
    "  Native checkpointing for long-running tasks",
], 13, G)

# smolagents card
cd(s, 8.7, 1.4, 3.9, 3.0, RGBColor(0x1A, 0x30, 0x25))
tb(s, 8.9, 1.45, 3.5, 0.4, "smolagents", 22, TL, True)
tb(s, 8.9, 1.9, 3.5, 0.3, "SUPPLEMENTARY FRAMEWORK", 12, TL, True)
bl(s, 8.9, 2.25, 3.5, 2.0, [
    "  ~1,000 lines of core code — read it all",
    "  Agent-native: ReAct loop is the default",
    "  @tool decorator = entire tool API",
    "  OTEL-native: auto Langfuse integration",
    "  Two agent types: ToolCalling + Code",
], 13, G)

# Summary row
cd(s, 0.5, 4.7, 12.1, 0.7, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.7, 4.75, 12, 0.5,
   "Together, they cover the full spectrum: simple sequential chains to complex cyclic multi-agent systems",
   15, W)

# Framework comparison diagram
add_svg(s, "intro-framework-comparison.svg", 0.8, 5.6, 11.5)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 3 — Pydantic AI: Overview
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Pydantic AI — Overview", 36, BL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Type-safe agents with transparent loops and multi-provider support", 18, ALIGHT)

# What is it?
cd(s, 0.5, 1.3, 5.8, 2.2, CARD)
tb(s, 0.7, 1.35, 5.4, 0.35, "What is Pydantic AI?", 20, YE, True)
bl(s, 0.7, 1.75, 5.4, 1.7, [
    "  Built by the Pydantic team (Samuel Colvin)",
    "  Brings type-safety and validation to LLM agents",
    "  Agent = system prompt + tools + result_type",
    "  agent.run_sync(query) → validated Pydantic model",
    "  Every step inspectable via result.all_messages()",
], 14, G)

# Key strengths
cd(s, 6.5, 1.3, 6.0, 2.2, RGBColor(0x1A, 0x30, 0x20))
tb(s, 6.7, 1.35, 5.6, 0.35, "Key Strengths", 20, GR, True)
bl(s, 6.7, 1.75, 5.6, 1.7, [
    "  Type-safe I/O: Pydantic models validate at runtime",
    "  Transparent loop: no hidden magic, explicit control",
    "  OTEL-native: automatic Langfuse traces, zero config",
    "  Multi-provider: Ollama, OpenAI, Azure, Gemini, 20+",
    "  Dependency injection: clean context passing to tools",
], 14, G)

# Architecture diagram
add_svg(s, "intro-pydantic-ai-architecture.svg", 1.5, 3.7, 10.3)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 4 — Pydantic AI: Core Concepts
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Pydantic AI — Core Concepts", 36, BL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Agent, tools, result types, and the transparent agent loop", 18, ALIGHT)

# Agent creation
cd(s, 0.5, 1.3, 6.0, 2.8, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Creating an Agent", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.1, [
    "from pydantic_ai import Agent",
    "from pydantic import BaseModel",
    "",
    "class Summary(BaseModel):",
    "    sentiment: str",
    "    key_points: list[str]",
    "",
    "agent = Agent(",
    "    model,",
    "    system_prompt='Summarize feedback.',",
    "    result_type=Summary,  # validated!",
    ")",
])

# Tool registration
cd(s, 6.7, 1.3, 6.0, 2.8, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Registering Tools", 18, GR, True)
code_block(s, 6.9, 1.8, 5.6, 2.1, [
    "@agent.tool_plain",
    "def calculate(expr: str) -> str:",
    '    """Evaluate a math expression."""',
    "    return str(eval(expr))",
    "",
    "@agent.tool",
    "def lookup(ctx: RunContext[Deps],",
    "           query: str) -> str:",
    '    """Search with injected deps."""',
    "    return ctx.deps.db.search(query)",
])

# Running + result
cd(s, 0.5, 4.3, 6.0, 2.8, CARD)
tb(s, 0.7, 4.35, 5.6, 0.35, "Running and Inspecting", 18, BL, True)
code_block(s, 0.7, 4.8, 5.6, 2.1, [
    "result = agent.run_sync(",
    '    "Analyze this customer feedback..."',
    ")",
    "",
    "# Validated Pydantic model",
    "print(result.output.sentiment)",
    "print(result.output.key_points)",
    "",
    "# Full conversation history",
    "for msg in result.all_messages():",
    "    print(msg.kind, msg.parts)",
])

# Provider examples
cd(s, 6.7, 4.3, 6.0, 2.8, CARD)
tb(s, 6.9, 4.35, 5.6, 0.35, "Multi-Provider Configuration", 18, PU, True)
code_block(s, 6.9, 4.8, 5.6, 2.1, [
    "# Ollama (local)",
    "from pydantic_ai.providers.ollama import OllamaProvider",
    "model = OpenAIChatModel('gemma4:e2b',",
    "    provider=OllamaProvider())",
    "",
    "# Azure OpenAI",
    "from pydantic_ai.providers.openai import OpenAIProvider",
    "model = OpenAIChatModel('gpt-4o',",
    "    provider=OpenAIProvider(",
    "        base_url=os.environ['AZURE_ENDPOINT'],",
    "        api_key=os.environ['AZURE_KEY']))",
])

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 5 — Pydantic AI: Langfuse Integration
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Pydantic AI — Langfuse Integration", 36, BL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Both are OTEL-native: automatic tracing with zero glue code", 18, ALIGHT)

# How it works
cd(s, 0.5, 1.3, 5.8, 2.0, CARD)
tb(s, 0.7, 1.35, 5.4, 0.35, "How It Works", 18, YE, True)
bl(s, 0.7, 1.8, 5.4, 1.3, [
    "  1. Langfuse SDK v4 starts an OTEL collector",
    "  2. Pydantic AI emits OTEL spans for each agent run",
    "  3. LLM calls, tool invocations auto-captured",
    "  4. Traces appear in Langfuse dashboard instantly",
], 14, G)

# What you get
cd(s, 6.5, 1.3, 6.0, 2.0, RGBColor(0x1A, 0x30, 0x20))
tb(s, 6.7, 1.35, 5.6, 0.35, "What You Get (Automatically)", 18, GR, True)
bl(s, 6.7, 1.8, 5.6, 1.3, [
    "  Agent run spans (name, duration, status)",
    "  LLM generation spans (model, tokens, cost)",
    "  Tool call spans (name, args, result)",
    "  Full trace tree with parent-child relationships",
], 14, G)

# Trace tree diagram
add_svg(s, "guide-pydantic-ai-trace-tree.svg", 1.5, 3.5, 10.3)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 6 — LangGraph: Overview
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "LangGraph — Overview", 36, PU, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Graph-based orchestration with stateful nodes, conditional edges, and cyclic flows", 18, ALIGHT)

# What is it?
cd(s, 0.5, 1.3, 5.8, 2.2, CARD)
tb(s, 0.7, 1.35, 5.4, 0.35, "What is LangGraph?", 20, YE, True)
bl(s, 0.7, 1.75, 5.4, 1.7, [
    "  Built by LangChain, on top of langchain-core",
    "  Models workflows as directed graphs",
    "  Nodes = Python functions, Edges = transitions",
    "  Supports cyclic graphs (not just DAGs)",
    "  graph.compile() → app.invoke({state})",
], 14, G)

# Key strengths
cd(s, 6.5, 1.3, 6.0, 2.2, RGBColor(0x1A, 0x30, 0x20))
tb(s, 6.7, 1.35, 5.6, 0.35, "Key Strengths", 20, GR, True)
bl(s, 6.7, 1.75, 5.6, 1.7, [
    "  Cyclic flows: evaluate-optimize, ReAct, plan-execute",
    "  Conditional routing: edge functions pick next node",
    "  TypedDict state: typed, validated, auto-merged",
    "  Checkpointing: resume long-running workflows",
    "  Visual: graph structure maps to architecture diagrams",
], 14, G)

# Architecture diagram
add_svg(s, "intro-langgraph-architecture.svg", 1.5, 3.7, 10.3)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 7 — LangGraph: Core Concepts
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "LangGraph — Core Concepts", 36, PU, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "StateGraph, nodes, edges, conditional routing, and compilation", 18, ALIGHT)

# State + graph setup
cd(s, 0.5, 1.3, 6.0, 2.8, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "State & Graph Definition", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.1, [
    "from langgraph.graph import StateGraph, START, END",
    "from typing import TypedDict",
    "",
    "class PipelineState(TypedDict):",
    "    feedback: str",
    "    issues: str",
    "    classification: str",
    "    summary: str",
    "",
    "graph = StateGraph(PipelineState)",
])

# Nodes
cd(s, 6.7, 1.3, 6.0, 2.8, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Nodes = Functions", 18, GR, True)
code_block(s, 6.9, 1.8, 5.6, 2.1, [
    "def extract(state: PipelineState):",
    "    # Call LLM, return partial update",
    "    issues = call_llm(state['feedback'])",
    "    return {'issues': issues}",
    "",
    "def classify(state: PipelineState):",
    "    category = call_llm(state['issues'])",
    "    return {'classification': category}",
    "",
    "graph.add_node('extract', extract)",
    "graph.add_node('classify', classify)",
])

# Edges
cd(s, 0.5, 4.3, 6.0, 2.8, CARD)
tb(s, 0.7, 4.35, 5.6, 0.35, "Edges & Conditional Routing", 18, BL, True)
code_block(s, 0.7, 4.8, 5.6, 2.1, [
    "# Fixed edges",
    "graph.add_edge(START, 'extract')",
    "graph.add_edge('extract', 'classify')",
    "",
    "# Conditional edges",
    "def route(state):",
    "    if state['score'] >= 0.7:",
    "        return 'done'",
    "    return 'retry'",
    "",
    "graph.add_conditional_edges(",
    "    'evaluate', route,",
    "    {'done': END, 'retry': 'generate'})",
])

# Compile + invoke
cd(s, 6.7, 4.3, 6.0, 2.8, CARD)
tb(s, 6.9, 4.35, 5.6, 0.35, "Compile & Invoke", 18, PU, True)
code_block(s, 6.9, 4.8, 5.6, 2.1, [
    "# Compile into a runnable app",
    "app = graph.compile()",
    "",
    "# Invoke with initial state",
    "result = app.invoke({",
    "    'feedback': 'The product was great...'",
    "})",
    "",
    "# Access final state",
    "print(result['classification'])",
    "print(result['summary'])",
])

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 8 — LangGraph: Langfuse Integration
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "LangGraph — Langfuse Integration", 36, PU, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Manual tracing via @observe decorator and traced_llm_call()", 18, ALIGHT)

# How it works
cd(s, 0.5, 1.3, 5.8, 2.2, CARD)
tb(s, 0.7, 1.35, 5.4, 0.35, "Integration Approach", 18, YE, True)
bl(s, 0.7, 1.8, 5.4, 1.7, [
    "  LangGraph does NOT auto-emit OTEL spans",
    "  This project uses @observe on each node function",
    "  LLM calls wrapped with traced_llm_call()",
    "  Each node becomes a span in Langfuse",
    "  Conditional edges visible as trace structure",
], 14, G)

# Code example
cd(s, 6.5, 1.3, 6.0, 2.2, CARD)
tb(s, 6.7, 1.35, 5.6, 0.35, "Tracing Pattern", 18, GR, True)
code_block(s, 6.7, 1.8, 5.6, 1.5, [
    "@observe(name='extract')",
    "def extract(state: PipelineState):",
    "    issues = traced_llm_call(",
    "        'Extract key issues',",
    "        state['feedback'],",
    "        name='extract-llm'",
    "    )",
    "    return {'issues': issues}",
])

# Trace tree
add_svg(s, "guide-langgraph-trace-tree.svg", 1.5, 3.7, 10.3)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 9 — smolagents: Overview
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "smolagents — Overview", 36, TL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Minimal, educational, agent-native framework by Hugging Face", 18, ALIGHT)

# What is it?
cd(s, 0.5, 1.3, 5.8, 2.2, CARD)
tb(s, 0.7, 1.35, 5.4, 0.35, "What is smolagents?", 20, YE, True)
bl(s, 0.7, 1.75, 5.4, 1.7, [
    "  Created by Hugging Face",
    "  Core is ~1,000 lines — read it in an afternoon",
    "  Agent-native: ReAct loop is the default behavior",
    "  Two agent types: ToolCallingAgent, CodeAgent",
    "  OpenAI-compatible: works with any /v1/chat endpoint",
], 14, G)

# Key strengths
cd(s, 6.5, 1.3, 6.0, 2.2, RGBColor(0x1A, 0x30, 0x20))
tb(s, 6.7, 1.35, 5.6, 0.35, "Key Strengths", 20, GR, True)
bl(s, 6.7, 1.75, 5.6, 1.7, [
    "  Minimal surface area: @tool + ToolCallingAgent",
    "  Educational: understand the full framework",
    "  Built-in ReAct: think → act → observe loop",
    "  OTEL-native: auto Langfuse tracing",
    "  Docstring-driven: docstring = tool JSON schema",
], 14, G)

# Architecture diagram
add_svg(s, "intro-smolagents-architecture.svg", 1.5, 3.7, 10.3)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 10 — smolagents: Core Concepts
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "smolagents — Core Concepts", 36, TL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Tools, agents, models, and the built-in ReAct loop", 18, ALIGHT)

# Tool definition
cd(s, 0.5, 1.3, 6.0, 2.8, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Defining Tools", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.1, [
    "from smolagents import tool",
    "",
    "@tool",
    "def calculate(expression: str) -> str:",
    '    """Evaluate a math expression.',
    "    ",
    "    Args:",
    "        expression: Math expression to eval",
    '    """',
    "    return str(eval(expression))",
    "",
    "# Docstring → tool description for LLM",
    "# Type hints → JSON schema automatically",
])

# Agent setup
cd(s, 6.7, 1.3, 6.0, 2.8, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Creating and Running Agents", 18, GR, True)
code_block(s, 6.9, 1.8, 5.6, 2.1, [
    "from smolagents import (",
    "    ToolCallingAgent,",
    "    OpenAIServerModel,",
    ")",
    "",
    "model = OpenAIServerModel(",
    "    model_id='gemma4:e2b',",
    "    api_base='http://localhost:11434/v1',",
    "    api_key='ollama',",
    ")",
    "",
    "agent = ToolCallingAgent(",
    "    tools=[calculate], model=model,",
    "    max_steps=5,",
    ")",
])

# Running + inspecting
cd(s, 0.5, 4.3, 6.0, 2.8, CARD)
tb(s, 0.7, 4.35, 5.6, 0.35, "Running and Inspecting", 18, BL, True)
code_block(s, 0.7, 4.8, 5.6, 2.1, [
    "# Run the agent",
    "result = agent.run(",
    "    'What is 42 * 17 + 3?'",
    ")",
    "print(result)  # '717'",
    "",
    "# Inspect the ReAct steps",
    "for step in agent.step_log:",
    "    print(step.tool_calls)",
    "    print(step.observations)",
])

# CodeAgent alternative
cd(s, 6.7, 4.3, 6.0, 2.8, CARD)
tb(s, 6.9, 4.35, 5.6, 0.35, "CodeAgent (Alternative)", 18, RD, True)
code_block(s, 6.9, 4.8, 5.6, 1.2, [
    "from smolagents import CodeAgent",
    "",
    "# Generates Python code instead",
    "# of structured tool calls",
    "agent = CodeAgent(",
    "    tools=[calculate], model=model,",
    ")",
])
bl(s, 6.9, 6.1, 5.6, 0.8, [
    "  CodeAgent writes and executes Python code",
    "  More flexible but requires sandboxing",
    "  ToolCallingAgent preferred for production",
], 13, G)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 11 — smolagents: Langfuse Integration
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "smolagents — Langfuse Integration", 36, TL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "OTEL-native: automatic tracing when Langfuse environment variables are set", 18, ALIGHT)

# How it works
cd(s, 0.5, 1.3, 5.8, 2.0, CARD)
tb(s, 0.7, 1.35, 5.4, 0.35, "How It Works", 18, YE, True)
bl(s, 0.7, 1.8, 5.4, 1.3, [
    "  1. Set LANGFUSE_PUBLIC_KEY, SECRET_KEY, HOST",
    "  2. Initialize Langfuse() client before agent runs",
    "  3. smolagents auto-emits OTEL spans",
    "  4. Agent loop, tool calls, LLM gens all traced",
], 14, G)

# What you get
cd(s, 6.5, 1.3, 6.0, 2.0, RGBColor(0x1A, 0x30, 0x20))
tb(s, 6.7, 1.35, 5.6, 0.35, "What Gets Traced (Automatically)", 18, GR, True)
bl(s, 6.7, 1.8, 5.6, 1.3, [
    "  Agent run (root span with total duration)",
    "  Each ReAct step (think → act → observe)",
    "  Tool invocations (name, arguments, result)",
    "  LLM generations (model, input/output tokens)",
], 14, G)

# Trace tree diagram
add_svg(s, "guide-smolagents-trace-tree.svg", 1.5, 3.5, 10.3)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 12 — Side-by-Side Comparison
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Side-by-Side Comparison", 36, W, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Same task (Pipeline Chain), three different approaches", 18, ALIGHT)

# Headers
cd(s, 0.5, 1.2, 12.3, 0.45, ACCENT)
tb(s, 0.7, 1.22, 3.8, 0.4, "Pydantic AI", 14, W, True)
tb(s, 4.7, 1.22, 3.8, 0.4, "LangGraph", 14, W, True)
tb(s, 8.7, 1.22, 3.8, 0.4, "smolagents", 14, W, True)

# Comparison rows
dimensions = [
    ("Setup", "Agent(model, prompt, result_type)", "StateGraph(TypedDict)", "ToolCallingAgent(tools, model)", 1.75),
    ("Define logic", "@agent.tool_plain decorator", "def node(state) → partial dict", "@tool decorator + docstring", 2.45),
    ("Run", "agent.run_sync(query)", "app.invoke({initial_state})", "agent.run(query)", 3.15),
    ("Flow control", "Agent loop (auto)", "Edges + conditional edges", "ReAct loop (built-in)", 3.85),
    ("State", "result_type (Pydantic model)", "TypedDict (merged updates)", "Internal agent memory", 4.55),
    ("Langfuse", "Auto (OTEL spans)", "Manual (@observe + traced_llm_call)", "Auto (OTEL spans)", 5.25),
    ("Best for", "Type-safe, validated outputs", "Complex flows, cyclic patterns", "Quick demos, learning agents", 5.95),
]

for label, pydantic_val, langgraph_val, smolagents_val, y in dimensions:
    row_h = 0.6
    bgc = CARD if dimensions.index((label, pydantic_val, langgraph_val, smolagents_val, y)) % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
    # Label
    cd(s, 0.5, y, 12.3, row_h, bgc)
    tb(s, 0.6, y + 0.05, 1.5, 0.4, label, 13, YE, True)
    # Values
    tb(s, 2.2, y + 0.05, 2.5, 0.4, pydantic_val, 11, BL)
    tb(s, 4.8, y + 0.05, 3.5, 0.4, langgraph_val, 11, PU)
    tb(s, 8.8, y + 0.05, 3.8, 0.4, smolagents_val, 11, TL)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 13 — When to Use Which Framework
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "When to Use Which Framework", 36, W, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Match the framework to your task requirements", 18, ALIGHT)

# Pydantic AI scenarios
cd(s, 0.5, 1.3, 3.9, 4.2, RGBColor(0x1E, 0x30, 0x50))
tb(s, 0.7, 1.35, 3.5, 0.4, "Use Pydantic AI when...", 18, BL, True)
bl(s, 0.7, 1.85, 3.5, 3.5, [
    "  You need validated, typed outputs",
    "  Building production pipelines",
    "  Sequential or parallel chains",
    "  Multiple LLM providers needed",
    "  Clean dependency injection",
    "  Auto observability is important",
    "  Router or tool-use patterns",
    "",
    "  Patterns: Pipeline, Router,",
    "  Parallelization, Tool-Use,",
    "  Evaluator-Optimizer",
], 13, G)

# LangGraph scenarios
cd(s, 4.6, 1.3, 3.9, 4.2, RGBColor(0x25, 0x1A, 0x40))
tb(s, 4.8, 1.35, 3.5, 0.4, "Use LangGraph when...", 18, PU, True)
bl(s, 4.8, 1.85, 3.5, 3.5, [
    "  Workflow has cycles or loops",
    "  Complex conditional routing",
    "  State must be tracked explicitly",
    "  Need checkpointing / resumption",
    "  Architecture is naturally a graph",
    "  Multi-agent coordination",
    "  Evaluate-optimize patterns",
    "",
    "  Patterns: ReAct, Planning,",
    "  Multi-Agent, Eval-Opt,",
    "  any cyclic pattern",
], 13, G)

# smolagents scenarios
cd(s, 8.7, 1.3, 3.9, 4.2, RGBColor(0x1A, 0x30, 0x25))
tb(s, 8.9, 1.35, 3.5, 0.4, "Use smolagents when...", 18, TL, True)
bl(s, 8.9, 1.85, 3.5, 3.5, [
    "  Learning agent fundamentals",
    "  Quick prototypes and demos",
    "  ReAct is the right pattern",
    "  Want to read the framework source",
    "  Minimal dependencies preferred",
    "  Educational workshops",
    "  Simple tool-calling agents",
    "",
    "  Patterns: ReAct (native),",
    "  Tool-Use, Planning,",
    "  educational demos",
], 13, G)

# Decision flowchart summary
cd(s, 0.5, 5.8, 12.1, 1.3, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.7, 5.85, 12, 0.35, "Quick Decision Guide", 18, YE, True)
tb(s, 0.7, 6.25, 12, 0.7,
   "Need type-safe outputs? → Pydantic AI    |    "
   "Complex cyclic flows? → LangGraph    |    "
   "Learning or quick demo? → smolagents    |    "
   "Not sure? → Start with Pydantic AI",
   14, W)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 14 — Lab Overview
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "7 Labs — 3 Frameworks Each", 36, W, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Every pattern in 3 frameworks x 2 variants (standard + barebone) = 42 runnable scripts", 18, ALIGHT)

# Header row
cd(s, 0.5, 1.2, 12.3, 0.45, ACCENT)
tb(s, 0.6, 1.22, 0.5, 0.4, "#", 13, W, True)
tb(s, 1.1, 1.22, 2.2, 0.4, "Pattern", 13, W, True)
tb(s, 3.4, 1.22, 3.0, 0.4, "Pydantic AI", 13, BL, True)
tb(s, 6.5, 1.22, 3.0, 0.4, "LangGraph", 13, PU, True)
tb(s, 9.6, 1.22, 3.0, 0.4, "smolagents", 13, TL, True)

labs = [
    ("01", "Pipeline Chain", "3 typed agents, sequential", "StateGraph, 3 nodes, edges", "3 tools in orchestrator agent"),
    ("02", "Router", "Classify + dispatch agents", "Conditional edges routing", "Router tool + handler tools"),
    ("03", "Parallelization", "asyncio.gather() agents", "Fan-out / fan-in nodes", "Sequential (no native parallel)"),
    ("04", "Eval-Optimizer", "While loop + 2 agents", "Cyclic graph (native!)", "Eval tool + retry logic"),
    ("05", "Tool Use", "@tool_plain decorators", "Tool nodes + traced calls", "@tool decorator + agent"),
    ("06", "ReAct Agent", "Agent loop (implicit)", "Graph cycle: think→act→obs", "Native ReAct (built-in!)"),
    ("07", "Planning Agent", "Planner + executor agents", "Plan node → execute nodes", "Planning tool + step tools"),
]

for i, (num, pattern, pyd, lg, sma) in enumerate(labs):
    y = 1.75 + i * 0.72
    bgc = CARD if i % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
    cd(s, 0.5, y, 12.3, 0.65, bgc)
    color = [GR, BL, PU, YE, OR, RD, TL][i]
    tb(s, 0.6, y + 0.07, 0.5, 0.35, num, 14, color, True)
    tb(s, 1.1, y + 0.07, 2.2, 0.35, pattern, 13, W, True)
    tb(s, 3.4, y + 0.07, 3.0, 0.5, pyd, 11, G)
    tb(s, 6.5, y + 0.07, 3.0, 0.5, lg, 11, G)
    tb(s, 9.6, y + 0.07, 3.0, 0.5, sma, 11, G)

# Footer
cd(s, 0.5, 6.9, 12.3, 0.4, RGBColor(0x20, 0x30, 0x20))
tb(s, 0.8, 6.93, 12, 0.35,
   "All labs include full Langfuse tracing — see labs/ directory for runnable scripts", 13, GR)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 15 — Key Takeaways
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Key Takeaways", 36, W, True)

takeaways = [
    ("Pydantic AI is your default", "Type-safe, transparent, OTEL-native — covers most production patterns", BL),
    ("LangGraph for complex flows", "When you need cycles, conditional routing, or explicit graph structure", PU),
    ("smolagents for learning", "Read the source, understand ReAct, prototype quickly", TL),
    ("All three trace to Langfuse", "Observability is consistent — compare frameworks on the same dashboard", GR),
    ("42 runnable implementations", "7 patterns × 3 frameworks × 2 variants (standard + barebone) — run, compare, learn", YE),
    ("Start simple, add complexity", "Pydantic AI pipeline → LangGraph cycles → smolagents experiments", OR),
]

for i, (title, desc, color) in enumerate(takeaways):
    y = 1.0 + i * 1.0
    cd(s, 0.8, y, 11.7, 0.85)
    tb(s, 1.1, y + 0.05, 0.5, 0.4, str(i + 1), 22, color, True, PP_ALIGN.CENTER)
    tb(s, 1.7, y + 0.05, 3.5, 0.4, title, 18, color, True)
    tb(s, 5.5, y + 0.05, 6.8, 0.7, desc, 15, W)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 16 — References
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.3, 11.7, 0.6, "References & Further Reading", 36, W, True)

refs = [
    ("Pydantic AI Guide", "docs/guide-pydantic-ai.md", "Installation, model config, core concepts, Langfuse integration", BL),
    ("LangGraph Guide", "docs/guide-langgraph.md", "StateGraph, nodes, edges, conditional routing, tracing", PU),
    ("smolagents Guide", "docs/guide-smolagents.md", "ToolCallingAgent, @tool decorator, OTEL tracing", TL),
    ("Framework Comparison", "docs/agentic-framework-comparison.md", "12 frameworks evaluated across 10 dimensions", YE),
    ("Labs Guide", "docs/labs-guide.md", "7 hands-on labs with framework comparisons", GR),
    ("Architecture Reference", "docs/agentic-architectures-reference.md", "15 patterns with diagrams and data flows", ALIGHT),
    ("Known Issues", "docs/known-issues-and-fixes.md", "SDK v4 pitfalls and workarounds for all three frameworks", OR),
]

for i, (name, path, desc, color) in enumerate(refs):
    y = 1.2 + i * 0.78
    cd(s, 0.8, y, 11.7, 0.7, CARD)
    tb(s, 1.1, y + 0.05, 3.0, 0.3, name, 17, color, True)
    tb(s, 4.3, y + 0.05, 3.5, 0.3, path, 12, GR)
    tb(s, 8.0, y + 0.05, 4.3, 0.3, desc, 12, G)

tb(s, 0.8, 7.0, 11.7, 0.3,
   "Pydantic AI (ai.pydantic.dev)  |  LangGraph (langchain-ai.github.io/langgraph)  |  smolagents (huggingface.co/docs/smolagents)",
   12, G, False, PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════
out = "langfuse-frameworks-intro.pptx"
prs.save(out)
print(f"Presentation saved to: {out}")
