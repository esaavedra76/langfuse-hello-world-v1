#!/usr/bin/env python3
"""Generate the Pydantic AI Guide presentation — deep dive with learning journey."""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "docs" / "images"
PPTX_IMAGES = IMAGES / "pptx"


def add_svg(slide, svg_path: str, left, top, width, max_height=None):
    from PIL import Image as _PILImage
    if max_height is None:
        max_height = 7.5 - top - 0.1
    png_name = Path(svg_path).stem + ".png"
    png_path = PPTX_IMAGES / png_name
    try:
        img = _PILImage.open(png_path)
        nat_w, nat_h = img.size
        aspect = nat_h / nat_w if nat_w else 1
        rendered_h = width * aspect
        if rendered_h > max_height:
            width = max_height / aspect
        slide.shapes.add_picture(str(png_path), Inches(left), Inches(top), Inches(width))
    except Exception:
        tb(slide, left, top, width, 0.3, f"[diagram: {png_name}]", 10, G)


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
    cd(s, l, t, w, h, RGBColor(0x15, 0x15, 0x25))
    tx = s.shapes.add_textbox(Inches(l + 0.15), Inches(t + 0.1), Inches(w - 0.3), Inches(h - 0.2))
    tf = tx.text_frame; tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.font.size = Pt(sz); p.font.color.rgb = TL
        p.font.name = "Consolas"; p.space_after = Pt(2)
    return tf

def section_divider(title, subtitle, color):
    s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
    cd(s, 0, 3.0, 13.333, 0.06, color)
    tb(s, 1, 2.0, 11.3, 0.8, title, 40, color, True, PP_ALIGN.CENTER)
    tb(s, 1, 3.3, 11.3, 0.5, subtitle, 18, G, False, PP_ALIGN.CENTER)
    return s


# ══════════════════════════════════════════════════════════════════════════
# SLIDE 1 — Title
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 1, 1.2, 11.3, 1, "Pydantic AI — Complete Guide", 44, W, True, PP_ALIGN.CENTER)
tb(s, 1, 2.4, 11.3, 0.8, "From First Agent to Production Observability", 28, BL, False, PP_ALIGN.CENTER)
tb(s, 1, 3.5, 11.3, 0.5, "Type-safe agents  |  Multi-provider  |  OTEL-native Langfuse tracing", 18, G, False, PP_ALIGN.CENTER)

cd(s, 3.5, 4.8, 6.3, 0.5, RGBColor(0x1E, 0x30, 0x50))
tb(s, 3.5, 4.83, 6.3, 0.4, "Quick-start  |  Core Concepts  |  Patterns  |  Pitfalls  |  Debugging", 14, BL, False, PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 2 — Learning Journey
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Learning Journey", 36, BL, True)
tb(s, 0.8, 0.7, 11.7, 0.3, "Progressive path from first agent to production", 16, ALIGHT)

# Dedicated diagram slide
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "Pydantic AI — Learning Journey & Top Pitfalls", 32, BL, True)
add_svg(s, "guide-pydantic-ai-quickstart.svg", 0.8, 0.8, 11.5)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Quick-Start", "Your first agent in 5 minutes", BL)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Quick-Start: Minimal Agent
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Quick-Start: Minimal Agent", 36, BL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "From zero to running agent in 15 lines", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 3.0, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Step 1: Plain Text Agent", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.3, [
    "from pydantic_ai import Agent",
    "from pydantic_ai.models.openai import OpenAIChatModel",
    "from pydantic_ai.providers.ollama import OllamaProvider",
    "",
    "model = OpenAIChatModel(",
    "    'gemma4:e2b',",
    "    provider=OllamaProvider(),",
    ")",
    "",
    "agent = Agent(model,",
    "    system_prompt='You are a helpful assistant.')",
    "",
    "result = agent.run_sync('What is Python?')",
    "print(result.output)  # plain string",
])

cd(s, 6.7, 1.3, 6.0, 3.0, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Step 2: Structured Output", 18, GR, True)
code_block(s, 6.9, 1.8, 5.6, 2.3, [
    "from pydantic import BaseModel",
    "",
    "class Sentiment(BaseModel):",
    "    mood: str          # positive/negative/neutral",
    "    confidence: float   # 0.0 to 1.0",
    "    summary: str",
    "",
    "agent = Agent(model,",
    "    system_prompt='Analyze sentiment.',",
    "    result_type=Sentiment,  # validated!",
    ")",
    "",
    "result = agent.run_sync('Great product!')",
    "print(result.output.mood)       # 'positive'",
    "print(result.output.confidence) # 0.95",
])

cd(s, 0.5, 4.5, 12.3, 2.8, CARD)
tb(s, 0.7, 4.55, 12, 0.35, "Step 3: Add a Tool", 18, BL, True)
code_block(s, 0.7, 5.0, 5.6, 2.1, [
    "@agent.tool_plain",
    "def calculate(expression: str) -> str:",
    '    """Evaluate a math expression.',
    "    ",
    "    Use this when the user asks for",
    "    a calculation.",
    '    """',
    "    return str(eval(expression))",
    "",
    "# Agent now decides when to call calc",
    "result = agent.run_sync('What is 42*17?')",
])
bl(s, 6.7, 5.0, 5.6, 2.0, [
    "  Key points:",
    "  1. @tool_plain for stateless tools",
    "  2. Docstring tells the agent WHEN to use it",
    "  3. Type hints generate JSON schema for model",
    "  4. Return value becomes agent's observation",
    "  5. Agent loop: reason → call tool → observe → repeat",
    "",
    "  Next: Add Langfuse with @observe + propagate_attributes",
    "  (see Langfuse Integration slide)",
], 13, G)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Core Concepts", "Agent, providers, tools, structured output, dependency injection", BL)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Core Classes
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Core Classes & Type System", 36, BL, True)
tb(s, 0.8, 0.7, 11.7, 0.3, "Agent, OpenAIChatModel, Result, RunContext, ModelSettings", 16, ALIGHT)

# Dedicated diagram slide
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "Pydantic AI — Class Hierarchy", 32, BL, True)
add_svg(s, "intro-pydantic-ai-class-hierarchy.svg", 0.8, 0.8, 11.5)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Decorators
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Decorators: @tool_plain vs @tool vs @observe", 36, BL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Three decorators for tools, dependencies, and tracing", 18, ALIGHT)

cd(s, 0.5, 1.3, 4.0, 3.0, RGBColor(0x1E, 0x30, 0x50))
tb(s, 0.7, 1.35, 3.6, 0.35, "@agent.tool_plain", 16, BL, True)
bl(s, 0.7, 1.8, 3.6, 2.3, [
    "  Stateless tool — no context",
    "  Params: user-defined only",
    "  Docstring → tool description",
    "  Type hints → JSON schema",
    "  Return: str (observation)",
    "",
    "  Use for: simple tools like",
    "  calculators, formatters,",
    "  stateless lookups",
], 12, G)

cd(s, 4.7, 1.3, 4.0, 3.0, RGBColor(0x25, 0x1A, 0x40))
tb(s, 4.9, 1.35, 3.6, 0.35, "@agent.tool", 16, PU, True)
bl(s, 4.9, 1.8, 3.6, 2.3, [
    "  Context-aware tool",
    "  First param: RunContext[Deps]",
    "  Access ctx.deps for shared state",
    "  DB connections, caches, APIs",
    "  Type-safe dependency injection",
    "",
    "  Use for: tools needing shared",
    "  resources like databases,",
    "  API clients, caches",
], 12, G)

cd(s, 8.9, 1.3, 3.9, 3.0, RGBColor(0x1A, 0x30, 0x25))
tb(s, 9.1, 1.35, 3.5, 0.35, "@observe()", 16, GR, True)
bl(s, 9.1, 1.8, 3.5, 2.3, [
    "  Langfuse trace span",
    "  Wraps pipeline functions",
    "  Creates parent span",
    "  Child agents auto-nest",
    "  From langfuse package",
    "",
    "  Use for: wrapping pipeline",
    "  functions, grouping multiple",
    "  agent calls under one trace",
], 12, G)

# Code examples
cd(s, 0.5, 4.5, 6.0, 2.8, CARD)
tb(s, 0.7, 4.55, 5.6, 0.35, "Dependency Injection Pattern", 16, YE, True)
code_block(s, 0.7, 5.0, 5.6, 2.1, [
    "class MyDeps:",
    "    database: Database",
    "    cache: Cache",
    "",
    "agent = Agent(model, deps_type=MyDeps)",
    "",
    "@agent.tool",
    "def lookup(ctx: RunContext[MyDeps],",
    "           query: str) -> str:",
    '    """Search the database."""',
    "    return ctx.deps.database.search(query)",
])

cd(s, 6.7, 4.5, 6.0, 2.8, CARD)
tb(s, 6.9, 4.55, 5.6, 0.35, "Multi-Provider Configuration", 16, OR, True)
code_block(s, 6.9, 5.0, 5.6, 2.1, [
    "# Ollama (local)",
    "model = OpenAIChatModel('gemma4:e2b',",
    "    provider=OllamaProvider())",
    "",
    "# Azure OpenAI",
    "model = OpenAIChatModel('gpt-4o',",
    "    provider=OpenAIProvider(",
    "        base_url=AZURE_ENDPOINT + '/openai/',",
    "        api_key=AZURE_KEY))",
    "",
    "# Auto-detect via LLM_PROVIDER env var",
    "model = get_pydantic_model()  # _lab_common",
])

# ══════════════════════════════════════════════════════════════════════════
section_divider("Langfuse Integration", "OTEL-native: automatic tracing with zero glue code", GR)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Langfuse Integration
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Langfuse Integration", 36, GR, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Both OTEL-native — automatic tracing, scoring, context propagation", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 3.0, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Tracing Pattern", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.3, [
    "from langfuse import get_client, observe",
    "from langfuse import propagate_attributes",
    "",
    "langfuse = get_client()  # reads env vars",
    "",
    "@observe(name='my-pipeline')",
    "def run_pipeline(query: str):",
    "    langfuse.update_current_span(",
    "        input=query, metadata={...})",
    "    result = agent.run_sync(query)  # auto-traced",
    "    langfuse.update_current_span(",
    "        output=result.output)",
    "    return result",
])

cd(s, 6.7, 1.3, 6.0, 3.0, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Context & Scoring", 18, GR, True)
code_block(s, 6.9, 1.8, 5.6, 2.3, [
    "# Propagate tags, user_id, session_id",
    "with propagate_attributes(",
    "    tags=['lab-01', 'pydantic-ai'],",
    "    user_id='alice',",
    "    session_id='sess-1',",
    "):",
    "    result = run_pipeline(query)",
    "",
    "# Score the trace",
    "from labs._lab_common import score_trace",
    "score_trace('quality', 0.9,",
    "    comment='Good response')",
    "score_trace('valid', True,",
    "    data_type='BOOLEAN')",
])

# What you get
cd(s, 0.5, 4.5, 12.3, 0.6, RGBColor(0x1A, 0x30, 0x20))
tb(s, 0.7, 4.53, 12, 0.5,
   "Auto-captured: agent run spans, LLM generation spans (model, tokens, cost), tool call spans (name, args, result), full trace tree",
   14, GR)

# Trace tree diagram on dedicated slide
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "Pydantic AI — Langfuse Trace Tree", 32, GR, True)
add_svg(s, "guide-pydantic-ai-trace-tree.svg", 1.0, 0.9, 11.3)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Common Pitfalls & Fixes", "The mistakes everyone makes — and how to fix them", RD)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Pitfalls
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Common Pitfalls & Fixes", 36, RD, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Six mistakes everyone makes — with concrete fixes", 18, ALIGHT)

pitfalls = [
    ("Missing/vague tool docstring", "Agent ignores the tool", "Write detailed docstring with use-case description", RD),
    ("No max_tokens for thinking models", "Reasoning exhausts token budget", "ModelSettings(max_tokens=2048) or higher", OR),
    ("Tool returns None instead of str", "Agent gets empty observation", "Always return str(...) from tools", YE),
    ("RunContext[T] type mismatch", "Runtime error on tool call", "Match deps_type= on Agent with RunContext[T]", BL),
    ("Complex result_type → validation loops", "Model retries indefinitely", "Simplify schema, add Field(description=...)", PU),
    ("Forgetting await on async gather", "Coroutine object, no result", "r1, r2 = await asyncio.gather(...)", TL),
]

for i, (problem, symptom, fix, color) in enumerate(pitfalls):
    y = 1.3 + i * 0.95
    cd(s, 0.5, y, 12.3, 0.85, CARD)
    tb(s, 0.7, y + 0.02, 0.4, 0.35, str(i + 1), 18, color, True)
    tb(s, 1.2, y + 0.02, 3.5, 0.35, problem, 14, color, True)
    tb(s, 1.2, y + 0.42, 3.5, 0.3, symptom, 11, G)
    tb(s, 5.0, y + 0.02, 7.5, 0.35, "Fix: " + fix, 13, GR)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Debugging & Advanced Patterns", "When things go wrong — and patterns from the labs", BL)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Debugging
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Step-by-Step Debugging", 36, BL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, '"My agent is calling the wrong tool" — how to diagnose and fix', 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 3.0, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "1. Inspect Message History", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.3, [
    "result = agent.run_sync(query)",
    "",
    "for msg in result.all_messages():",
    "    print(f'{msg.kind}:')",
    "    for part in getattr(msg, 'parts', []):",
    "        if hasattr(part, 'tool_name'):",
    "            print(f'  Tool: {part.tool_name}')",
    "            print(f'  Args: {part.args}')",
    "        elif hasattr(part, 'content'):",
    "            print(f'  Text: {part.content[:80]}')",
])

cd(s, 6.7, 1.3, 6.0, 3.0, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "2. Common Causes & Fixes", 18, GR, True)
bl(s, 6.9, 1.8, 5.6, 2.3, [
    "  Vague docstrings → Model can't distinguish tools",
    "     Fix: be specific about WHEN to use each tool",
    "",
    "  Missing system prompt guidance →",
    "     Fix: add 'Use calculate for math' to system_prompt",
    "",
    "  Wrong parameter types →",
    "     Fix: check type hints match what model sends",
    "",
    "  Too many similar tools →",
    "     Fix: consolidate or add discriminating descriptions",
], 12, G)

# Advanced patterns
cd(s, 0.5, 4.5, 12.3, 2.8, CARD)
tb(s, 0.7, 4.55, 12, 0.35, "Advanced Patterns from Labs", 18, PU, True)

patterns = [
    ("Chaining Agents", "Lab 01", "output = agent1.run_sync(input); agent2.run_sync(output)", BL),
    ("Dynamic Dispatch", "Lab 02", "handlers = {'tech': tech_agent, ...}; handlers[category].run_sync()", PU),
    ("Parallel Execution", "Lab 03", "r1, r2 = await asyncio.gather(a1.run(i1), a2.run(i2))", TL),
    ("Tool Call Scoring", "Lab 05", "tools = [p.tool_name for msg in result.all_messages() for p in ...]", YE),
]
for i, (name, lab, code, color) in enumerate(patterns):
    y = 5.0 + i * 0.55
    tb(s, 0.9, y, 2.0, 0.3, name, 13, color, True)
    tb(s, 3.0, y, 0.8, 0.3, lab, 11, G)
    tb(s, 4.0, y, 8.5, 0.3, code, 10, TL)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Architecture diagram (dedicated)
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "Pydantic AI — Architecture Overview", 32, BL, True)
add_svg(s, "intro-pydantic-ai-architecture.svg", 1.0, 0.9, 11.3)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Key Takeaways
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Key Takeaways", 36, W, True)

takeaways = [
    ("Start with Agent + run_sync", "No tools, no types — get something running first", BL),
    ("Add result_type for validation", "Pydantic models enforce output schema at runtime", GR),
    ("Docstrings are tool descriptions", "Model reads them to decide when to call each tool", YE),
    ("OTEL does the tracing work", "Langfuse captures everything automatically — zero glue code", OR),
    ("Inspect result.all_messages()", "The single most useful debugging tool for agent behavior", PU),
    ("Fix pitfalls systematically", "Docstrings, max_tokens, str returns — check these first", RD),
]
for i, (title, desc, color) in enumerate(takeaways):
    y = 1.0 + i * 1.0
    cd(s, 0.8, y, 11.7, 0.85)
    tb(s, 1.1, y + 0.05, 0.5, 0.4, str(i + 1), 22, color, True, PP_ALIGN.CENTER)
    tb(s, 1.7, y + 0.05, 3.8, 0.4, title, 18, color, True)
    tb(s, 5.7, y + 0.05, 6.8, 0.7, desc, 15, W)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — References
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.3, 11.7, 0.6, "References", 36, W, True)

refs = [
    ("Full Guide", "docs/guide-pydantic-ai.md", "Complete reference with all code examples", BL),
    ("Pydantic AI Docs", "ai.pydantic.dev", "Official documentation", GR),
    ("Labs", "labs/lab01-11/pydantic_ai_*.py", "11 patterns × standard + barebone + OCR variants", YE),
    ("Framework Comparison", "docs/agentic-framework-comparison.md", "Pydantic AI vs LangGraph vs smolagents", PU),
    ("Implementation Notes", "docs/implementation-notes.md", "Provider workarounds and compatibility", OR),
]
for i, (name, path, desc, color) in enumerate(refs):
    y = 1.2 + i * 0.85
    cd(s, 0.8, y, 11.7, 0.75, CARD)
    tb(s, 1.1, y + 0.08, 3.0, 0.3, name, 16, color, True)
    tb(s, 4.3, y + 0.08, 3.5, 0.3, path, 12, GR)
    tb(s, 8.0, y + 0.08, 4.3, 0.3, desc, 12, G)

# ══════════════════════════════════════════════════════════════════════════
out = str(ROOT / "langfuse-guide-pydantic-ai.pptx")
prs.save(out)
print(f"Presentation saved to: {out}")
