#!/usr/bin/env python3
"""Generate the smolagents Guide presentation — deep dive with learning journey."""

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

BG = RGBColor(0x1A, 0x1A, 0x2E); CARD = RGBColor(0x25, 0x25, 0x40)
ACCENT = RGBColor(0x6C, 0x5C, 0xE7); ALIGHT = RGBColor(0xA2, 0x9B, 0xFE)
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

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 1 — Title
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 1, 1.2, 11.3, 1, "smolagents — Complete Guide", 44, W, True, PP_ALIGN.CENTER)
tb(s, 1, 2.4, 11.3, 0.8, "From @tool to Production ReAct Agent", 28, TL, False, PP_ALIGN.CENTER)
tb(s, 1, 3.5, 11.3, 0.5, "Minimal framework  |  @tool decorator  |  ReAct loop  |  OTEL-native tracing", 18, G, False, PP_ALIGN.CENTER)
cd(s, 3.5, 4.8, 6.3, 0.5, RGBColor(0x1A, 0x30, 0x25))
tb(s, 3.5, 4.83, 6.3, 0.4, "Quick-start  |  @tool Deep Dive  |  Memory  |  Pitfalls  |  Debugging", 14, TL, False, PP_ALIGN.CENTER)

# SLIDE — Learning Journey Diagram
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "smolagents — Learning Journey & Top Pitfalls", 32, TL, True)
add_svg(s, "guide-smolagents-quickstart.svg", 0.8, 0.8, 11.5)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Quick-Start", "Your first agent in 5 minutes", TL)

s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Quick-Start: Minimal Agent", 36, TL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "One @tool + ToolCallingAgent = working ReAct agent", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 3.2, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Step 1: Define Tool + Run Agent", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.5, [
    "from smolagents import tool, ToolCallingAgent",
    "from smolagents import OpenAIServerModel",
    "",
    "@tool",
    "def calculate(expression: str) -> str:",
    '    """Evaluate a math expression.',
    "    Args:",
    "        expression: Math expression to evaluate.",
    '    """',
    "    return str(eval(expression))",
    "",
    "model = OpenAIServerModel('gemma4:e2b',",
    "    api_base='http://localhost:11434/v1',",
    "    api_key='ollama')",
    "agent = ToolCallingAgent(tools=[calculate],",
    "    model=model, max_steps=5)",
    "print(agent.run('What is 42 * 17?'))",
])

cd(s, 6.7, 1.3, 6.0, 3.2, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Step 2: Inspect the ReAct Steps", 18, GR, True)
code_block(s, 6.9, 1.8, 5.6, 1.3, [
    "# After agent.run(), inspect what happened",
    "for step in agent.memory.steps:",
    "    if hasattr(step, 'tool_calls'):",
    "        for tc in step.tool_calls:",
    "            print(f'Tool: {tc.name}')",
    "            print(f'Args: {tc.arguments}')",
    "    if hasattr(step, 'model_output'):",
    "        print(f'Reasoning: {step.model_output}')",
])
bl(s, 6.9, 3.2, 5.6, 1.2, [
    "  Key insight: agent.memory.steps is your",
    "  single source of truth for debugging:",
    "  • Which tools were called (and in what order)",
    "  • What arguments were passed",
    "  • The agent's reasoning at each step",
], 12, G)

# Critical @tool rule
cd(s, 0.5, 4.7, 12.3, 0.6, RGBColor(0x30, 0x15, 0x15))
tb(s, 0.7, 4.73, 12, 0.5,
   "CRITICAL: The Args: section in @tool docstrings is MANDATORY. Without it, smolagents raises TypeError when constructing the agent.",
   14, RD)

# ══════════════════════════════════════════════════════════════════════════
section_divider("@tool Decorator Deep Dive", "The entire tool API is one decorator — but format is critical", TL)

s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "@tool Decorator — Anatomy & Rules", 36, TL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Docstring structure, type requirements, and common mistakes", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 3.5, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Correct @tool Anatomy", 18, GR, True)
code_block(s, 0.7, 1.8, 5.6, 2.8, [
    "@tool",
    "def search_facts(query: str) -> str:",
    '    """Search the knowledge base for facts.',
    "    ",
    "    Use this tool when you need to verify",
    "    a claim or find supporting evidence.",
    "    ",
    "    Args:",
    "        query: The search query to look up.",
    "    ",
    "    Returns:",
    "        Relevant facts as a string.",
    '    """',
    "    results = database.search(query)",
    "    return '\\n'.join(results)",
])

cd(s, 6.7, 1.3, 6.0, 3.5, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "5 Mandatory Rules", 18, RD, True)

rules = [
    ("1", "Args: section REQUIRED", "Without it → TypeError at agent creation", RD),
    ("2", "Every param described", "One line per param in Args: block", OR),
    ("3", "Must return str", "Return value = agent's observation text", YE),
    ("4", "Descriptive first line", "Agent reads this to decide when to use tool", BL),
    ("5", "Type hints on params", "str, int, float, bool → JSON schema", PU),
]
for i, (num, title, desc, color) in enumerate(rules):
    y = 1.85 + i * 0.5
    cd(s, 6.9, y, 5.4, 0.4, RGBColor(0x20, 0x20, 0x35))
    tb(s, 7.1, y + 0.02, 0.3, 0.3, num, 14, color, True)
    tb(s, 7.5, y + 0.02, 2.3, 0.3, title, 12, color, True)
    tb(s, 9.9, y + 0.02, 2.3, 0.3, desc, 10, G)

# Bad vs Good
cd(s, 0.5, 5.0, 6.0, 2.2, RGBColor(0x30, 0x15, 0x15))
tb(s, 0.7, 5.05, 5.6, 0.35, "BAD: Missing Args", 16, RD, True)
code_block(s, 0.7, 5.45, 5.6, 1.5, [
    "@tool",
    "def calc(expr: str) -> str:",
    '    """Calculate something."""  # NO Args!',
    "    return str(eval(expr))",
    "",
    "# TypeError: missing Args: section",
    "# Agent construction FAILS entirely",
], 10)

cd(s, 6.7, 5.0, 6.0, 2.2, RGBColor(0x1A, 0x30, 0x20))
tb(s, 6.9, 5.05, 5.6, 0.35, "GOOD: Complete docstring", 16, GR, True)
code_block(s, 6.9, 5.45, 5.6, 1.5, [
    "@tool",
    "def calc(expression: str) -> str:",
    '    """Evaluate a math expression.',
    "    Args:",
    "        expression: Math expression to eval.",
    '    """',
    "    return str(eval(expression))  # ← str!",
], 10)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Agent Memory & Langfuse", "Step inspection, scoring, and OTEL-native tracing", GR)

s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Agent Memory & Step Inspection", 36, TL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "agent.memory.steps — the single source of truth for post-run analysis", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 2.8, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Extract Tool Usage", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.1, [
    "def _get_tools_used(agent_obj):",
    '    """Get all tools called by the agent."""',
    "    names = []",
    "    for step in agent_obj.memory.steps:",
    "        if hasattr(step, 'tool_calls'):",
    "            for tc in step.tool_calls:",
    "                names.append(tc.name)",
    "    return names",
    "",
    "tools = _get_tools_used(agent)",
    "print(f'Tools used: {tools}')",
])

cd(s, 6.7, 1.3, 6.0, 2.8, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Langfuse Integration", 18, GR, True)
code_block(s, 6.9, 1.8, 5.6, 2.1, [
    "@observe(name='tool-use-agent')",
    "def answer_query(query: str) -> str:",
    "    langfuse.update_current_span(",
    "        input=query,",
    "        metadata={'framework': 'smolagents'})",
    "    result = agent.run(query)",
    "    tools = _get_tools_used(agent)",
    "    score_trace('tool-count',",
    "        float(len(tools)),",
    "        comment=f'Tools: {tools}')",
    "    return str(result)",
])

cd(s, 0.5, 4.3, 12.3, 0.5, RGBColor(0x1A, 0x30, 0x20))
tb(s, 0.7, 4.33, 12, 0.4,
   "smolagents is OTEL-native: agent loop, tool calls, and LLM generations auto-traced when Langfuse env vars are set",
   14, GR)

# Trace tree on dedicated slide
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "smolagents — Langfuse Trace Tree", 32, GR, True)
add_svg(s, "guide-smolagents-trace-tree.svg", 1.0, 0.9, 11.3)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Common Pitfalls & Debugging", "The mistakes everyone makes — and how to fix them", RD)

s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Common Pitfalls & Fixes", 36, RD, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Six mistakes everyone makes with smolagents", 18, ALIGHT)

pitfalls = [
    ("Missing Args: in docstring", "#1 error — TypeError at agent creation", "Add Args: section with one line per parameter", RD),
    ("Tool returns non-string", "Agent can't parse observation", "Always return str(...) — never int, dict, or None", OR),
    ("max_steps too low", "Agent gives up before finishing", "Check agent.memory.steps count; increase max_steps", YE),
    ("Vague tool docstrings", "Agent picks wrong tool", "Be specific: 'Use when X' not 'Does stuff'", BL),
    ("CodeAgent with small models", "Generated Python is invalid", "Use ToolCallingAgent — reliable with 4B+ models", PU),
    ("Unhandled tool exception", "Agent crashes mid-run", "Wrap tool body in try/except, return error as str", TL),
]
for i, (problem, symptom, fix, color) in enumerate(pitfalls):
    y = 1.3 + i * 0.95
    cd(s, 0.5, y, 12.3, 0.85, CARD)
    tb(s, 0.7, y + 0.02, 0.4, 0.35, str(i + 1), 18, color, True)
    tb(s, 1.2, y + 0.02, 3.5, 0.35, problem, 14, color, True)
    tb(s, 1.2, y + 0.42, 3.5, 0.3, symptom, 11, G)
    tb(s, 5.0, y + 0.02, 7.5, 0.35, "Fix: " + fix, 13, GR)

# ReAct loop diagram
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "smolagents — ReAct Loop & Agent Types", 32, TL, True)
add_svg(s, "intro-smolagents-react-loop.svg", 0.8, 0.8, 11.5)

# Architecture diagram
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "smolagents — Architecture Overview", 32, TL, True)
add_svg(s, "intro-smolagents-architecture.svg", 1.0, 0.9, 11.3)

# Key Takeaways
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Key Takeaways", 36, W, True)
takeaways = [
    ("@tool + ToolCallingAgent = done", "The entire framework is two imports — minimal surface area", TL),
    ("Docstring format is non-negotiable", "Args: section required, first line = when to use, return str", RD),
    ("ToolCallingAgent IS a ReAct agent", "Think → Act → Observe loop is built-in — no manual wiring", GR),
    ("Inspect via agent.memory.steps", "Single source of truth: tool calls, arguments, reasoning text", BL),
    ("OTEL tracing is automatic", "Set Langfuse env vars → traces appear with zero code", OR),
    ("max_steps = task complexity", "3 for routing, 6 for tool use, 8 for ReAct, 12 for planning", YE),
]
for i, (title, desc, color) in enumerate(takeaways):
    y = 1.0 + i * 1.0
    cd(s, 0.8, y, 11.7, 0.85)
    tb(s, 1.1, y + 0.05, 0.5, 0.4, str(i + 1), 22, color, True, PP_ALIGN.CENTER)
    tb(s, 1.7, y + 0.05, 3.8, 0.4, title, 18, color, True)
    tb(s, 5.7, y + 0.05, 6.8, 0.7, desc, 15, W)

# References
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.3, 11.7, 0.6, "References", 36, W, True)
refs = [
    ("Full Guide", "docs/guide-smolagents.md", "Complete reference with all code examples", TL),
    ("smolagents Docs", "huggingface.co/docs/smolagents", "Official documentation", GR),
    ("Labs", "labs/lab01-14/smolagents_*.py", "14 patterns × standard + barebone + OCR variants", YE),
    ("Implementation Notes", "docs/implementation-notes.md", "agent.memory.steps (was step_log), provider workarounds", OR),
]
for i, (name, path, desc, color) in enumerate(refs):
    y = 1.2 + i * 0.95
    cd(s, 0.8, y, 11.7, 0.8, CARD)
    tb(s, 1.1, y + 0.1, 3.0, 0.3, name, 16, color, True)
    tb(s, 4.3, y + 0.1, 3.5, 0.3, path, 12, GR)
    tb(s, 8.0, y + 0.1, 4.3, 0.3, desc, 12, G)

out = str(ROOT / "langfuse-guide-smolagents.pptx")
prs.save(out)
print(f"Presentation saved to: {out}")
