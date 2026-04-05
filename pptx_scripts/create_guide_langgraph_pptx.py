#!/usr/bin/env python3
"""Generate the LangGraph Guide presentation — deep dive with learning journey."""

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
tb(s, 1, 1.2, 11.3, 1, "LangGraph — Complete Guide", 44, W, True, PP_ALIGN.CENTER)
tb(s, 1, 2.4, 11.3, 0.8, "From First Graph to Cyclic Production Flows", 28, PU, False, PP_ALIGN.CENTER)
tb(s, 1, 3.5, 11.3, 0.5, "StateGraph  |  Nodes & Edges  |  Cyclic Flows  |  Langfuse Tracing", 18, G, False, PP_ALIGN.CENTER)
cd(s, 3.5, 4.8, 6.3, 0.5, RGBColor(0x25, 0x1A, 0x40))
tb(s, 3.5, 4.83, 6.3, 0.4, "Quick-start  |  State Mgmt  |  Patterns  |  Pitfalls  |  Debugging", 14, PU, False, PP_ALIGN.CENTER)

# SLIDE — Learning Journey Diagram
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "LangGraph — Learning Journey & Top Pitfalls", 32, PU, True)
add_svg(s, "guide-langgraph-quickstart.svg", 0.8, 0.8, 11.5)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Quick-Start", "Your first graph in 5 minutes", PU)

s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Quick-Start: Minimal Graph", 36, PU, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "From zero to running graph — no LLM calls needed", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 3.0, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Step 1: Pure Data Flow (No LLM)", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.3, [
    "from langgraph.graph import StateGraph, START, END",
    "from typing import TypedDict",
    "",
    "class State(TypedDict):",
    "    text: str; upper: str; length: int",
    "",
    "def to_upper(state): return {'upper': state['text'].upper()}",
    "def count(state): return {'length': len(state['text'])}",
    "",
    "g = StateGraph(State)",
    "g.add_node('upper', to_upper); g.add_node('count', count)",
    "g.add_edge(START, 'upper'); g.add_edge('upper', 'count')",
    "g.add_edge('count', END)",
    "app = g.compile()",
    "print(app.invoke({'text': 'hello', 'upper': '', 'length': 0}))",
])

cd(s, 6.7, 1.3, 6.0, 3.0, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Step 2: Add LLM Call", 18, GR, True)
code_block(s, 6.9, 1.8, 5.6, 2.3, [
    "from labs._lab_common import traced_llm_call",
    "from langfuse import observe",
    "",
    "@observe(name='summarize')",
    "def summarize(state: State):",
    "    content = traced_llm_call([",
    "        {'role': 'system',",
    "         'content': 'Summarize briefly.'},",
    "        {'role': 'user',",
    "         'content': state['text']},",
    "    ])",
    "    return {'summary': content}",
    "",
    "# Each node = @observe = Langfuse span",
])

# Key rules
cd(s, 0.5, 4.5, 12.3, 2.8, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.7, 4.55, 12, 0.35, "Critical Rules", 18, RD, True)
rules = [
    ("Initialize ALL state fields", "Pass empty defaults in invoke() or get KeyError"),
    ("Nodes return partial dicts", "Only changed keys — LangGraph auto-merges state = {**state, **return}"),
    ("One responsibility per node", "Each node: one LLM call, one parse, or one aggregation"),
    ("Guard cyclic flows", "Always use MAX_ITERATIONS + convergence check in loops"),
]
for i, (rule, detail) in enumerate(rules):
    y = 5.0 + i * 0.5
    tb(s, 0.9, y, 0.3, 0.3, str(i + 1), 14, RD, True)
    tb(s, 1.3, y, 3.0, 0.3, rule, 13, YE, True)
    tb(s, 4.5, y, 8.0, 0.3, detail, 12, G)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Core Concepts", "StateGraph, TypedDict, nodes, edges, compilation", PU)

# SLIDE — State Management
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "State Management Deep Dive", 36, PU, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "TypedDict state flows through the graph — nodes read full state, return partial updates", 18, ALIGHT)

cd(s, 0.5, 1.3, 4.0, 3.0, CARD)
tb(s, 0.7, 1.35, 3.6, 0.35, "Pipeline State", 14, BL, True)
code_block(s, 0.7, 1.8, 3.6, 2.3, [
    "class PipelineState(TypedDict):",
    "    feedback: str",
    "    issues: str",
    "    classification: str",
    "    summary: str",
    "",
    "# Each node adds one field:",
    "# extract → issues",
    "# classify → classification",
    "# summarize → summary",
], 10)

cd(s, 4.7, 1.3, 4.0, 3.0, CARD)
tb(s, 4.9, 1.35, 3.6, 0.35, "Cyclic State", 14, RD, True)
code_block(s, 4.9, 1.8, 3.6, 2.3, [
    "class EvalOptState(TypedDict):",
    "    question: str",
    "    answer: str",
    "    evaluation: str",
    "    score: float",
    "    iteration: int   # counter",
    "    converged: bool  # exit flag",
    "",
    "# Nodes update score +",
    "#   iteration each cycle",
], 10)

cd(s, 8.9, 1.3, 3.9, 3.0, CARD)
tb(s, 9.1, 1.35, 3.5, 0.35, "List Accumulation", 14, TL, True)
code_block(s, 9.1, 1.8, 3.5, 2.3, [
    "class ReActState(TypedDict):",
    "    thoughts: list",
    "    actions: list",
    "    observations: list",
    "",
    "# CORRECT: return new list",
    "return {",
    "    'thoughts':",
    "        state['thoughts']",
    "        + [new_thought]",
    "}",
], 10)

# Edge types diagram
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "LangGraph — Edge Types: Sequential, Conditional, Cyclic", 32, PU, True)
add_svg(s, "intro-langgraph-edge-types.svg", 0.8, 0.8, 11.5)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Graph Patterns", "Sequential, conditional, fan-out, cyclic, ReAct, plan-execute", PU)

# SLIDE — Graph Patterns
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Six Graph Patterns from Labs", 36, PU, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Each pattern uses a different combination of edge types", 18, ALIGHT)

patterns = [
    ("Sequential", "Lab 01", "START → A → B → C → END", "add_edge() chain", BL),
    ("Conditional", "Lab 02", "classify → route → handler → END", "add_conditional_edges()", YE),
    ("Fan-Out", "Lab 03", "START → [A,B,C] → aggregate → END", "Multiple START edges", GR),
    ("Cyclic Eval-Opt", "Lab 04", "generate → evaluate ⟷ optimize", "Loop with MAX_ITER", RD),
    ("ReAct Loop", "Lab 06", "think ⟷ act (until verdict)", "Cyclic think-act graph", PU),
    ("Plan-Execute", "Lab 07", "plan → execute (loop) → summarize", "Cyclic execute loop", TL),
]
for i, (name, lab, flow, edge_type, color) in enumerate(patterns):
    y = 1.3 + i * 0.95
    cd(s, 0.5, y, 12.3, 0.85, CARD)
    tb(s, 0.7, y + 0.02, 0.7, 0.35, lab, 12, G)
    tb(s, 1.5, y + 0.02, 2.3, 0.35, name, 16, color, True)
    tb(s, 4.0, y + 0.02, 4.5, 0.35, flow, 13, W)
    tb(s, 8.8, y + 0.02, 3.7, 0.35, edge_type, 12, TL)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Langfuse Integration", "Manual tracing via @observe on each node", GR)

s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Langfuse Integration Pattern", 36, GR, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "LangGraph does NOT auto-emit OTEL — use @observe on every node + traced_llm_call()", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 2.8, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Node Tracing Pattern", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.1, [
    "@observe(name='extract-issues')",
    "def extract_node(state: PipelineState):",
    "    content = traced_llm_call([",
    "        {'role': 'system', 'content': SYS},",
    "        {'role': 'user',",
    "         'content': state['feedback']},",
    "    ])",
    "    langfuse.update_current_span(",
    "        output=content)",
    "    return {'issues': content}",
])

cd(s, 6.7, 1.3, 6.0, 2.8, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Root Trace Wrapper", 18, GR, True)
code_block(s, 6.9, 1.8, 5.6, 2.1, [
    "@observe(name='pipeline-chain')",
    "def run(feedback: str) -> dict:",
    "    langfuse.update_current_span(",
    "        input=feedback,",
    "        metadata={'framework': 'langgraph'})",
    "    result = pipeline.invoke({",
    "        'feedback': feedback,",
    "        'issues': '', 'classification': '',",
    "        'summary': ''})",
    "    score_trace('completeness', 1.0)",
    "    return result",
])

# Trace tree on dedicated slide
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "LangGraph — Langfuse Trace Tree", 32, GR, True)
add_svg(s, "guide-langgraph-trace-tree.svg", 1.0, 0.9, 11.3)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Common Pitfalls & Debugging", "The mistakes everyone makes — and how to fix them", RD)

s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Common Pitfalls & Fixes", 36, RD, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Six mistakes everyone makes with LangGraph", 18, ALIGHT)

pitfalls = [
    ("KeyError: uninitialized state", "Forgot empty defaults in invoke()", "Pass all fields: invoke({'feedback': text, 'issues': '', ...})", RD),
    ("Infinite loop in cyclic graph", "No MAX_ITERATIONS guard", "Add: if state['iteration'] >= MAX: return 'done'", OR),
    ("Mutating state dict in-place", "state['list'].append(x) — shared ref", "Return new list: return {'list': state['list'] + [x]}", YE),
    ("Unknown routing key", "Route function returns bad key", "Ensure routing function returns only keys in mapping dict", BL),
    ("Fan-out sequential (not parallel)", "invoke() runs fan-out sequentially", "Use ainvoke() for true parallelism in fan-out patterns", PU),
    ("Node returns None", "Missing return statement", "Every node must return a dict, even if empty: return {}", TL),
]
for i, (problem, symptom, fix, color) in enumerate(pitfalls):
    y = 1.3 + i * 0.95
    cd(s, 0.5, y, 12.3, 0.85, CARD)
    tb(s, 0.7, y + 0.02, 0.4, 0.35, str(i + 1), 18, color, True)
    tb(s, 1.2, y + 0.02, 3.5, 0.35, problem, 14, color, True)
    tb(s, 1.2, y + 0.42, 3.5, 0.3, symptom, 11, G)
    tb(s, 5.0, y + 0.02, 7.5, 0.35, "Fix: " + fix, 13, GR)

# Architecture diagram
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "LangGraph — Architecture Overview", 32, PU, True)
add_svg(s, "intro-langgraph-architecture.svg", 1.0, 0.9, 11.3)

# Key Takeaways
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Key Takeaways", 36, W, True)
takeaways = [
    ("Start with a linear graph", "No LLM calls — understand data flow first", PU),
    ("TypedDict is your contract", "Define all state fields upfront, initialize all in invoke()", BL),
    ("Edges define the architecture", "Sequential → conditional → cyclic: add complexity only when needed", YE),
    ("Cyclic graphs are LangGraph's power", "Eval-opt loops, ReAct, plan-execute — not possible in DAG frameworks", RD),
    ("@observe every node", "LangGraph needs manual tracing — but it gives you full control", GR),
    ("Guard your loops", "MAX_ITERATIONS + convergence check — every cyclic graph needs both", OR),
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
    ("Full Guide", "docs/guide-langgraph.md", "Complete reference with all code examples", PU),
    ("LangGraph Docs", "langchain-ai.github.io/langgraph", "Official documentation", GR),
    ("Labs", "labs/lab01-11/langgraph_*.py", "11 patterns × standard + barebone + OCR variants", YE),
    ("Implementation Notes", "docs/implementation-notes.md", "Provider workarounds and compatibility", OR),
]
for i, (name, path, desc, color) in enumerate(refs):
    y = 1.2 + i * 0.95
    cd(s, 0.8, y, 11.7, 0.8, CARD)
    tb(s, 1.1, y + 0.1, 3.0, 0.3, name, 16, color, True)
    tb(s, 4.3, y + 0.1, 3.5, 0.3, path, 12, GR)
    tb(s, 8.0, y + 0.1, 4.3, 0.3, desc, 12, G)

out = str(ROOT / "langfuse-guide-langgraph.pptx")
prs.save(out)
print(f"Presentation saved to: {out}")
