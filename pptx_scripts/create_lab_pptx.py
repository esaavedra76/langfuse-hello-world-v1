#!/usr/bin/env python3
"""Generate individual PPTX presentations for each of the 14 labs.

Each presentation focuses on:
- Why this architecture pattern matters for production agents
- How it works (step-by-step)
- What to observe in Langfuse (traces, scores, debugging)
- Framework comparison (Pydantic AI vs LangGraph vs smolagents)
- Common production issues and what to watch for
"""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "docs" / "images"
PPTX_IMAGES = IMAGES / "pptx"

BG = RGBColor(0x1A, 0x1A, 0x2E); CARD = RGBColor(0x25, 0x25, 0x40)
ACCENT = RGBColor(0x6C, 0x5C, 0xE7); ALIGHT = RGBColor(0xA2, 0x9B, 0xFE)
W = RGBColor(0xFF, 0xFF, 0xFF); G = RGBColor(0xB0, 0xB0, 0xC0)
GR = RGBColor(0x00, 0xD2, 0xB4); OR = RGBColor(0xFD, 0x79, 0x44)
YE = RGBColor(0xFD, 0xCB, 0x6E); BL = RGBColor(0x60, 0xA5, 0xFA)
PU = RGBColor(0xA7, 0x8B, 0xFA); RD = RGBColor(0xFC, 0x84, 0x84)
TL = RGBColor(0x6E, 0xE7, 0xB7)

CY = RGBColor(0x22, 0xD3, 0xEE)  # cyan for lab 08
PK = RGBColor(0xF4, 0x72, 0xB6)  # pink for lab 09
IN = RGBColor(0x81, 0x8C, 0xF8)  # indigo for lab 10
EM = RGBColor(0x34, 0xD3, 0x99)  # emerald for lab 11
VT = RGBColor(0x8B, 0x5C, 0xF6)  # violet for lab 12
RS = RGBColor(0xFB, 0x71, 0x85)  # rose for lab 13
AM = RGBColor(0xF5, 0x9E, 0x0B)  # amber for lab 14
COLORS = [GR, BL, PU, YE, OR, RD, TL, CY, PK, IN, EM, VT, RS, AM]


def _bg(s):
    f = s.background.fill; f.solid(); f.fore_color.rgb = BG

def _tb(s, l, t, w, h, txt, sz=18, c=W, b=False, a=PP_ALIGN.LEFT):
    tx = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tx.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = txt; p.font.size = Pt(sz)
    p.font.color.rgb = c; p.font.bold = b; p.font.name = "Segoe UI"; p.alignment = a
    return tf

def _bl(s, l, t, w, h, items, sz=15, c=G):
    tx = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tx.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = it; p.font.size = Pt(sz); p.font.color.rgb = c
        p.font.name = "Segoe UI"; p.space_after = Pt(5)
    return tf

def _cd(s, l, t, w, h, c=CARD):
    sh = s.shapes.add_shape(1, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = c
    sh.line.fill.background(); sh.shadow.inherit = False
    return sh

def _code(s, l, t, w, h, lines, sz=11):
    _cd(s, l, t, w, h, RGBColor(0x15, 0x15, 0x25))
    tx = s.shapes.add_textbox(Inches(l + 0.15), Inches(t + 0.1), Inches(w - 0.3), Inches(h - 0.2))
    tf = tx.text_frame; tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.font.size = Pt(sz); p.font.color.rgb = TL
        p.font.name = "Consolas"; p.space_after = Pt(2)
    return tf

def _add_svg(slide, svg_path, left, top, width, max_height=None):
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
        _tb(slide, left, top, width, 0.3, f"[diagram: {png_name}]", 10, G)


def generate_lab_pptx(lab):
    """Generate a single lab PPTX file."""
    num = lab["num"]
    color = COLORS[int(num) - 1]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # ── SLIDE 1: Title ────────────────────────────────────────────────
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _tb(s, 1, 0.8, 11.3, 0.6, f"Lab {num}", 24, color, True, PP_ALIGN.CENTER)
    _tb(s, 1, 1.5, 11.3, 1.0, lab["title"], 42, W, True, PP_ALIGN.CENTER)
    _tb(s, 1, 2.8, 11.3, 0.5, lab["subtitle"], 18, ALIGHT, False, PP_ALIGN.CENTER)
    _tb(s, 1, 3.6, 11.3, 0.5, lab["tagline"], 16, G, False, PP_ALIGN.CENTER)
    _cd(s, 3, 4.5, 7.3, 0.5, RGBColor(0x20, 0x20, 0x35))
    _tb(s, 3, 4.53, 7.3, 0.4,
        "Pattern  |  Langfuse  |  Frameworks  |  Production Issues  |  Debugging",
        13, color, False, PP_ALIGN.CENTER)

    # ── SLIDE 2: Why This Pattern? ────────────────────────────────────
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _tb(s, 0.8, 0.2, 11.7, 0.6, f"Why {lab['pattern']}?", 36, color, True)
    _tb(s, 0.8, 0.75, 11.7, 0.4, lab["why_subtitle"], 18, ALIGHT)

    _cd(s, 0.5, 1.3, 6.0, 2.5, CARD)
    _tb(s, 0.7, 1.35, 5.6, 0.35, "What It Does", 20, YE, True)
    _bl(s, 0.7, 1.8, 5.6, 2.0, lab["what_it_does"], 14, G)

    _cd(s, 6.7, 1.3, 6.0, 2.5, RGBColor(0x1A, 0x30, 0x20))
    _tb(s, 6.9, 1.35, 5.6, 0.35, "Production Use Cases", 20, GR, True)
    _bl(s, 6.9, 1.8, 5.6, 2.0, lab["use_cases"], 13, G)

    # Strengths and weaknesses
    _cd(s, 0.5, 4.0, 6.0, 1.8, RGBColor(0x1A, 0x30, 0x20))
    _tb(s, 0.7, 4.05, 5.6, 0.35, "Strengths", 18, GR, True)
    _bl(s, 0.7, 4.45, 5.6, 1.2, lab["strengths"], 13, G)

    _cd(s, 6.7, 4.0, 6.0, 1.8, RGBColor(0x30, 0x1A, 0x1A))
    _tb(s, 6.9, 4.05, 5.6, 0.35, "Weaknesses", 18, RD, True)
    _bl(s, 6.9, 4.45, 5.6, 1.2, lab["weaknesses"], 13, G)

    # Best for
    _cd(s, 0.5, 6.0, 12.3, 0.5, RGBColor(0x20, 0x20, 0x35))
    _tb(s, 0.7, 6.03, 1.2, 0.4, "Best for:", 14, color, True)
    _tb(s, 2.0, 6.03, 10.5, 0.4, lab["best_for"], 13, W)

    # ── SLIDE 3: Architecture Diagram (dedicated) ─────────────────────
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _tb(s, 0.8, 0.2, 11.7, 0.5, f"Lab {num}: {lab['pattern']} — Architecture Diagram", 32, color, True)
    _add_svg(s, lab["svg"], 1.0, 0.9, 11.3)

    # ── SLIDE 4: How It Works ─────────────────────────────────────────
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _tb(s, 0.8, 0.2, 11.7, 0.6, f"How {lab['pattern']} Works", 36, color, True)
    _tb(s, 0.8, 0.75, 11.7, 0.4, lab["how_subtitle"], 18, ALIGHT)

    for i, (step_title, step_desc) in enumerate(lab["how_steps"]):
        y = 1.3 + i * 1.2
        _cd(s, 0.5, y, 12.3, 1.0, CARD)
        _tb(s, 0.7, y + 0.05, 0.5, 0.4, str(i + 1), 22, color, True, PP_ALIGN.CENTER)
        _tb(s, 1.3, y + 0.05, 3.5, 0.4, step_title, 16, color, True)
        _tb(s, 5.0, y + 0.05, 7.5, 0.8, step_desc, 14, W)

    # ── SLIDE 5: Langfuse Observability ───────────────────────────────
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _tb(s, 0.8, 0.2, 11.7, 0.6, "What to Observe in Langfuse", 36, GR, True)
    _tb(s, 0.8, 0.75, 11.7, 0.4, "Traces, scores, and metrics that matter for debugging this pattern", 18, ALIGHT)

    # Trace structure
    _cd(s, 0.5, 1.3, 6.0, 2.5, CARD)
    _tb(s, 0.7, 1.35, 5.6, 0.35, "Trace Structure", 18, YE, True)
    _bl(s, 0.7, 1.8, 5.6, 2.0, lab["trace_structure"], 13, G)

    # Key scores
    _cd(s, 6.7, 1.3, 6.0, 2.5, RGBColor(0x1A, 0x30, 0x20))
    _tb(s, 6.9, 1.35, 5.6, 0.35, "Key Scores to Monitor", 18, GR, True)
    _bl(s, 6.9, 1.8, 5.6, 2.0, lab["key_scores"], 13, G)

    # What to debug
    _cd(s, 0.5, 4.0, 12.3, 2.8, RGBColor(0x20, 0x20, 0x35))
    _tb(s, 0.7, 4.05, 12, 0.35, "What to Debug (Product Perspective)", 18, RD, True)
    for i, (issue, action) in enumerate(lab["debug_items"]):
        y = 4.5 + i * 0.55
        _tb(s, 0.9, y, 0.3, 0.3, str(i + 1), 14, RD, True)
        _tb(s, 1.3, y, 3.5, 0.3, issue, 13, YE, True)
        _tb(s, 5.0, y, 7.5, 0.3, action, 12, G)

    # ── SLIDE 6: Framework Comparison ─────────────────────────────────
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _tb(s, 0.8, 0.2, 11.7, 0.6, "Framework Comparison", 36, W, True)
    _tb(s, 0.8, 0.75, 11.7, 0.4, f"Three ways to implement {lab['pattern']}", 18, ALIGHT)

    # Header
    _cd(s, 0.5, 1.2, 12.3, 0.45, ACCENT)
    _tb(s, 0.7, 1.22, 2.5, 0.4, "Aspect", 13, W, True)
    _tb(s, 3.3, 1.22, 3.0, 0.4, "Pydantic AI", 13, BL, True)
    _tb(s, 6.4, 1.22, 3.0, 0.4, "LangGraph", 13, PU, True)
    _tb(s, 9.5, 1.22, 3.3, 0.4, "smolagents", 13, TL, True)

    for i, (aspect, pyd, lg, sma) in enumerate(lab["fw_comparison"]):
        y = 1.75 + i * 0.7
        bgc = CARD if i % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
        _cd(s, 0.5, y, 12.3, 0.63, bgc)
        _tb(s, 0.7, y + 0.05, 2.5, 0.5, aspect, 12, YE, True)
        _tb(s, 3.3, y + 0.05, 3.0, 0.5, pyd, 11, G)
        _tb(s, 6.4, y + 0.05, 3.0, 0.5, lg, 11, G)
        _tb(s, 9.5, y + 0.05, 3.3, 0.5, sma, 11, G)

    # ── SLIDE 7: Production Issues ────────────────────────────────────
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _tb(s, 0.8, 0.2, 11.7, 0.6, "Production Issues & Monitoring", 36, OR, True)
    _tb(s, 0.8, 0.75, 11.7, 0.4, "What goes wrong in production and how to catch it early", 18, ALIGHT)

    for i, (issue, symptom, monitor) in enumerate(lab["prod_issues"]):
        y = 1.3 + i * 1.0
        _cd(s, 0.5, y, 12.3, 0.9, CARD)
        _tb(s, 0.7, y + 0.02, 0.4, 0.35, str(i + 1), 18, OR, True)
        _tb(s, 1.2, y + 0.02, 3.5, 0.35, issue, 14, OR, True)
        _tb(s, 1.2, y + 0.42, 3.5, 0.3, symptom, 11, G)
        _tb(s, 5.0, y + 0.02, 7.5, 0.35, "Monitor: " + monitor, 13, GR)

    # ── SLIDE: Langfuse UI Walkthrough ──────────────────────────────────
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _tb(s, 0.8, 0.2, 11.7, 0.6, "Langfuse UI Walkthrough", 36, GR, True)
    _tb(s, 0.8, 0.75, 11.7, 0.4, "Where to click, what to check — step by step for each feature", 18, ALIGHT)

    ui_steps = [
        ("Filter by Tag",
         "Sidebar: Tracing → top filter bar → click 'Tags' dropdown → type lab-{num} → select → traces filtered".format(num=num),
         "Filter traces for this specific lab and framework (e.g., lab-{num} + pydantic-ai)".format(num=num)),
        ("Inspect Trace Tree",
         "Click any trace row → opens trace detail → expand child spans → click a generation to see input/output/tokens",
         "Verify the expected span hierarchy: root → child spans match the pattern architecture"),
        ("Check Scores",
         "In trace detail → click 'Scores' tab (right panel) → see all numeric/boolean scores attached",
         "Verify quality scores meet thresholds; compare across traces to spot regressions"),
        ("View Generations",
         "In trace detail → click any generation span → 'Input' tab shows prompt, 'Output' tab shows response",
         "Debug prompt quality: is the model receiving the right context? Is the response format correct?"),
        ("Compare Frameworks",
         "Tracing → filter by tag lab-{num} → add second tag filter (e.g., pydantic-ai vs langgraph)".format(num=num),
         "Compare latency, token usage, and scores across framework implementations"),
        ("Dashboard Metrics",
         "Sidebar: Dashboard → select date range → filter by tags → see latency/cost/score charts",
         "Spot trends: is quality degrading? Is cost increasing? Which framework is fastest?"),
        ("Sessions View",
         "Sidebar: Sessions → click a session_id → see all traces grouped by conversation",
         "Debug multi-turn behavior: did the agent maintain context across calls?"),
        ("User Analytics",
         "Sidebar: Users → click a user_id → see their traces, costs, error rates",
         "Debug user-reported issues: find their specific traces and investigate"),
    ]

    for i, (feature, how, why) in enumerate(ui_steps[:4]):
        y = 1.3 + i * 1.4
        _cd(s, 0.5, y, 12.3, 1.25, CARD)
        _tb(s, 0.7, y + 0.02, 0.4, 0.35, str(i + 1), 16, GR, True)
        _tb(s, 1.2, y + 0.02, 2.5, 0.35, feature, 14, GR, True)
        _tb(s, 1.2, y + 0.38, 11.3, 0.3, how, 11, YE)
        _tb(s, 1.2, y + 0.7, 11.3, 0.3, why, 11, G)

    # Page 2 of UI walkthrough
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _tb(s, 0.8, 0.2, 11.7, 0.6, "Langfuse UI Walkthrough (cont.)", 36, GR, True)
    _tb(s, 0.8, 0.75, 11.7, 0.4, "More features: framework comparison, dashboards, sessions, users", 18, ALIGHT)

    for i, (feature, how, why) in enumerate(ui_steps[4:]):
        y = 1.3 + i * 1.4
        _cd(s, 0.5, y, 12.3, 1.25, CARD)
        _tb(s, 0.7, y + 0.02, 0.4, 0.35, str(i + 5), 16, GR, True)
        _tb(s, 1.2, y + 0.02, 2.5, 0.35, feature, 14, GR, True)
        _tb(s, 1.2, y + 0.38, 11.3, 0.3, how, 11, YE)
        _tb(s, 1.2, y + 0.7, 11.3, 0.3, why, 11, G)

    # ── SLIDE: Running the Lab ──────────────────────────────────────
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _tb(s, 0.8, 0.2, 11.7, 0.6, f"Running Lab {num}", 36, color, True)
    _tb(s, 0.8, 0.75, 11.7, 0.4, "Scripts, tags, and what to look for in the Langfuse dashboard", 18, ALIGHT)

    _cd(s, 0.5, 1.3, 12.3, 2.0, CARD)
    _tb(s, 0.7, 1.35, 12, 0.35, "Run Commands", 18, YE, True)
    _code(s, 0.7, 1.8, 5.6, 1.3, lab["run_commands"], 10)
    _bl(s, 6.7, 1.8, 5.6, 1.3, [
        f"  Tags: {', '.join(lab['tags'])}",
        f"  Root trace: {lab['trace_name']}",
        f"  Lab directory: labs/lab{num}_{lab['dir_name']}/",
    ], 13, G)

    # Langfuse checklist
    _cd(s, 0.5, 3.5, 12.3, 3.5, RGBColor(0x20, 0x20, 0x35))
    _tb(s, 0.7, 3.55, 12, 0.35, "Langfuse Dashboard Checklist", 18, GR, True)
    for i, check in enumerate(lab["langfuse_checklist"]):
        y = 4.0 + i * 0.4
        _tb(s, 0.9, y, 12, 0.3, f"  {check}", 13, G)

    # ── SLIDE 9: Key Takeaways ────────────────────────────────────────
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _tb(s, 0.8, 0.2, 11.7, 0.6, "Key Takeaways", 36, W, True)

    for i, (title, desc) in enumerate(lab["takeaways"]):
        y = 1.0 + i * 1.1
        tc = COLORS[i % len(COLORS)]
        _cd(s, 0.8, y, 11.7, 0.95)
        _tb(s, 1.1, y + 0.05, 0.5, 0.4, str(i + 1), 22, tc, True, PP_ALIGN.CENTER)
        _tb(s, 1.7, y + 0.05, 3.8, 0.4, title, 18, tc, True)
        _tb(s, 5.7, y + 0.08, 6.8, 0.8, desc, 15, W)

    # Save
    out = str(ROOT / f"langfuse-lab{num}-{lab['dir_name']}.pptx")
    prs.save(out)
    print(f"  Saved: {out} ({len(prs.slides)} slides)")
    return out


# ══════════════════════════════════════════════════════════════════════════
# LAB DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════

LABS = [
    # ── Lab 01: Pipeline Chain ────────────────────────────────────────
    {
        "num": "01", "dir_name": "pipeline_chain",
        "title": "Pipeline / Prompt Chain",
        "pattern": "Pipeline Chain",
        "subtitle": "Sequential processing where each stage transforms and enriches data",
        "tagline": "The foundational pattern — predictable, debuggable, production-ready",
        "svg": "01-pipeline-chain.svg",
        "why_subtitle": "Decompose complex tasks into focused, specialized stages",
        "what_it_does": [
            "  Each stage is a specialized LLM call with its own prompt",
            "  Output of one stage feeds into the next stage's input",
            "  Validation gates can checkpoint quality between stages",
            "  Avoids cognitive overload of trying to do everything at once",
        ],
        "use_cases": [
            "  Customer feedback: extract → classify → summarize",
            "  Document processing: parse → extract fields → route",
            "  Content creation: outline → draft → edit → finalize",
            "  Data enrichment: validate → transform → enrich",
        ],
        "strengths": [
            "  Predictable, deterministic execution order",
            "  Easy to debug — clear stage boundaries",
            "  Each stage independently testable",
        ],
        "weaknesses": [
            "  Latency scales linearly with step count",
            "  Rigid — does not adapt to surprises",
            "  Early-stage errors cascade downstream",
        ],
        "best_for": "Document processing, content creation, data transformation, any multi-step processing with predictable stages",
        "how_subtitle": "Three stages that each focus on one specific task",
        "how_steps": [
            ("Extract Issues", "First LLM call reads raw feedback and pulls out the key issues, complaints, and suggestions as structured text"),
            ("Classify Feedback", "Second LLM call takes extracted issues and classifies sentiment (positive/negative/neutral) and urgency (high/medium/low)"),
            ("Summarize Actions", "Third LLM call produces an actionable summary with recommended next steps based on the classification"),
            ("Score & Trace", "Langfuse captures the full pipeline as nested spans; scores track completeness and classification validity"),
        ],
        "trace_structure": [
            '  Root: "pipeline-chain"',
            "    Child 1: extract (generation span)",
            "    Child 2: classify (generation span)",
            "    Child 3: summarize (generation span)",
            "  Tags: lab-01, pipeline, {framework}",
        ],
        "key_scores": [
            "  pipeline-completeness (NUMERIC: 0.5 or 1.0)",
            "    — Did all 3 stages produce output?",
            "  classification-valid (BOOLEAN)",
            "    — Does classification have sentiment + urgency?",
            "  Per-stage latency in span durations",
            "  Token usage per generation",
        ],
        "debug_items": [
            ("Stage output is empty or truncated", "Check token limits; increase max_tokens for that stage"),
            ("Classification format is wrong", "Tighten the classify prompt; add format examples"),
            ("Summary ignores classification", "Verify classify output is passed correctly to summarize input"),
            ("High latency on one stage", "Check stage-level spans; consider splitting heavy stages"),
        ],
        "fw_comparison": [
            ("Structure", "3 Agent instances, sequential", "StateGraph, 3 nodes, edges", "3 @tools, agent orchestrates"),
            ("State passing", "Variable passing between calls", "TypedDict auto-merged", "Tool observations"),
            ("Flow control", "Python sequence", "Explicit edges", "Docstring-driven ordering"),
            ("Tracing", "Auto OTEL spans", "Manual @observe per node", "Auto OTEL spans"),
            ("Error handling", "try/except per call", "Error state field + routing", "try/except in @tool"),
            ("Best for", "Clean, typed, production", "Visual, explicit data flow", "Quick prototype"),
        ],
        "prod_issues": [
            ("Stage output drift", "Format changes break downstream", "Score classification-valid per trace; alert on drops"),
            ("Latency regression", "One stage gets slower", "Track per-stage span durations over time"),
            ("Token budget exceeded", "Model outputs truncated", "Monitor token usage per generation; set limits"),
            ("Cascade failures", "Bad extract → bad classify → bad summary", "Add validation scores between stages; fail fast"),
        ],
        "run_commands": [
            f"python labs/lab01_pipeline_chain/pydantic_ai_pipeline.py",
            f"python labs/lab01_pipeline_chain/langgraph_pipeline.py",
            f"python labs/lab01_pipeline_chain/smolagents_pipeline.py",
            f"python labs/lab01_pipeline_chain/adk_pipeline.py",
        ],
        "tags": ["lab-01", "pipeline", "pydantic-ai / langgraph / smolagents / google-adk"],
        "trace_name": '"pipeline-chain"',
        "langfuse_checklist": [
            "1. Tracing: Find trace 'pipeline-chain' — verify 3 child spans (extract, classify, summarize)",
            "2. Scores: Check pipeline-completeness = 1.0 and classification-valid = true",
            "3. Generations: Click each child span — inspect input/output of each LLM call",
            "4. Latency: Compare span durations — identify slowest stage",
            "5. Tokens: Check token usage per generation — look for truncated outputs",
            "6. Tags: Filter by lab-01 + framework tag to compare implementations",
            "7. Sessions: If running multiple inputs, group by session for batch analysis",
        ],
        "takeaways": [
            ("Pipelines are your default starting point", "Most production LLM tasks decompose naturally into sequential stages"),
            ("Validate between stages", "Don't let bad stage-1 output cascade — score and fail fast"),
            ("Monitor per-stage metrics", "Latency, tokens, and error rates per stage reveal exactly where problems are"),
            ("Each framework has trade-offs", "Pydantic AI: type-safe; LangGraph: visual flow; smolagents: minimal code"),
            ("Start here, evolve to complexity", "Pipeline → add routing → add loops → only when needed"),
        ],
    },

    # ── Lab 02: Router ────────────────────────────────────────────────
    {
        "num": "02", "dir_name": "router",
        "title": "Router / Intent Classifier",
        "pattern": "Router",
        "subtitle": "Classify incoming requests and dispatch to specialized handlers",
        "tagline": "Optimize cost and quality by treating different requests differently",
        "svg": "02-router.svg",
        "why_subtitle": "Not all requests need the same treatment — route to the right handler",
        "what_it_does": [
            "  Classifier LLM determines the intent/category of input",
            "  Routes to specialized handler with domain-specific prompt",
            "  Different handlers can use different models (cheap vs. expensive)",
            "  Fallback handler catches unclassified queries",
        ],
        "use_cases": [
            "  Support: technical / billing / general handlers",
            "  E-commerce: FAQ / recommendation / returns",
            "  Healthcare: symptom checker / scheduler / escalation",
            "  Content moderation: policy / brand safety / toxicity",
        ],
        "strengths": [
            "  Optimizes cost — simple queries use cheaper models",
            "  Specialized handlers outperform generalists",
            "  Easy to add new categories without changing others",
        ],
        "weaknesses": [
            "  Classification errors cascade to wrong handler",
            "  Maintaining handler registry as domains evolve",
            "  Hard to handle queries that span multiple categories",
        ],
        "best_for": "Multi-domain systems, cost optimization, any scenario where different input types need different handling strategies",
        "how_subtitle": "Classify first, then dispatch to the right specialist",
        "how_steps": [
            ("Classify Input", "Router LLM reads the query and outputs a category: technical, billing, or general"),
            ("Dispatch to Handler", "Category string maps to a specialized handler with domain-specific prompts and tools"),
            ("Handler Responds", "Specialized handler processes the query with full domain context and returns a tailored response"),
            ("Score Routing Accuracy", "Compare routed category against expected category; track misrouting rates over time"),
        ],
        "trace_structure": [
            '  Root: "router"',
            "    Child 1: classify-route (generation)",
            "    Child 2: handle-{category} (generation)",
            "  Metadata: route, expected_route, correct",
            "  Tags: lab-02, router, {framework}",
        ],
        "key_scores": [
            "  routing-accuracy (BOOLEAN)",
            "    — Did router pick the correct handler?",
            "  Metadata: route (actual), expected_route",
            "  Per-handler response quality",
            "  Classification confidence (if available)",
        ],
        "debug_items": [
            ("Misrouted queries", "Check routing-accuracy scores; identify which categories are confused"),
            ("New query types not handled", "Monitor fallback/general rate; add new categories when pattern emerges"),
            ("Handler quality varies", "Compare per-handler response quality; tune specialist prompts"),
            ("Classification confidence too low", "Add few-shot examples to classifier prompt; consider multi-label"),
        ],
        "fw_comparison": [
            ("Routing", "Classify agent + dispatch dict", "Conditional edges", "Agent picks tool by docstring"),
            ("Handlers", "Separate Agent per category", "Separate node per category", "Separate @tool per category"),
            ("Fallback", "Default dict key", "Else branch in routing fn", "System prompt instruction"),
            ("Tracing", "2 agent runs visible", "Conditional edge visible", "Tool selection in memory"),
            ("Extensibility", "Add entry to dict", "Add node + edge", "Add @tool function"),
            ("Best for", "Multi-model routing", "Explicit flow control", "Simple routing demos"),
        ],
        "prod_issues": [
            ("Category drift", "New query types don't fit existing categories", "Track fallback rate; review unclassified queries weekly"),
            ("Misrouting spikes", "Model update changes classification behavior", "Alert on routing-accuracy drop below threshold"),
            ("Handler staleness", "Domain knowledge in handlers becomes outdated", "Score handler quality per category; review lowest performers"),
            ("Cost regression", "Expensive handler getting too much traffic", "Track per-handler invocation count and cost"),
        ],
        "run_commands": [
            f"python labs/lab02_router/pydantic_ai_router.py",
            f"python labs/lab02_router/langgraph_router.py",
            f"python labs/lab02_router/smolagents_router.py",
            f"python labs/lab02_router/adk_router.py",
        ],
        "tags": ["lab-02", "router", "pydantic-ai / langgraph / smolagents / google-adk"],
        "trace_name": '"router"',
        "langfuse_checklist": [
            "1. Tracing: Find trace 'router' — verify classify + handler spans",
            "2. Scores: Check routing-accuracy = true for each trace",
            "3. Metadata: Inspect 'route' and 'expected_route' fields",
            "4. Dashboard: Filter by routing-accuracy to see overall accuracy rate",
            "5. Tags: Compare routing accuracy across frameworks",
            "6. Latency: Compare classifier vs. handler timing",
        ],
        "takeaways": [
            ("Route to optimize, not just dispatch", "Different handlers = different models, prompts, and tools for each category"),
            ("Routing accuracy is your #1 metric", "A misroute cascades into the wrong handler — measure it on every trace"),
            ("Watch for category drift", "New query types emerge over time; monitor fallback rate"),
            ("Frameworks differ in control", "LangGraph: explicit edges; Pydantic AI: dict dispatch; smolagents: implicit"),
            ("Add categories incrementally", "Start with 3, add more only when data shows new patterns"),
        ],
    },

    # ── Lab 03: Parallelization ───────────────────────────────────────
    {
        "num": "03", "dir_name": "parallelization",
        "title": "Parallelization / Scatter-Gather",
        "pattern": "Parallelization",
        "subtitle": "Multiple independent analyses run concurrently, then aggregate",
        "tagline": "Trade token cost for latency and quality through diversity",
        "svg": "03-parallelization.svg",
        "why_subtitle": "When multiple independent perspectives improve the final result",
        "what_it_does": [
            "  Multiple LLM calls run concurrently on the same input",
            "  Each branch analyzes from a different perspective",
            "  Results converge to an aggregator for synthesis",
            "  Latency = max(branches) instead of sum(branches)",
        ],
        "use_cases": [
            "  Review analysis: sentiment + features + recommendations",
            "  Security review: static + vulnerability + performance",
            "  Document classification: category + topic + relevance",
            "  Research: investigate 3 technologies in parallel",
        ],
        "strengths": [
            "  Dramatic latency reduction for independent tasks",
            "  Diversity improves quality (ensemble effect)",
            "  Each branch independently testable and replaceable",
        ],
        "weaknesses": [
            "  Higher total token cost (N parallel calls)",
            "  Straggler problem — one slow branch delays all",
            "  Aggregation logic can be complex to get right",
        ],
        "best_for": "Multi-dimensional analysis, ensemble methods, any task where independent subtasks can run concurrently",
        "how_subtitle": "Three parallel analyses converge into one aggregated summary",
        "how_steps": [
            ("Fan-Out", "Same input dispatched to 3 parallel branches: sentiment, features, recommendations"),
            ("Parallel Analysis", "Each branch runs independently with its own specialized prompt — no data dependencies"),
            ("Fan-In / Aggregate", "Aggregator receives all 3 results and synthesizes into a unified comprehensive summary"),
            ("Score Completeness", "Verify all 3 branches produced output; track parallel vs. sequential timing"),
        ],
        "trace_structure": [
            '  Root: "parallel-analysis"',
            "    Child 1: sentiment (generation)",
            "    Child 2: features (generation)",
            "    Child 3: recommendations (generation)",
            "    Child 4: aggregate (generation)",
            "  Metadata: parallel_time_s, aggregate_time_s",
        ],
        "key_scores": [
            "  analysis-completeness (NUMERIC: 0.5 or 1.0)",
            "    — Did all 3 analyses produce output?",
            "  Timing metadata: parallel_time_s",
            "  Per-branch output quality",
            "  Aggregation quality score",
        ],
        "debug_items": [
            ("One branch consistently empty", "Check that branch's prompt and model compatibility"),
            ("Straggler branch delays pipeline", "Add per-branch timeout; consider circuit breaker"),
            ("Aggregation loses information", "Review aggregator prompt; ensure it references all 3 inputs"),
            ("Parallel not actually parallel", "Pydantic AI: use async; LangGraph: use ainvoke; smolagents: sequential only"),
        ],
        "fw_comparison": [
            ("Parallelism", "asyncio.gather() — true parallel", "Fan-out from START — true parallel", "Sequential (no native parallel)"),
            ("Aggregation", "Separate aggregator agent", "Dedicated aggregate node", "Agent synthesizes at end"),
            ("Latency", "max(branches) + aggregate", "max(branches) + aggregate", "sum(all calls)"),
            ("Tracing", "3 sibling agent traces", "4 node spans in graph", "Sequential tool calls"),
            ("State isolation", "Each agent independent", "Unique state keys per branch", "Shared agent state"),
            ("Best for", "Production parallel", "Visual fan-out/fan-in", "Simple sequential fallback"),
        ],
        "prod_issues": [
            ("Straggler problem", "One slow branch delays entire result", "Set per-branch timeouts; alert on outlier durations"),
            ("Branch failure", "One branch errors, aggregator gets partial data", "Check analysis-completeness; handle partial gracefully"),
            ("Cost explosion", "N branches × M tokens each adds up fast", "Monitor total token usage; consider reducing branch count"),
            ("Aggregation conflicts", "Parallel results contradict each other", "Score aggregation quality; review conflicting analyses"),
        ],
        "run_commands": [
            f"python labs/lab03_parallelization/pydantic_ai_parallel.py",
            f"python labs/lab03_parallelization/langgraph_parallel.py",
            f"python labs/lab03_parallelization/smolagents_parallel.py",
            f"python labs/lab03_parallelization/adk_parallel.py",
        ],
        "tags": ["lab-03", "parallelization", "pydantic-ai / langgraph / smolagents / google-adk"],
        "trace_name": '"parallel-analysis"',
        "langfuse_checklist": [
            "1. Tracing: Find 'parallel-analysis' — verify 4 child spans (3 analysis + 1 aggregate)",
            "2. Scores: Check analysis-completeness = 1.0",
            "3. Timing: Compare parallel branch durations — spot stragglers",
            "4. Metadata: Check parallel_time_s vs. expected sequential time",
            "5. Tokens: Sum token usage across all 4 generations",
            "6. Content: Verify aggregation references all 3 branch outputs",
        ],
        "takeaways": [
            ("Parallelism = latency win, not cost win", "You pay N× tokens but get max(branches) latency instead of sum"),
            ("Straggler detection is critical", "One slow branch defeats the purpose — add timeouts"),
            ("Not all frameworks support true parallel", "Pydantic AI + LangGraph: yes; smolagents: sequential only"),
            ("Aggregation is the hard part", "Combining diverse perspectives well requires a strong aggregator prompt"),
            ("Monitor completeness", "Score every trace to catch partial results before they reach users"),
        ],
    },

    # ── Lab 04: Evaluator-Optimizer ───────────────────────────────────
    {
        "num": "04", "dir_name": "evaluator_optimizer",
        "title": "Evaluator-Optimizer Loop",
        "pattern": "Evaluator-Optimizer",
        "subtitle": "Generate → Evaluate → Optimize → Repeat until quality converges",
        "tagline": "Iterative refinement with measurable quality improvement per cycle",
        "svg": "04-evaluator-optimizer.svg",
        "why_subtitle": "When first-draft quality isn't enough — iterate until it is",
        "what_it_does": [
            "  Generator LLM produces an initial answer",
            "  Evaluator LLM scores it on multiple dimensions (0.0-1.0)",
            "  If score < 0.95 threshold, optimizer rewrites with feedback",
            "  Loop repeats until convergence or max iterations",
        ],
        "use_cases": [
            "  Q&A quality: generate → evaluate accuracy/completeness → refine",
            "  Hard multi-dimensional questions (e.g. architecture trade-offs, protocol details)",
            "  Code generation: write → run tests → fix failures → iterate",
            "  OCR extraction: extract → evaluate field quality → re-extract",
        ],
        "strengths": [
            "  Measurable quality improvement per iteration",
            "  Clear separation of generation and evaluation",
            "  Built-in quality gates — never ship below threshold",
        ],
        "weaknesses": [
            "  2-5× cost increase per evaluation cycle",
            "  Latency multiplied by iteration count",
            "  Can oscillate without converging",
        ],
        "best_for": "Quality-critical outputs, content with measurable criteria, any task where iteration demonstrably improves results",
        "how_subtitle": "A feedback loop that iterates until quality meets the threshold",
        "how_steps": [
            ("Generate Initial Answer", "Generator LLM produces a first-draft answer to the question"),
            ("Evaluate on Dimensions", "Evaluator LLM scores the answer on Accuracy, Completeness, and Clarity (0.0-1.0 each)"),
            ("Check Convergence", "If Overall score >= 0.95 or max iterations reached → stop. Otherwise → optimize"),
            ("Optimize with Feedback", "Optimizer LLM rewrites the answer incorporating the evaluator's specific feedback"),
        ],
        "trace_structure": [
            '  Root: "eval-opt-loop"',
            "    Cycle 1: generate → evaluate → (optimize if needed)",
            "    Cycle 2: evaluate → (optimize if needed)",
            "    ... until convergence",
            "  Metadata: iteration_count, converged, final_score",
        ],
        "key_scores": [
            "  iteration-{n}-quality (NUMERIC: 0.0-1.0)",
            "    — Quality progression per iteration",
            "  final-quality (NUMERIC: 0.0-1.0)",
            "    — Last evaluation score",
            "  Iteration count — fewer = more efficient",
            "  Per-dimension scores: accuracy, completeness, clarity",
        ],
        "debug_items": [
            ("Score doesn't improve between iterations", "Evaluator may be too lenient or optimizer ignoring feedback"),
            ("Oscillating scores (up-down-up-down)", "Optimizer alternates between approaches; tighten optimizer prompt"),
            ("Always hits max iterations", "Threshold too high, or evaluator too strict; adjust threshold"),
            ("Cost explosion from many iterations", "Set strict max_iterations; alert on avg iterations per query"),
        ],
        "fw_comparison": [
            ("Loop structure", "Python for loop + break", "Cyclic StateGraph (native!)", "Agent prompt + max_steps"),
            ("Convergence", "Python code checks score", "should_continue() routing fn", "Agent decides autonomously"),
            ("Iteration tracking", "Local variable", "TypedDict: iteration, converged", "agent.memory.steps count"),
            ("Tracing", "Each agent call auto-traced", "Cyclic spans visible in tree", "Agent auto-traces"),
            ("Cost control", "Explicit loop limit", "Graph loop limit", "max_steps limit"),
            ("Best for", "Explicit control", "Native cyclic graphs", "Simple prototypes"),
        ],
        "prod_issues": [
            ("Oscillating quality", "Score alternates up/down without converging", "Track score progression per trace; alert on non-monotonic trends"),
            ("Cost per output too high", "Average 4+ iterations per query", "Monitor avg iterations; lower threshold or improve generator"),
            ("Evaluator hallucination", "Evaluator invents problems with good answers", "Periodically human-review evaluator scores for calibration"),
            ("Timeout on complex queries", "Many iterations × LLM latency = long wait", "Set max_iterations + total timeout; return best-so-far on timeout"),
        ],
        "run_commands": [
            f"python labs/lab04_evaluator_optimizer/pydantic_ai_eval_opt.py",
            f"python labs/lab04_evaluator_optimizer/langgraph_eval_opt.py",
            f"python labs/lab04_evaluator_optimizer/smolagents_eval_opt.py",
            f"python labs/lab04_evaluator_optimizer/adk_eval_opt.py",
        ],
        "tags": ["lab-04", "evaluator-optimizer", "pydantic-ai / langgraph / smolagents / google-adk"],
        "trace_name": '"eval-opt-loop"',
        "langfuse_checklist": [
            "1. Tracing: Find 'eval-opt-loop' — count generate/evaluate/optimize cycles",
            "2. Scores: Plot iteration-{n}-quality progression — should trend upward",
            "3. Final Score: Check final-quality meets your threshold (>= 0.95)",
            "4. Iteration Count: Easy questions converge in 1 cycle; harder ones (trade-offs, protocols) need 2-3",
            "5. Cost: Total tokens = iterations × (generate + evaluate + optimize) tokens",
            "6. Convergence Rate: What % of queries converge vs. hit max iterations?",
        ],
        "takeaways": [
            ("Iteration must show measurable improvement", "If scores don't trend upward, the loop is wasting tokens"),
            ("Set strict iteration limits", "MAX_ITERATIONS is your budget guard — 3-5 is typical"),
            ("LangGraph makes cycles first-class", "The eval→optimize→eval loop is a native graph construct"),
            ("Monitor convergence rate", "If <80% of queries converge, your threshold or generator needs tuning"),
            ("Cost = iterations × 3 LLM calls", "Each iteration costs generate + evaluate + optimize — budget accordingly"),
        ],
    },

    # ── Lab 05: Tool Use ──────────────────────────────────────────────
    {
        "num": "05", "dir_name": "tool_use",
        "title": "Tool Use / Function Calling",
        "pattern": "Tool Use",
        "subtitle": "LLM autonomously decides which tools to call and when",
        "tagline": "The foundation of agentic behavior — LLM controls execution flow",
        "svg": "05-tool-use-agent.svg",
        "why_subtitle": "When the LLM should decide what to do, not the developer",
        "what_it_does": [
            "  LLM receives tool definitions as JSON schemas",
            "  Model decides which tools to call based on the query",
            "  Tool executor validates args, runs function, returns result",
            "  Agent continues reasoning with tool results",
        ],
        "use_cases": [
            "  Research assistant: calculator + knowledge lookup + analyzer",
            "  API aggregation: call multiple APIs based on query",
            "  Troubleshooting: diagnostic tools selected dynamically",
            "  Financial analysis: market data + news + calculation",
        ],
        "strengths": [
            "  Flexible — agent adapts to novel query combinations",
            "  Tools are independently testable functions",
            "  Native support in modern models (GPT-4, Gemma, etc.)",
        ],
        "weaknesses": [
            "  Tool selection can be wrong (hallucinated or confused)",
            "  Schema complexity confuses models with many tools",
            "  Cascading failures from one wrong tool choice",
        ],
        "best_for": "API integrations, calculations, data retrieval, any task where the right tools depend on the specific query",
        "how_subtitle": "Agent reasons about the query and selects appropriate tools",
        "how_steps": [
            ("Receive Query", "Agent gets a user question that may require tools (e.g., 'What is the GDP of France × 2?')"),
            ("Reason & Select Tool", "Agent decides which tool to call (calculator for math, knowledge_lookup for facts)"),
            ("Execute & Observe", "Tool runs with validated arguments; result fed back to agent as observation text"),
            ("Score Tool Usage", "Track which tools were called, how many times, and whether they were appropriate"),
        ],
        "trace_structure": [
            '  Root: "tool-use-agent"',
            "    Tool call spans (name, args, result)",
            "    LLM generation spans between tool calls",
            "  Metadata: tools_called list, tool_count",
            "  Tags: lab-05, tool-use, {framework}",
        ],
        "key_scores": [
            "  tool-usage (NUMERIC: 0.0 or 1.0)",
            "    — Did agent use any tools at all?",
            "  tool-count (NUMERIC)",
            "    — Total number of tool calls",
            "  tools_called list in metadata",
            "  Per-tool execution time",
        ],
        "debug_items": [
            ("Agent doesn't use tools", "Check tool docstrings — model can't see vague descriptions"),
            ("Wrong tool selected", "Improve docstrings to distinguish tools; add system prompt guidance"),
            ("Tool arguments invalid", "Verify type hints match what model sends; simplify parameter types"),
            ("Too many tool calls", "Agent over-using tools; adjust system prompt to be more decisive"),
        ],
        "fw_comparison": [
            ("Tool registration", "@agent.tool_plain decorator", "Functions in TOOLS dict", "@tool decorator"),
            ("Tool invocation", "Framework handles automatically", "Manual dispatch via regex", "Framework handles automatically"),
            ("Tool tracking", "result.all_messages()", "@observe on dispatch", "agent.memory.steps"),
            ("Error handling", "Schema validation", "try/except in dispatch", "Function signature validation"),
            ("Parallel tools", "Async support", "Sequential by default", "Sequential only"),
            ("Best for", "Type-safe, production", "Transparent dispatch", "Minimal boilerplate"),
        ],
        "prod_issues": [
            ("Tool confusion", "Agent picks wrong tool among similar ones", "Track tool-name accuracy; improve discriminating descriptions"),
            ("Hallucinated tools", "Agent calls tools that don't exist", "Validate tool names before execution; log hallucinations"),
            ("Schema drift", "Tool parameters change but model schema stale", "Version tool schemas; test after any tool changes"),
            ("Excessive tool calls", "Agent loops on tools without converging", "Set max tool calls; monitor tool-count distribution"),
        ],
        "run_commands": [
            f"python labs/lab05_tool_use/pydantic_ai_tool_use.py",
            f"python labs/lab05_tool_use/langgraph_tool_use.py",
            f"python labs/lab05_tool_use/smolagents_tool_use.py",
            f"python labs/lab05_tool_use/adk_tools.py",
        ],
        "tags": ["lab-05", "tool-use", "pydantic-ai / langgraph / smolagents / google-adk"],
        "trace_name": '"tool-use-agent"',
        "langfuse_checklist": [
            "1. Tracing: Find 'tool-use-agent' — verify tool call spans appear",
            "2. Tool Calls: Click each tool span — inspect arguments and return values",
            "3. Scores: Check tool-usage = 1.0 (tools were used) and reasonable tool-count",
            "4. Metadata: Review tools_called list — are they the right tools for the query?",
            "5. Generations: Check LLM reasoning between tool calls — is it coherent?",
            "6. Compare: Run same query across frameworks — compare tool selection",
        ],
        "takeaways": [
            ("Tool docstrings ARE the API for agents", "Model reads descriptions to decide when to call — make them excellent"),
            ("Monitor tool selection accuracy", "Wrong tool = wrong answer; track which tools get called for which queries"),
            ("This is smolagents' sweet spot", "ToolCallingAgent is designed for exactly this pattern"),
            ("Validate tool schemas after changes", "Any tool parameter change can break model's ability to call correctly"),
            ("Fewer, well-described tools > many vague ones", "Models get confused with too many similar tools"),
        ],
    },

    # ── Lab 06: ReAct Agent ───────────────────────────────────────────
    {
        "num": "06", "dir_name": "react_agent",
        "title": "ReAct Agent",
        "pattern": "ReAct Agent",
        "subtitle": "Think → Act → Observe in a structured reasoning loop",
        "tagline": "Transparent, interpretable agent behavior through interleaved reasoning",
        "svg": "06-react-agent.svg",
        "why_subtitle": "When you need an auditable reasoning chain, not just an answer",
        "what_it_does": [
            "  Agent generates Thought (reasoning about what to do)",
            "  Agent selects and executes an Action (tool call)",
            "  Agent receives Observation (tool result)",
            "  Loop repeats until agent reaches a final conclusion",
        ],
        "use_cases": [
            "  Fact verification: search evidence → verify claim → conclude",
            "  Multi-hop Q&A: decompose → research each part → synthesize",
            "  Bug investigation: hypothesize → check logs → narrow down",
            "  Calculation with verification: compute → verify bounds → iterate",
        ],
        "strengths": [
            "  Transparent reasoning — every step is interpretable",
            "  Dynamic adaptation to new information mid-task",
            "  Natural for tasks requiring evidence gathering",
        ],
        "weaknesses": [
            "  Latency increases with each think-act-observe cycle",
            "  Token costs accumulate as context grows",
            "  Can get stuck in loops without converging",
        ],
        "best_for": "Tasks requiring tool use + complex reasoning, verification, multi-hop research, any scenario where reasoning transparency matters",
        "how_subtitle": "A claim verification agent that searches, verifies, and concludes",
        "how_steps": [
            ("Think", "Agent reasons: 'I need to search for facts about this claim to verify it'"),
            ("Act", "Agent calls search_facts tool with the relevant query"),
            ("Observe", "Tool returns evidence; agent reads and integrates the new information"),
            ("Conclude or Loop", "If enough evidence → output verdict (VERIFIED/FALSE). Otherwise → think again"),
        ],
        "trace_structure": [
            '  Root: "react-agent"',
            "    Cycle 1: think → act (search_facts) → observe",
            "    Cycle 2: think → act (verify_claim) → observe",
            "    Final: conclude with verdict",
            "  Metadata: tools_called, steps_count, verdict",
        ],
        "key_scores": [
            "  verification-accuracy (BOOLEAN)",
            "    — Did agent reach the correct verdict?",
            "  efficiency (NUMERIC: 0.0-1.0)",
            "    — Penalizes excessive tool calls",
            "  steps_count — fewer = more efficient",
            "  tools_called — which tools and how many",
        ],
        "debug_items": [
            ("Agent loops without concluding", "Check max_iterations; review if reasoning is progressing"),
            ("Wrong tool selected early", "Bad early tool choice misleads all subsequent reasoning"),
            ("Context window overflow", "Many iterations fill context; agent loses early reasoning"),
            ("Verdict contradicts evidence", "Agent reasoning quality degraded; review thought chain"),
        ],
        "fw_comparison": [
            ("ReAct loop", "Implicit (agent's native loop)", "Explicit graph: think ⟷ act", "Native (ToolCallingAgent IS ReAct)"),
            ("Termination", "Agent decides (VERIFIED: prefix)", "should_continue() checks verdict", "Agent decides; max_steps limit"),
            ("Thought visibility", "In message history", "Numbered Thought spans", "In memory.steps model_output"),
            ("Iteration control", "Agent-driven", "Graph conditional edges", "max_steps=8"),
            ("Tracing clarity", "Tool calls in message parts", "Think/act named spans", "Tool calls in memory.steps"),
            ("Best for", "Clean agent behavior", "Explicit cycle graph", "Native ReAct pattern"),
        ],
        "prod_issues": [
            ("Infinite reasoning loops", "Agent oscillates between search and verify", "Set max_iterations + monotonic progress check"),
            ("Low verification accuracy", "Agent reaches wrong conclusions", "Score verification-accuracy; review failing thought chains"),
            ("Excessive tool calls", "Agent over-searches before concluding", "Monitor efficiency score; tune system prompt for decisiveness"),
            ("Context overflow", "Long reasoning chains fill context window", "Track context usage; consider summarization between cycles"),
        ],
        "run_commands": [
            f"python labs/lab06_react_agent/pydantic_ai_react.py",
            f"python labs/lab06_react_agent/langgraph_react.py",
            f"python labs/lab06_react_agent/smolagents_react.py",
            f"python labs/lab06_react_agent/adk_react.py",
        ],
        "tags": ["lab-06", "react", "pydantic-ai / langgraph / smolagents / google-adk"],
        "trace_name": '"react-agent"',
        "langfuse_checklist": [
            "1. Tracing: Find 'react-agent' — verify think/act/observe cycles",
            "2. Scores: Check verification-accuracy = true and efficiency > 0.6",
            "3. Reasoning: Read thought chain — is reasoning coherent and progressive?",
            "4. Tool Calls: Verify tools called make sense for the claim being verified",
            "5. Iteration Count: Fewer cycles = more efficient; flag traces with 5+ cycles",
            "6. Verdict: Compare agent's verdict against ground truth in metadata",
        ],
        "takeaways": [
            ("ReAct = transparent reasoning", "Every step is visible — ideal for auditable, interpretable agent behavior"),
            ("smolagents does this natively", "ToolCallingAgent IS a ReAct agent — no manual wiring needed"),
            ("Guard against infinite loops", "Max iterations + progress detection — every ReAct agent needs both"),
            ("Monitor reasoning quality", "It's not just the verdict — the thought chain quality matters for trust"),
            ("Efficiency vs. thoroughness", "Score both accuracy AND efficiency — balance quality with cost"),
        ],
    },

    # ── Lab 07: Planning Agent ────────────────────────────────────────
    {
        "num": "07", "dir_name": "planning_agent",
        "title": "Planning Agent",
        "pattern": "Planning Agent",
        "subtitle": "Plan first, then execute step by step with available tools",
        "tagline": "Separate strategy from execution for complex multi-step tasks",
        "svg": "07-planning-agent.svg",
        "why_subtitle": "When you need a strategy before you start executing",
        "what_it_does": [
            "  Planner LLM decomposes goal into structured steps",
            "  Executor carries out each step using available tools",
            "  Progress tracked via step completion checklist",
            "  Optional replanner revises based on intermediate results",
        ],
        "use_cases": [
            "  Technology research: plan research steps → execute each → compare",
            "  Multi-file refactoring: plan changes → apply file by file",
            "  Campaign planning: plan content calendar → create each piece",
            "  Data migration: plan batches → execute → validate each batch",
        ],
        "strengths": [
            "  Handles complex multi-step objectives",
            "  Plan reviewable before execution (security boundary)",
            "  Clear progress tracking via step completion",
        ],
        "weaknesses": [
            "  Plans can become stale if environment changes",
            "  Upfront planning wasted if early steps fail",
            "  Over-planning adds latency without improving execution",
        ],
        "best_for": "Complex research, multi-step projects, any task where upfront strategy demonstrably improves execution quality",
        "how_subtitle": "Plan a research task, then execute each step with tools",
        "how_steps": [
            ("Create Plan", "Planner LLM decomposes the goal into ordered steps: RESEARCH X, COMPARE Y, SUMMARIZE Z"),
            ("Execute Step", "Executor dispatches each step to the appropriate tool (research, compare, or summarize)"),
            ("Track Progress", "Each completed step is scored; progress ratio tracked as plan-completion metric"),
            ("Summarize Results", "After all steps complete, summarizer synthesizes all step results into final output"),
        ],
        "trace_structure": [
            '  Root: "planning-agent"',
            "    Child: create-plan (generation)",
            "    Child: execute-step ×N (one per plan step)",
            "    Child: summarize-results (generation)",
            "  Metadata: steps_planned, steps_completed",
        ],
        "key_scores": [
            "  step-{n}-complete (NUMERIC: 1.0 per step)",
            "    — Tracks individual step completion",
            "  plan-completion (NUMERIC: 0.0-1.0)",
            "    — Ratio of completed to planned steps",
            "  Plan quality: are steps sensible?",
            "  Execution quality per step",
        ],
        "debug_items": [
            ("Plan has too many/few steps", "Review planner prompt; add examples of good decomposition"),
            ("Execution fails on a step", "Check tool dispatch; ensure plan step format matches expected actions"),
            ("Steps take too long", "Monitor per-step latency; parallelize independent steps if possible"),
            ("Plan becomes stale", "Early results invalidate later steps; add replanning check after each step"),
        ],
        "fw_comparison": [
            ("Plan generation", "Separate planner Agent", "plan_node in StateGraph", "Agent plans in first step"),
            ("Step execution", "Executor Agent in loop", "execute_node loops via edges", "Agent calls tools per step"),
            ("Plan-execution split", "Fully separated agents", "Separate graph nodes", "Blended in one agent run"),
            ("Replanning", "Add loop around planner", "Feed back to plan_node", "Agent replans implicitly"),
            ("Tracing", "Planner + N executor traces", "Plan/execute/summarize spans", "Agent auto-traces"),
            ("Best for", "Clear separation of concerns", "Native cyclic execution", "Least code, prompt-driven"),
        ],
        "prod_issues": [
            ("Over-planning", "Too many granular steps waste tokens", "Monitor avg steps per plan; review plans with >7 steps"),
            ("Step dispatch failures", "Plan step format doesn't match expected actions", "Validate plan format before execution; add format examples"),
            ("Plan staleness", "Early results invalidate later steps", "Add replanning check; track plan-completion rate"),
            ("Cost explosion", "Plan + N steps + summarize = many LLM calls", "Budget = 2 + N calls; monitor avg plan size"),
        ],
        "run_commands": [
            f"python labs/lab07_planning_agent/pydantic_ai_planning.py",
            f"python labs/lab07_planning_agent/langgraph_planning.py",
            f"python labs/lab07_planning_agent/smolagents_planning.py",
            f"python labs/lab07_planning_agent/adk_planning.py",
        ],
        "tags": ["lab-07", "planning", "pydantic-ai / langgraph / smolagents / google-adk"],
        "trace_name": '"planning-agent"',
        "langfuse_checklist": [
            "1. Tracing: Find 'planning-agent' — verify plan + execute + summarize phases",
            "2. Plan Quality: Read the generated plan — are steps sensible and ordered?",
            "3. Step Completion: Check step-{n}-complete scores — all should be 1.0",
            "4. Plan Completion: Verify plan-completion = 1.0 (all planned steps executed)",
            "5. Metadata: Check steps_planned and steps_completed counts match",
            "6. Latency: Compare plan generation time vs. per-step execution time",
            "7. Cost: Total = plan + N steps + summarize; check against budget",
        ],
        "takeaways": [
            ("Plan first, execute second", "Separating strategy from execution catches bad plans before wasting tokens"),
            ("Plans are auditable artifacts", "The generated plan can be reviewed before execution — a security boundary"),
            ("Monitor plan-completion rate", "< 100% completion means steps are failing — investigate which ones"),
            ("LangGraph excels at plan-execute loops", "The cyclic execute loop is a native graph construct"),
            ("Keep plans focused", "3-5 steps is ideal; >7 steps usually means the goal needs decomposition first"),
        ],
    },

    # ── Lab 08: RAG Agent ─────────────────────────────────────────────
    {
        "num": "08", "dir_name": "rag",
        "title": "RAG Agent",
        "pattern": "RAG (Retrieval-Augmented Generation)",
        "subtitle": "Retrieve relevant documents, evaluate relevance, generate grounded answers",
        "tagline": "Ground LLM responses in evidence — the antidote to hallucination",
        "svg": "08-rag-lab.svg",
        "why_subtitle": "When the LLM must answer from a specific knowledge base, not its training data",
        "what_it_does": [
            "  BM25 keyword search retrieves top-K document chunks",
            "  LLM evaluates relevance of retrieved chunks (0.0-1.0)",
            "  If relevance < 0.5: refine query and re-retrieve (max 2×)",
            "  Generate answer grounded ONLY in retrieved context with citations",
        ],
        "use_cases": [
            "  Enterprise Q&A over internal documentation",
            "  Customer support with product knowledge base",
            "  Legal/compliance research with cited sources",
            "  Technical documentation assistant",
        ],
        "strengths": [
            "  Reduces hallucination — answers grounded in evidence",
            "  Corrective loop improves retrieval quality",
            "  Citations make answers verifiable",
        ],
        "weaknesses": [
            "  Retrieval quality limits answer quality",
            "  Keyword search misses semantic similarity",
            "  Extra LLM calls for evaluation add latency/cost",
        ],
        "best_for": "Any scenario where answers must be grounded in specific documents, not LLM prior knowledge",
        "how_subtitle": "Corrective RAG: retrieve → evaluate → refine if needed → generate with citations",
        "how_steps": [
            ("Retrieve Documents", "BM25 keyword search finds top-3 chunks from the 15-document knowledge base"),
            ("Evaluate Relevance", "LLM judges whether retrieved chunks answer the query (score 0.0-1.0)"),
            ("Refine or Proceed", "If relevance < 0.5, refine the search query and re-retrieve (max 2 iterations)"),
            ("Generate Grounded Answer", "LLM produces answer citing ONLY retrieved documents with [docXX] references"),
        ],
        "trace_structure": [
            '  Root: "rag-agent"',
            "    Retrieve span (keyword search results)",
            "    Evaluate span (relevance score)",
            "    [Optional: Refine + re-Retrieve spans]",
            "    Generate span (grounded answer)",
            "  Tags: lab-08, rag, {framework}",
        ],
        "key_scores": [
            "  retrieval-relevance (NUMERIC 0.0-1.0)",
            "    — LLM-judged relevance of retrieved chunks",
            "  answer-grounded (BOOLEAN)",
            "    — Does the answer cite retrieved documents?",
            "  retrieval-iterations (NUMERIC)",
            "    — How many retrieve-evaluate cycles",
            "  chunk-count (NUMERIC) — chunks used",
        ],
        "debug_items": [
            ("Irrelevant chunks retrieved", "Query terms don't match document vocabulary — check keyword overlap"),
            ("Low relevance score on good chunks", "Evaluation prompt too strict — review evaluate_relevance prompt"),
            ("Answer not grounded (no citations)", "Generate prompt not enforcing citations — add explicit examples"),
            ("Too many refinement loops", "Initial query too vague — improve user-facing query format"),
        ],
        "fw_comparison": [
            ("RAG loop", "Agent + 2 tools (search, evaluate)", "StateGraph: retrieve → evaluate → conditional → generate", "Agent with search + evaluate tools"),
            ("Refinement", "Agent decides autonomously", "Conditional edge: score < 0.5 → refine → loop", "Agent decides via ReAct loop"),
            ("State", "Message history + tool results", "RAGState TypedDict: query, docs, score, answer", "agent.memory.steps"),
            ("Tracing", "Auto OTEL spans for agent + tools", "Manual @observe per node", "Auto OTEL spans"),
            ("Citations", "Agent extracts from tool output", "Generate node includes doc IDs", "Agent extracts from tool output"),
            ("Best for", "Clean tool-based RAG", "Explicit corrective flow graph", "Simple ReAct-style RAG"),
        ],
        "prod_issues": [
            ("Keyword search misses relevant docs", "Semantic gap between query and doc vocabulary", "Track retrieval-relevance trends; consider adding embeddings"),
            ("Hallucinated citations", "Agent cites doc IDs that don't exist in context", "Validate citations against retrieved doc IDs post-generation"),
            ("Refinement loops waste tokens", "Agent refines but retrieval doesn't improve", "Monitor retrieval-iterations distribution; cap at 2"),
            ("Answer quality varies by query type", "Multi-hop queries harder than single-doc", "Score by difficulty level; tune prompts per type"),
        ],
        "run_commands": [
            "python labs/lab08_rag/pydantic_ai_rag.py",
            "python labs/lab08_rag/langgraph_rag.py",
            "python labs/lab08_rag/smolagents_rag.py",
            "python labs/lab08_rag/adk_rag.py",
        ],
        "tags": ["lab-08", "rag", "pydantic-ai / langgraph / smolagents / google-adk"],
        "trace_name": '"rag-agent"',
        "langfuse_checklist": [
            "1. Tracing: Find 'rag-agent' — verify retrieve + evaluate + generate spans",
            "2. Scores: Check retrieval-relevance >= 0.5 and answer-grounded = true",
            "3. Iterations: Most queries should need only 1 retrieval cycle (refinement is backup)",
            "4. Chunks: Verify chunk-count = 2-3 for focused answers (not 0 or 10+)",
            "5. Citations: Read the generated answer — are [docXX] references present and correct?",
            "6. Compare: Run unanswerable query — agent should say 'not found' rather than hallucinate",
        ],
        "takeaways": [
            ("RAG is the antidote to hallucination", "Ground every answer in retrieved evidence — never rely on LLM memory alone"),
            ("Corrective RAG adds a quality gate", "Evaluate before generating — refine query if retrieval is weak"),
            ("Citations make answers verifiable", "Users can check the source — essential for trust in production"),
            ("Monitor retrieval quality, not just answer quality", "Bad retrieval = bad answer; retrieval-relevance is your leading indicator"),
            ("Start with keyword search, add embeddings later", "BM25 works surprisingly well — upgrade to vector search only when data proves you need it"),
        ],
    },

    # ── Lab 09: Tool Calling + MCP ────────────────────────────────────
    {
        "num": "09", "dir_name": "tool_calling_mcp",
        "title": "Advanced Tool Calling + MCP",
        "pattern": "Advanced Tool Calling (MCP)",
        "subtitle": "8 tools across multiple domains via the Model Context Protocol",
        "tagline": "Decoupled tool serving — define tools once, use from any framework",
        "svg": "09-tool-calling-mcp-lab.svg",
        "why_subtitle": "When agents need a rich tool registry spanning multiple domains",
        "what_it_does": [
            "  8 tools: calculate, lookup, analyze, convert, date, format, search, validate",
            "  Agent reasons about which tools to chain for each query",
            "  MCP server exposes tools via standardized protocol",
            "  Langfuse traces every tool call with arguments and results",
        ],
        "use_cases": [
            "  Research assistant with math + knowledge + analysis tools",
            "  Data pipeline: calculate → convert → format → validate",
            "  Multi-step investigation requiring diverse tool types",
            "  Enterprise agent connecting to multiple backend services",
        ],
        "strengths": [
            "  Rich tool registry enables complex multi-step tasks",
            "  MCP decouples tool definition from tool consumption",
            "  Standardized protocol works across frameworks",
        ],
        "weaknesses": [
            "  More tools = harder for model to select correctly",
            "  MCP protocol adds latency for subprocess communication",
            "  Tool chaining errors compound across steps",
        ],
        "best_for": "Complex queries requiring multiple tool types, enterprise integrations, any scenario where tools should be defined independently of the consuming agent",
        "how_subtitle": "Agent reasons about which tools to chain for multi-step queries",
        "how_steps": [
            ("Discover Tools", "Agent receives schemas for all 8 tools (name, description, parameters)"),
            ("Reason & Select", "Agent analyzes the query and selects which tool(s) to call first"),
            ("Execute & Observe", "Tool runs with validated arguments; result feeds back to agent"),
            ("Chain & Synthesize", "Agent chains additional tools if needed, then synthesizes final answer"),
        ],
        "trace_structure": [
            '  Root: "tool-calling-mcp"',
            "    Tool call spans (calculate, lookup, analyze, etc.)",
            "    LLM reasoning spans between tool calls",
            "  Metadata: tools_called list, tool_count",
            "  Tags: lab-09, tool-calling, mcp, {framework}",
        ],
        "key_scores": [
            "  tool-count (NUMERIC) — total tool calls",
            "  tool-selection-accuracy (NUMERIC 0.0-1.0)",
            "    — Were the right tools selected?",
            "  answer-quality (NUMERIC 0.0-1.0)",
            "    — Quality of synthesized answer",
            "  tools_called list in metadata",
        ],
        "debug_items": [
            ("Agent doesn't use expected tools", "Tool descriptions too vague — improve docstrings with use-case examples"),
            ("Tool chain breaks mid-sequence", "Intermediate result format doesn't match next tool's expected input"),
            ("Too many tool calls", "Agent over-exploring — tighten system prompt for decisiveness"),
            ("MCP server subprocess fails", "Check path, Python version, and fastmcp installation"),
        ],
        "fw_comparison": [
            ("Tool definition", "@agent.tool_plain decorators", "TOOLS dict + regex dispatch", "@tool decorator functions"),
            ("MCP support", "Native (MCPServerStdio)", "Manual (mcp SDK)", "Adapter (wrapper @tools)"),
            ("Tool chaining", "Agent loop handles naturally", "Tool-loop node with history", "ReAct loop handles naturally"),
            ("Tool discovery", "Automatic from schemas", "Manual schema formatting", "From @tool docstrings"),
            ("Tracing", "Auto OTEL for agent + tools", "Manual @observe on dispatch", "Auto OTEL spans"),
            ("Best for", "Production MCP integration", "Transparent tool dispatch", "Quick tool prototypes"),
        ],
        "prod_issues": [
            ("Tool confusion with 8+ tools", "Model picks wrong tool among similar ones", "Track per-tool selection accuracy; group similar tools or improve descriptions"),
            ("Tool chain failures", "Output of tool A incompatible with input of tool B", "Validate intermediate results; add type coercion"),
            ("MCP server crashes", "Subprocess exits unexpectedly", "Add health check; implement restart logic"),
            ("Cost explosion from tool exploration", "Agent calls many tools before converging", "Set max tool calls; monitor tool-count distribution"),
        ],
        "run_commands": [
            "python labs/lab09_tool_calling_mcp/pydantic_ai_mcp.py",
            "python labs/lab09_tool_calling_mcp/langgraph_mcp.py",
            "python labs/lab09_tool_calling_mcp/smolagents_mcp.py",
            "python labs/lab09_tool_calling_mcp/adk_mcp.py",
        ],
        "tags": ["lab-09", "tool-calling", "mcp", "pydantic-ai / langgraph / smolagents / google-adk"],
        "trace_name": '"tool-calling-mcp"',
        "langfuse_checklist": [
            "1. Tracing: Find 'tool-calling-mcp' — verify tool call spans appear",
            "2. Tool Calls: Click each tool span — inspect arguments and return values",
            "3. Tool Chain: Verify tool outputs feed correctly into next tool's input",
            "4. Scores: Check tool-count is reasonable (2-4 for multi-tool queries)",
            "5. Metadata: Review tools_called list — match against expected tools",
            "6. Compare: Same query across 3 frameworks — compare tool selection patterns",
            "7. Cost: Monitor total tokens — more tools = more reasoning tokens",
        ],
        "takeaways": [
            ("MCP standardizes tool serving", "Define tools once in a server, consume from any framework via protocol"),
            ("Tool descriptions are the API contract", "Model reads descriptions to decide — make them excellent and specific"),
            ("Monitor tool selection accuracy", "With 8+ tools, the model WILL pick wrong ones — track and improve"),
            ("Chain validation matters", "When tool A's output feeds tool B, format mismatches break the chain"),
            ("Start with direct tools, add MCP when needed", "MCP adds complexity — use it when you need decoupled tool serving"),
        ],
    },

    # ── Lab 10: RAG with Reranking ───────────────────────────────────
    {
        "num": "10", "dir_name": "rag_rerank",
        "title": "RAG with Reranking",
        "pattern": "Retrieve-then-Rerank RAG",
        "subtitle": "Broad retrieval → LLM cross-encoder reranking → Reciprocal Rank Fusion",
        "tagline": "Better ranking = better answers — upgrade RAG with a reranking quality gate",
        "svg": "10-rag-rerank-lab.svg",
        "why_subtitle": "When basic keyword search retrieves too much noise and ranking order matters",
        "what_it_does": [
            "  BM25 broad retrieval fetches top-8 candidate documents",
            "  LLM cross-encoder scores each query-document pair (0.0-1.0)",
            "  Reciprocal Rank Fusion merges BM25 + rerank orderings",
            "  Top-3 after fusion used to generate grounded answer with citations",
        ],
        "use_cases": [
            "  Enterprise search with large document collections",
            "  Legal/compliance research where precision matters",
            "  Technical documentation with overlapping topics",
            "  Any RAG where top-3 BM25 misses the best documents",
        ],
        "strengths": [
            "  Reranking surfaces semantically relevant docs that keyword search misses",
            "  RRF combines multiple signals for robust ranking",
            "  Cross-encoder captures fine-grained query-document interactions",
        ],
        "weaknesses": [
            "  N extra LLM calls for reranking (one per candidate)",
            "  Latency increases linearly with candidate set size",
            "  Reranker quality depends on LLM's relevance judgment",
        ],
        "best_for": "RAG systems where retrieval precision is critical and the extra latency of reranking is acceptable",
        "how_subtitle": "Retrieve broadly, rerank precisely, fuse rankings, generate from the best",
        "how_steps": [
            ("Broad BM25 Retrieve", "Keyword search returns top-8 candidates (wider net than standard RAG's top-3)"),
            ("LLM Cross-Encoder Rerank", "Each candidate scored independently by LLM as a query-doc relevance pair"),
            ("Reciprocal Rank Fusion", "RRF merges BM25 and rerank orderings: RRF(d) = sum(1/(k + rank_i(d)))"),
            ("Generate Grounded Answer", "Top-3 from fused ranking used as context; LLM produces cited answer"),
        ],
        "trace_structure": [
            '  Root: "rag-rerank-agent"',
            "    broad-retrieve span (8 candidates)",
            "    llm-rerank span (8 scoring generations)",
            "    rank-fusion span (RRF merge + top-3 select)",
            "    generate-answer span (grounded answer)",
            "  Tags: lab-10, rag-rerank, {framework}",
        ],
        "key_scores": [
            "  rerank-precision (NUMERIC 0.0-1.0)",
            "    — Fraction of expected docs in final top-K",
            "  mrr (NUMERIC 0.0-1.0)",
            "    — Mean Reciprocal Rank of first expected doc",
            "  answer-grounded (BOOLEAN)",
            "    — Does the answer contain expected terms?",
            "  rank-shift (NUMERIC) — avg rank change",
            "  candidate-count (NUMERIC) — BM25 candidates",
        ],
        "debug_items": [
            ("Reranker scores all docs similarly", "Query too generic — reranker can't differentiate without specific terms"),
            ("Good doc dropped after fusion", "BM25 ranked it low AND reranker missed it — check both signals"),
            ("High latency from reranking", "Reduce candidate set (8→5) or batch reranking calls"),
            ("RRF doesn't improve over BM25 alone", "Reranker not discriminative enough — tune rerank prompt"),
        ],
        "fw_comparison": [
            ("Pipeline", "Agent + search_and_rerank tool", "StateGraph: retrieve → rerank → fusion → generate", "Agent + search_and_rerank tool"),
            ("Reranking", "Inside tool (traced_llm_call per doc)", "Dedicated rerank_node with per-doc scoring", "Inside tool (traced_llm_call per doc)"),
            ("RRF fusion", "Inside tool function", "Dedicated fusion_node", "Inside tool function"),
            ("Rank tracking", "Global _last_rerank_info dict", "State: bm25_rank_map, rerank_rank_map", "Global _last_rerank_info dict"),
            ("Tracing", "Auto OTEL for agent + tools", "Manual @observe per node", "Auto OTEL spans"),
            ("Best for", "Clean tool-based rerank", "Explicit multi-stage graph", "Quick ReAct-style rerank"),
        ],
        "prod_issues": [
            ("Reranking latency too high", "8 sequential LLM calls per query", "Reduce candidate set or parallelize reranking; monitor latency P95"),
            ("Reranker disagrees with BM25", "Semantic vs keyword mismatch", "Track rank-shift; investigate high-shift docs for prompt tuning"),
            ("Precision drops on ambiguous queries", "Reranker scores multiple topics equally", "Add query classification; tune rerank prompt for specificity"),
            ("Cost scales with candidate count", "More candidates = more reranking calls", "Monitor candidate-count; find optimal broad_top_k for your corpus"),
        ],
        "run_commands": [
            "python labs/lab10_rag_rerank/pydantic_ai_rag_rerank.py",
            "python labs/lab10_rag_rerank/langgraph_rag_rerank.py",
            "python labs/lab10_rag_rerank/smolagents_rag_rerank.py",
            "python labs/lab10_rag_rerank/adk_rag_rerank.py",
        ],
        "tags": ["lab-10", "rag-rerank", "pydantic-ai / langgraph / smolagents / google-adk"],
        "trace_name": '"rag-rerank-agent"',
        "langfuse_checklist": [
            "1. Tracing: Find 'rag-rerank-agent' — verify broad-retrieve + llm-rerank + rank-fusion + generate spans",
            "2. Rerank: Click llm-rerank span — see 8 generation sub-spans, each scoring one document",
            "3. Scores: Check rerank-precision >= 0.5 and mrr > 0 for multi-hop queries",
            "4. Rank Shift: Compare BM25 vs rerank ordering — did reranking surface better docs?",
            "5. Fusion: Verify rank-fusion output has the right top-3 after merging signals",
            "6. Compare: Run same query with Lab 08 (basic RAG) — does reranking improve results?",
        ],
        "takeaways": [
            ("Reranking is the highest-ROI RAG upgrade", "A cross-encoder reranker catches what keyword search misses — add it first before embeddings"),
            ("Reciprocal Rank Fusion is robust", "RRF merges multiple ranked lists without tuning — works out of the box"),
            ("Rank shift reveals reranker value", "If reranker never changes the order, it's not helping — monitor this metric"),
            ("Latency is the tradeoff", "Each reranking call adds latency — choose candidate set size carefully"),
            ("LLM-as-reranker is zero-shot", "No training needed — just a well-crafted scoring prompt serves as a cross-encoder"),
        ],
    },

    # ── Lab 11: GraphRAG ─────────────────────────────────────────────
    {
        "num": "11", "dir_name": "graphrag",
        "title": "GraphRAG",
        "pattern": "GraphRAG (Knowledge Graph RAG)",
        "subtitle": "Entity extraction → knowledge graph → graph traversal → grounded generation",
        "tagline": "Connect the dots — when answers require multi-hop reasoning across documents",
        "svg": "11-graphrag-lab.svg",
        "why_subtitle": "When questions require connecting information scattered across multiple documents",
        "what_it_does": [
            "  LLM extracts entities + relationships from each document",
            "  Builds an in-memory knowledge graph (entities as nodes, relationships as edges)",
            "  Detects communities of related entities via connected components",
            "  BFS traversal from query entities collects relevant source documents",
        ],
        "use_cases": [
            "  Multi-hop Q&A across large document corpora",
            "  Research questions connecting concepts across papers",
            "  Enterprise knowledge management with interconnected topics",
            "  Any scenario where relationships between entities matter more than keywords",
        ],
        "strengths": [
            "  Excels at multi-hop reasoning across documents",
            "  Graph structure captures relationships keyword search cannot",
            "  Community detection reveals topic clusters",
        ],
        "weaknesses": [
            "  Expensive upfront graph construction (LLM call per document)",
            "  Entity extraction quality limits graph completeness",
            "  Graph traversal may retrieve too many or too few docs",
        ],
        "best_for": "Multi-hop questions where the answer requires connecting information from multiple documents via entity relationships",
        "how_subtitle": "Build a knowledge graph offline, traverse it online for each query",
        "how_steps": [
            ("Entity Extraction (offline)", "LLM extracts entities (Person, Tech, Concept) and relationships from each document"),
            ("Graph Construction (offline)", "Build graph: entities as nodes, relationships as edges, with source doc IDs"),
            ("Query Entity Extraction", "Extract key entities from the user's question to use as graph entry points"),
            ("Graph Traversal + Generate", "BFS from query entities (2 hops), collect source docs, generate grounded answer"),
        ],
        "trace_structure": [
            '  Root: "graphrag-agent"',
            "    build-knowledge-graph span (offline, once)",
            "    extract-query-entities span",
            "    graph-traverse span (BFS traversal)",
            "    generate-answer span (grounded answer)",
            "  Tags: lab-11, graphrag, {framework}",
        ],
        "key_scores": [
            "  entity-coverage (NUMERIC 0.0-1.0)",
            "    — Fraction of expected docs found via graph",
            "  graph-depth (NUMERIC)",
            "    — Entities traversed in knowledge graph",
            "  answer-grounded (BOOLEAN)",
            "    — Does the answer contain expected terms?",
            "  doc-count (NUMERIC) — docs via traversal",
        ],
        "debug_items": [
            ("Entity extraction misses key entities", "Document too dense or entity names ambiguous — tune extraction prompt"),
            ("Graph traversal returns too many docs", "Reduce max_hops from 2 to 1 or add relevance filtering post-traversal"),
            ("Query entities not found in graph", "Entity resolution gap — add fuzzy matching or synonym expansion"),
            ("Communities too large or too fragmented", "Entity extraction granularity mismatch — adjust what counts as an entity"),
        ],
        "fw_comparison": [
            ("Graph build", "Shared build_knowledge_graph()", "Dedicated @observe build node", "Shared build_knowledge_graph()"),
            ("Query entities", "Agent extracts via tool calls", "StateGraph: extract_entities node", "Agent extracts via tool calls"),
            ("Graph traversal", "query_knowledge_graph tool", "graph_traverse node (BFS)", "query_knowledge_graph tool"),
            ("Communities", "list_graph_communities tool", "Computed at build time", "list_graph_communities tool"),
            ("Tracing", "Auto OTEL for agent + tools", "Manual @observe per node", "Auto OTEL spans"),
            ("Best for", "Exploratory graph queries", "Explicit traverse-then-generate", "Simple graph tool use"),
        ],
        "prod_issues": [
            ("Graph construction is expensive", "LLM call per document for entity extraction", "Build graph offline; cache and reload; monitor entity/edge counts"),
            ("Entity resolution failures", "Same concept has different names across docs", "Add fuzzy matching; LLM-based entity resolution; track unmatched queries"),
            ("Graph too dense or too sparse", "Over/under-extraction of entities", "Monitor entity-coverage trends; tune extraction prompt specificity"),
            ("Stale graph after document updates", "New docs not in graph", "Implement incremental graph update; track graph build timestamps"),
        ],
        "run_commands": [
            "python labs/lab11_graphrag/pydantic_ai_graphrag.py",
            "python labs/lab11_graphrag/langgraph_graphrag.py",
            "python labs/lab11_graphrag/smolagents_graphrag.py",
            "python labs/lab11_graphrag/adk_graphrag.py",
        ],
        "tags": ["lab-11", "graphrag", "pydantic-ai / langgraph / smolagents / google-adk"],
        "trace_name": '"graphrag-agent"',
        "langfuse_checklist": [
            "1. Tracing: Find 'build-knowledge-graph' — verify entity extraction spans for each document",
            "2. Graph Stats: Check metadata — entity_count, edge_count, community_count look reasonable",
            "3. Query: Find 'graphrag-agent' — verify extract-entities + graph-traverse + generate spans",
            "4. Scores: Check entity-coverage >= 0.5 for multi-hop queries",
            "5. Traversal: Click graph-traverse span — verify doc_ids and traversed entities make sense",
            "6. Compare: Run same multi-hop query in Lab 08 (basic RAG) — does GraphRAG find more relevant docs?",
        ],
        "takeaways": [
            ("GraphRAG shines at multi-hop reasoning", "When the answer spans 3+ documents, graph traversal outperforms keyword search"),
            ("Entity extraction quality is everything", "Bad entities = bad graph = bad retrieval; invest in extraction prompt quality"),
            ("Community detection reveals topic structure", "Useful for summarization, topic modeling, and understanding corpus organization"),
            ("Build offline, query online", "Graph construction is expensive but amortized; keep the graph warm and updated"),
            ("Start with basic RAG, add graph when needed", "GraphRAG adds complexity — use it when multi-hop queries prove basic RAG insufficient"),
        ],
    },

    # ── Lab 12: A2A Agent Communication ──────────────────────────────
    {
        "num": "12", "dir_name": "a2a_communication",
        "title": "A2A Agent Communication",
        "pattern": "A2A Protocol (Agent-to-Agent)",
        "subtitle": "Agent Cards, task routing, specialist execution via the A2A protocol",
        "tagline": "Connect agents to agents — the interoperability layer for multi-agent systems",
        "svg": "12-a2a-communication-lab.svg",
        "why_subtitle": "When a single agent can't handle everything and you need specialist collaboration",
        "what_it_does": [
            "  Register specialist agents with Agent Cards (capability discovery)",
            "  Coordinator analyzes queries and routes sub-tasks to matching specialists",
            "  Specialists execute via A2A task lifecycle (submitted → working → completed)",
            "  Coordinator synthesizes specialist results into a unified answer",
        ],
        "use_cases": [
            "  Research + coding tasks (researcher finds info, coder writes examples)",
            "  Analysis requests requiring multiple expertise domains",
            "  Customer support with specialist escalation",
            "  Any task requiring heterogeneous agent capabilities",
        ],
        "strengths": [
            "  Agent Cards enable capability-based discovery",
            "  Loose coupling — specialists don't know about each other",
            "  Task lifecycle provides clear state tracking",
        ],
        "weaknesses": [
            "  Routing errors compound — wrong specialist = wrong answer",
            "  Coordinator overhead adds latency and tokens",
            "  Synthesis quality depends on specialist output format consistency",
        ],
        "best_for": "Tasks requiring multiple expertise areas that map to distinct specialist agents",
        "how_subtitle": "Discover agents → route tasks → execute → synthesize results",
        "how_steps": [
            ("Discover Agents", "Registry exposes Agent Cards describing each specialist's capabilities"),
            ("Route Tasks", "Coordinator LLM analyzes query and matches sub-tasks to specialist capabilities"),
            ("Execute Tasks", "Specialists process A2A tasks (search KB, generate code, analyze tradeoffs)"),
            ("Synthesize", "Coordinator combines specialist artifacts into a coherent final answer"),
        ],
        "trace_structure": [
            '  Root: "a2a-coordinator" (as_type=agent)',
            "    discover-agents span",
            "    route-tasks span (LLM routing decision)",
            "    execute-tasks span → specialist-{name} sub-spans",
            "    synthesize-answer span",
            "  Tags: lab-12, a2a, {framework}",
            "  A2A Server: separate traces tagged 'a2a-server'",
            "    a2a-task (agent) → search-kb (retriever) → call-ollama (generation)",
        ],
        "key_scores": [
            "  routing-accuracy (NUMERIC 0.0-1.0)",
            "    — Were the right specialists selected?",
            "  task-completion (NUMERIC 0.0-1.0)",
            "    — Fraction of tasks completed successfully",
            "  answer-grounded (BOOLEAN)",
            "    — Expected terms in final answer",
            "  agent-count (NUMERIC) — specialists used",
        ],
        "debug_items": [
            ("Wrong specialist selected", "Agent Card descriptions too vague — improve capability keywords"),
            ("Specialist produces off-topic output", "Sub-task description too broad — make routing more specific"),
            ("Synthesis loses specialist insights", "Synthesis prompt not attributing contributions — add explicit attribution"),
            ("Too many or too few agents routed", "Routing prompt not calibrated — tune with examples"),
        ],
        "fw_comparison": [
            ("Routing", "Agent decides via tool", "StateGraph: discover → route → execute → synthesize", "Agent decides via tool"),
            ("Agent registry", "Shared A2A registry", "Shared A2A registry", "Shared A2A registry"),
            ("Task execution", "Tool calls A2A handlers", "execute_node iterates specialists", "Tool calls A2A handlers"),
            ("Synthesis", "Agent auto-synthesizes", "Dedicated synthesize_node", "Agent auto-synthesizes"),
            ("Tracing", "Auto OTEL spans", "Manual @observe per node", "Auto OTEL spans"),
            ("Best for", "Autonomous routing", "Explicit multi-step flow", "ReAct-style delegation"),
        ],
        "prod_issues": [
            ("Routing accuracy degrades with more agents", "Model confuses similar capabilities", "Track per-agent routing accuracy; improve Card descriptions"),
            ("Specialist failures cascade to coordinator", "One bad specialist poisons synthesis", "Implement fallback and retry logic per specialist"),
            ("Latency scales linearly with specialists", "Sequential specialist calls add up", "Parallelize independent specialist calls where possible"),
            ("Token cost from coordinator overhead", "Routing + synthesis = extra LLM calls", "Cache routing decisions for repeated query patterns"),
        ],
        "run_commands": [
            "python labs/lab12_a2a_communication/pydantic_ai_a2a.py",
            "python labs/lab12_a2a_communication/langgraph_a2a.py",
            "python labs/lab12_a2a_communication/smolagents_a2a.py",
            "python labs/lab12_a2a_communication/adk_a2a.py",
        ],
        "tags": ["lab-12", "a2a", "pydantic-ai / langgraph / smolagents / google-adk"],
        "trace_name": '"a2a-coordinator"',
        "langfuse_checklist": [
            "1. Tracing: Find 'a2a-coordinator' — verify discover + route + execute + synthesize spans",
            "2. Routing: Check route-tasks span output — are the right agents selected?",
            "3. Specialists: Click specialist sub-spans — each should have focused input/output",
            "4. Scores: Check routing-accuracy >= 0.5 for multi-agent queries",
            "5. Synthesis: Read final answer — does it integrate specialist outputs coherently?",
            "6. A2A Server: Filter by 'a2a-server' tag to see server-side traces",
            "7. Compare: Single-agent vs multi-agent queries — does routing add value or overhead?",
        ],
        "takeaways": [
            ("Agent Cards are the API contract for A2A", "Clear capability descriptions determine routing quality — make them excellent"),
            ("Route narrowly, not broadly", "Focused sub-tasks produce better specialist outputs than vague delegations"),
            ("A2A task lifecycle enables tracking", "submitted → working → completed/failed gives visibility into multi-agent execution"),
            ("Synthesis is the hardest part", "Combining heterogeneous specialist outputs into a coherent answer requires explicit instructions"),
            ("Start with 2-3 specialists, not 10", "More agents = more routing errors — expand gradually based on data"),
        ],
    },

    # ── Lab 13: A2A Orchestrator-Worker ──────────────────────────────
    {
        "num": "13", "dir_name": "a2a_orchestrator",
        "title": "A2A Orchestrator-Worker",
        "pattern": "A2A Orchestrator-Worker",
        "subtitle": "Dynamic task decomposition, parallel worker dispatch, result synthesis",
        "tagline": "Divide and conquer — let the orchestrator plan, let workers execute",
        "svg": "13-a2a-orchestrator-lab.svg",
        "why_subtitle": "When tasks are too complex for one agent and need dynamic decomposition at runtime",
        "what_it_does": [
            "  Orchestrator LLM decomposes complex tasks into 2-5 sub-tasks",
            "  Creates A2A worker agents on-the-fly per sub-task type",
            "  Workers execute sub-tasks in parallel with KB access",
            "  Orchestrator synthesizes worker outputs into final deliverable",
        ],
        "use_cases": [
            "  Complex system design (API + DB + security + testing + deployment)",
            "  Multi-file code refactoring across a codebase",
            "  Research reports requiring parallel data gathering",
            "  Any task where sub-tasks can't be predicted in advance",
        ],
        "strengths": [
            "  Dynamic decomposition adapts to any task complexity",
            "  Parallel workers reduce total latency for independent sub-tasks",
            "  Orchestrator maintains global coherence across worker outputs",
        ],
        "weaknesses": [
            "  Poor decomposition = poor results (garbage in, garbage out)",
            "  Worker outputs may contradict — synthesis must reconcile",
            "  Higher total token cost (orchestrator + N workers + synthesis)",
        ],
        "best_for": "Complex tasks that require multiple independent research/design/implementation streams",
        "how_subtitle": "Decompose dynamically → dispatch workers → execute in parallel → synthesize",
        "how_steps": [
            ("Decompose", "Orchestrator LLM breaks the task into 2-5 independent sub-tasks with types"),
            ("Dispatch Workers", "Create A2A worker agents per sub-task type, attach relevant KB context"),
            ("Execute in Parallel", "Workers process sub-tasks via A2A lifecycle, searching KB as needed"),
            ("Synthesize", "Orchestrator combines worker outputs into a comprehensive final deliverable"),
        ],
        "trace_structure": [
            '  Root: "a2a-orchestrator-worker" (as_type=agent)',
            "    decompose span (task breakdown plan)",
            "    worker-{type} sub-spans (parallel execution)",
            "    synthesize span (result combination)",
            "  Tags: lab-13, a2a-orchestrator, {framework}",
            "  A2A Server: separate traces tagged 'a2a-server'",
            "    a2a-task (agent) → search-kb (retriever) → call-ollama (generation)",
        ],
        "key_scores": [
            "  decomposition-quality (NUMERIC 0.0-1.0)",
            "    — Did decomposition cover expected sub-task types?",
            "  worker-completion (NUMERIC 0.0-1.0)",
            "    — Fraction of workers that completed",
            "  answer-grounded (BOOLEAN)",
            "  worker-count (NUMERIC) — workers spawned",
        ],
        "debug_items": [
            ("Decomposition misses key aspects", "Orchestrator prompt too vague — add examples of good decompositions"),
            ("Workers produce redundant outputs", "Sub-tasks overlap — improve decomposition specificity"),
            ("Synthesis contradicts workers", "Worker outputs conflict — add conflict resolution to synthesis prompt"),
            ("Too many workers for simple tasks", "Orchestrator over-decomposes — calibrate based on task complexity"),
        ],
        "fw_comparison": [
            ("Decomposition", "Agent decides via tool", "StateGraph: decompose → dispatch → synthesize", "Agent decides via tool"),
            ("Worker dispatch", "Tool creates A2A workers", "dispatch_workers node", "Tool creates A2A workers"),
            ("Parallelism", "Sequential tool calls", "Node processes all workers", "Sequential tool calls"),
            ("Synthesis", "Agent synthesizes", "Dedicated synthesize_node", "Agent synthesizes"),
            ("Tracing", "Auto OTEL spans", "Manual @observe per node", "Auto OTEL spans"),
            ("Best for", "Autonomous orchestration", "Explicit decompose-execute-synthesize", "Simple worker dispatch"),
        ],
        "prod_issues": [
            ("Decomposition quality varies by task", "Some tasks decompose badly", "Monitor decomposition-quality trends; add few-shot examples"),
            ("Worker failures are silent", "Failed workers produce no output", "Track worker-completion; implement retry logic"),
            ("Token cost explosion for complex tasks", "5 workers × 2K tokens each + orchestrator", "Set worker count limits; monitor total cost per trace"),
            ("Synthesis hallucination", "Orchestrator adds info not from workers", "Validate synthesis against worker outputs post-hoc"),
        ],
        "run_commands": [
            "python labs/lab13_a2a_orchestrator/pydantic_ai_a2a_orchestrator.py",
            "python labs/lab13_a2a_orchestrator/langgraph_a2a_orchestrator.py",
            "python labs/lab13_a2a_orchestrator/smolagents_a2a_orchestrator.py",
            "python labs/lab13_a2a_orchestrator/adk_a2a_orchestrator.py",
        ],
        "tags": ["lab-13", "a2a-orchestrator", "pydantic-ai / langgraph / smolagents / google-adk"],
        "trace_name": '"a2a-orchestrator-worker"',
        "langfuse_checklist": [
            "1. Tracing: Find 'a2a-orchestrator-worker' — verify decompose + worker + synthesize spans",
            "2. Decomposition: Check decompose span — is the plan reasonable for the task complexity?",
            "3. Workers: Click each worker span — does input match decomposed sub-task? Is output useful?",
            "4. Scores: Check decomposition-quality and worker-completion >= 0.5",
            "5. Synthesis: Compare final answer against individual worker outputs — is everything included?",
            "6. A2A Server: Filter by 'a2a-server' tag to see server-side traces",
            "7. Cost: Check total tokens — is the multi-worker cost justified by answer quality?",
        ],
        "takeaways": [
            ("Decomposition quality determines everything", "Bad decomposition = bad workers = bad result; invest in decomposition prompt"),
            ("Dynamic > static task planning", "Runtime decomposition adapts to each query; pre-defined splits miss edge cases"),
            ("Workers should be independent", "If worker B depends on worker A's output, they can't run in parallel"),
            ("Synthesis must reconcile conflicts", "Workers may disagree — synthesis prompt needs conflict resolution strategy"),
            ("3-5 workers is the sweet spot", "Fewer under-covers; more adds cost without proportional quality gains"),
        ],
    },

    # ── Lab 14: A2A Multi-Agent Debate ───────────────────────────────
    {
        "num": "14", "dir_name": "a2a_debate",
        "title": "A2A Multi-Agent Debate",
        "pattern": "A2A Multi-Agent Debate",
        "subtitle": "Multiple perspectives argue, a judge evaluates and synthesizes",
        "tagline": "Better answers through adversarial refinement — let agents disagree productively",
        "svg": "14-a2a-debate-lab.svg",
        "why_subtitle": "When you need balanced, nuanced answers that consider multiple viewpoints",
        "what_it_does": [
            "  Assign distinct perspectives to A2A agents (advocate, critic, pragmatist)",
            "  Each agent argues from their assigned viewpoint with evidence",
            "  Judge agent scores arguments on reasoning, evidence, counterargument quality",
            "  Judge synthesizes a balanced verdict incorporating the best from all sides",
        ],
        "use_cases": [
            "  Technical decision-making (framework X vs Y)",
            "  Policy analysis requiring multiple stakeholder views",
            "  Code review with adversarial testing (defender vs attacker)",
            "  Any scenario where balanced analysis beats a single perspective",
        ],
        "strengths": [
            "  Adversarial perspectives catch blind spots",
            "  Judge scoring provides quantitative quality metrics",
            "  Synthesis is more nuanced than single-agent output",
        ],
        "weaknesses": [
            "  3+ LLM calls per topic (one per perspective + judge)",
            "  Quality depends on perspective assignment",
            "  Judge may favor one perspective due to prompt bias",
        ],
        "best_for": "Complex decisions, trade-off analysis, and any topic where a single viewpoint is insufficient",
        "how_subtitle": "Propose from multiple perspectives → judge evaluates → synthesize balanced verdict",
        "how_steps": [
            ("Assign Perspectives", "Create A2A agents for each perspective (advocate, critic, pragmatist)"),
            ("Propose Arguments", "Each agent argues from their viewpoint with thesis, evidence, and counterarguments"),
            ("Judge & Score", "Judge scores each argument on reasoning, evidence, and counterargument quality"),
            ("Synthesize Verdict", "Judge produces a balanced verdict incorporating the best from all sides"),
        ],
        "trace_structure": [
            '  Root: "a2a-debate" (as_type=agent)',
            "    propose-{perspective} sub-spans for each perspective",
            "    judge-debate span (scoring + synthesis)",
            "  Tags: lab-14, a2a-debate, {framework}",
            "  A2A Server: separate traces tagged 'a2a-server'",
            "    a2a-task (agent) → search-kb (retriever) → call-ollama (generation)",
        ],
        "key_scores": [
            "  debate-coverage (NUMERIC 0.0-1.0)",
            "    — Fraction of expected perspectives that argued",
            "  judge-quality (NUMERIC 0.0-1.0)",
            "    — Avg reasoning score across all participants",
            "  answer-grounded (BOOLEAN)",
            "  perspective-count (NUMERIC)",
        ],
        "debug_items": [
            ("Perspectives argue the same points", "Perspective assignments too similar — differentiate more clearly"),
            ("Judge always picks one side", "Judge prompt biased — add explicit instruction for balance"),
            ("Arguments are superficial", "Proposer prompt too short — require specific evidence count"),
            ("Synthesis ignores minority viewpoint", "Synthesis doesn't mention all perspectives — enforce attribution"),
        ],
        "fw_comparison": [
            ("Debate setup", "Agent calls propose tool per perspective", "StateGraph: propose → judge → output", "Agent calls propose tool per perspective"),
            ("Perspectives", "A2A agents with different system prompts", "Iterate perspectives in propose_node", "A2A agents with different system prompts"),
            ("Judging", "Tool processes all arguments", "Dedicated judge_debate node", "Tool processes all arguments"),
            ("Scoring", "JSON parsing from judge output", "JSON parsing from judge output", "JSON parsing from judge output"),
            ("Tracing", "Auto OTEL spans", "Manual @observe per node", "Auto OTEL spans"),
            ("Best for", "Autonomous debate flow", "Explicit propose-judge-synthesize", "Simple debate via tools"),
        ],
        "prod_issues": [
            ("Perspective quality varies with model", "Smaller models struggle with nuanced perspectives", "Track per-perspective scores; increase temperature for diversity"),
            ("Judge bias toward longer arguments", "Length ≠ quality but models correlate them", "Add explicit length-normalization to judge prompt"),
            ("Cost scales with perspective count", "3 perspectives + judge = 4 LLM calls", "Use 2 perspectives for simple topics, 3 for complex"),
            ("Debates on factual topics are wasteful", "No point debating facts — only debate opinions/tradeoffs", "Route factual queries to research agent, not debate"),
        ],
        "run_commands": [
            "python labs/lab14_a2a_debate/pydantic_ai_a2a_debate.py",
            "python labs/lab14_a2a_debate/langgraph_a2a_debate.py",
            "python labs/lab14_a2a_debate/smolagents_a2a_debate.py",
            "python labs/lab14_a2a_debate/adk_a2a_debate.py",
        ],
        "tags": ["lab-14", "a2a-debate", "pydantic-ai / langgraph / smolagents / google-adk"],
        "trace_name": '"a2a-debate"',
        "langfuse_checklist": [
            "1. Tracing: Find 'a2a-debate' — verify propose + judge spans",
            "2. Perspectives: Click each propose span — distinct arguments from each viewpoint?",
            "3. Judge: Check judge-debate span — scoring JSON + synthesized verdict",
            "4. Scores: Check debate-coverage = 1.0 (all perspectives participated)",
            "5. Quality: Compare judge-quality across topics — which topics produce better debates?",
            "6. A2A Server: Filter by 'a2a-server' tag to see server-side traces",
            "7. Balance: Read synthesis — does it fairly represent all perspectives?",
        ],
        "takeaways": [
            ("Adversarial perspectives catch blind spots", "A single agent misses counterarguments; multiple perspectives find them"),
            ("Judge scoring quantifies argument quality", "Numeric scores enable tracking debate quality over time"),
            ("2-3 perspectives is optimal", "More adds diminishing returns; fewer misses important viewpoints"),
            ("Debate is for opinions, not facts", "Don't debate 'What is Python?' — debate 'Should we use Python for this?'"),
            ("Synthesis is more valuable than any single argument", "The judge's balanced verdict is the real output, not who 'won'"),
        ],
    },
]


# ══════════════════════════════════════════════════════════════════════════
# GENERATE ALL
# ══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(f"Generating {len(LABS)} lab presentations...")
    for lab in LABS:
        generate_lab_pptx(lab)
    print(f"\nDone! {len(LABS)} PPTX files generated.")
