#!/usr/bin/env python3
"""Generate individual PPTX presentations for each of the 7 labs.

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

COLORS = [GR, BL, PU, YE, OR, RD, TL]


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
        ],
        "tags": ["lab-01", "pipeline", "pydantic-ai / langgraph / smolagents"],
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
        ],
        "tags": ["lab-02", "router", "pydantic-ai / langgraph / smolagents"],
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
        ],
        "tags": ["lab-03", "parallelization", "pydantic-ai / langgraph / smolagents"],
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
            "  If score < threshold, optimizer rewrites with feedback",
            "  Loop repeats until convergence or max iterations",
        ],
        "use_cases": [
            "  Q&A quality: generate → evaluate accuracy/completeness → refine",
            "  Code generation: write → run tests → fix failures → iterate",
            "  Compliance content: draft → evaluate policy adherence → revise",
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
            ("Check Convergence", "If Overall score >= 0.7 or max iterations reached → stop. Otherwise → optimize"),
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
        ],
        "tags": ["lab-04", "evaluator-optimizer", "pydantic-ai / langgraph / smolagents"],
        "trace_name": '"eval-opt-loop"',
        "langfuse_checklist": [
            "1. Tracing: Find 'eval-opt-loop' — count generate/evaluate/optimize cycles",
            "2. Scores: Plot iteration-{n}-quality progression — should trend upward",
            "3. Final Score: Check final-quality meets your threshold (>= 0.7)",
            "4. Iteration Count: Lower is better — most queries should converge in 1-2 cycles",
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
        ],
        "tags": ["lab-05", "tool-use", "pydantic-ai / langgraph / smolagents"],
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
        ],
        "tags": ["lab-06", "react", "pydantic-ai / langgraph / smolagents"],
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
        ],
        "tags": ["lab-07", "planning", "pydantic-ai / langgraph / smolagents"],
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
]


# ══════════════════════════════════════════════════════════════════════════
# GENERATE ALL
# ══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(f"Generating {len(LABS)} lab presentations...")
    for lab in LABS:
        generate_lab_pptx(lab)
    print(f"\nDone! {len(LABS)} PPTX files generated.")
