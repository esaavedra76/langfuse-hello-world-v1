#!/usr/bin/env python3
"""Generate the Langfuse Hello World workshop presentation."""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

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


def add_bg(slide):
    """Fill the slide background with BG_DARK."""
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG_DARK


def add_text_box(slide, left, top, width, height, text, font_size=18,
                 color=WHITE, bold=False, alignment=PP_ALIGN.LEFT, font_name="Segoe UI"):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = font_name
    p.alignment = alignment
    return tf


def add_bullet_slide(slide, left, top, width, height, items, font_size=18,
                     color=WHITE, bullet_color=ACCENT_LIGHT):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = item
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = "Segoe UI"
        p.space_after = Pt(8)
        p.level = 0
    return tf


def add_card(slide, left, top, width, height, color=BG_CARD):
    shape = slide.shapes.add_shape(
        1, Inches(left), Inches(top), Inches(width), Inches(height)  # 1 = rectangle
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


# ==========================================================================
# SLIDE 1 — Title
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
add_bg(slide)
add_text_box(slide, 1, 1.5, 11.3, 1.2, "Langfuse Hello World", 44, WHITE, True, PP_ALIGN.CENTER)
add_text_box(slide, 1, 2.8, 11.3, 0.8, "A Hands-On Workshop for LLM Observability", 26, ACCENT_LIGHT, False, PP_ALIGN.CENTER)
add_text_box(slide, 1, 4.2, 11.3, 0.6, "Langfuse server v3.163.0  |  Python SDK v4  |  Docker + Ollama  |  100% local", 18, GRAY, False, PP_ALIGN.CENTER)
add_text_box(slide, 1, 5.5, 11.3, 0.6, "http://localhost:3000", 20, GREEN, False, PP_ALIGN.CENTER)

# ==========================================================================
# SLIDE 2 — Why LLM Observability?
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.5, 11.7, 0.8, "Why LLM Observability Matters", 36, WHITE, True)

problems = [
    ("Non-deterministic outputs", "The same prompt can produce different answers every time"),
    ("Debugging is hard", "You can't set breakpoints inside a model — you need to see what went in and out"),
    ("Costs are opaque", "Without tracking, you don't know where your budget goes until the bill arrives"),
    ("Quality is subjective", 'You can\'t "assert response == expected" — you need richer evaluation'),
    ("Prompts change constantly", "Prompt iterations happen faster than code deploys"),
]

for i, (title, desc) in enumerate(problems):
    y = 1.6 + i * 1.05
    add_card(slide, 0.8, y, 11.7, 0.9)
    add_text_box(slide, 1.1, y + 0.05, 3.5, 0.4, title, 18, ORANGE, True)
    add_text_box(slide, 4.6, y + 0.05, 7.6, 0.8, desc, 16, GRAY)

# ==========================================================================
# SLIDE 3 — What Langfuse Provides
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.5, 11.7, 0.8, "Langfuse: The LLM Engineering Platform", 36, WHITE, True)

features = [
    ("Tracing", "Full execution traces with nested spans, inputs/outputs, timing", GREEN),
    ("Prompt Management", "Version, label, and deploy prompts without code changes", ACCENT_LIGHT),
    ("Sessions & Users", "Group traces into conversations, track per-user behavior", YELLOW),
    ("Datasets & Experiments", "Golden test sets for repeatable benchmarks", ORANGE),
    ("Scores & Feedback", "Attach quality signals: user feedback, programmatic checks", GREEN),
    ("LLM-as-a-Judge", "Automated evaluation at scale using rubric-based LLM judges", ACCENT_LIGHT),
    ("Cost Tracking", "Token usage and spend per user, feature, or model", YELLOW),
]

for i, (title, desc, color) in enumerate(features):
    y = 1.5 + i * 0.8
    add_text_box(slide, 1.0, y, 3.0, 0.4, title, 20, color, True)
    add_text_box(slide, 4.2, y, 8.3, 0.5, desc, 16, GRAY)

# ==========================================================================
# SLIDE 4 — Architecture
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.5, 11.7, 0.8, "Architecture Overview", 36, WHITE, True)

# Python scripts box
add_card(slide, 1.5, 1.5, 10.3, 1.0, RGBColor(0x30, 0x30, 0x55))
add_text_box(slide, 1.7, 1.55, 10, 0.5, "Your Python Scripts", 20, WHITE, True, PP_ALIGN.CENTER)
add_text_box(slide, 1.7, 1.95, 10, 0.4, "langfuse SDK  +  Ollama native API (think: false)  +  Ollama", 14, GRAY, False, PP_ALIGN.CENTER)

# Langfuse + Ollama
add_card(slide, 1.5, 2.9, 4.8, 1.0, RGBColor(0x40, 0x30, 0x70))
add_text_box(slide, 1.7, 2.95, 4.4, 0.5, "Langfuse Web  :3000", 18, ACCENT_LIGHT, True, PP_ALIGN.CENTER)
add_text_box(slide, 1.7, 3.35, 4.4, 0.4, "UI + API", 14, GRAY, False, PP_ALIGN.CENTER)

add_card(slide, 7.0, 2.9, 4.8, 1.0, RGBColor(0x30, 0x45, 0x30))
add_text_box(slide, 7.2, 2.95, 4.4, 0.5, "Ollama  :11434", 18, GREEN, True, PP_ALIGN.CENTER)
add_text_box(slide, 7.2, 3.35, 4.4, 0.4, "Local LLM Server", 14, GRAY, False, PP_ALIGN.CENTER)

# Worker
add_card(slide, 1.5, 4.3, 4.8, 0.8, RGBColor(0x35, 0x35, 0x50))
add_text_box(slide, 1.7, 4.35, 4.4, 0.5, "Langfuse Worker", 16, ACCENT_LIGHT, True, PP_ALIGN.CENTER)
add_text_box(slide, 1.7, 4.65, 4.4, 0.4, "Async event processing", 13, GRAY, False, PP_ALIGN.CENTER)

# Infrastructure
infra = [
    ("Postgres", ":5432", "Config & users"),
    ("Redis", ":6380 (host)", "Cache & queues"),
    ("ClickHouse", ":8123", "Trace analytics"),
    ("MinIO", ":9090", "Blob storage (S3)"),
]
for i, (name, port, desc) in enumerate(infra):
    x = 1.0 + i * 3.05
    add_card(slide, x, 5.5, 2.8, 1.2, RGBColor(0x2A, 0x2A, 0x45))
    add_text_box(slide, x + 0.1, 5.55, 2.6, 0.4, f"{name}  {port}", 15, WHITE, True, PP_ALIGN.CENTER)
    add_text_box(slide, x + 0.1, 5.9, 2.6, 0.6, desc, 13, GRAY, False, PP_ALIGN.CENTER)

# ==========================================================================
# SLIDE 5 — Demo 01: Tracing
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 8, 0.7, "Demo 01: Tracing Basics", 36, WHITE, True)
add_text_box(slide, 0.8, 0.9, 11, 0.5, "The foundation — every other feature builds on traces", 18, ACCENT_LIGHT)

add_text_box(slide, 0.8, 1.6, 5.5, 0.5, "What the code does:", 22, YELLOW, True)
add_bullet_slide(slide, 0.8, 2.1, 5.5, 2.5, [
    "  @observe decorator wraps functions into spans",
    "  Nested calls create parent-child relationships",
    "  LLM calls are tracked as 'generations'",
    "  Inputs, outputs, tokens, and timing are captured",
    "  as_type: agent, tool, retriever, evaluator, chain, generation",
], 16, GRAY)

add_text_box(slide, 7, 1.6, 5.5, 0.5, "What to look for in the UI:", 22, GREEN, True)
add_bullet_slide(slide, 7, 2.1, 5.8, 2.5, [
    "  Tracing (sidebar) > click a trace > waterfall view",
    "  See the full execution: retrieve > generate",
    "  Click a generation to see exact prompt + response",
    "  Check token counts on each generation",
    "  Metadata panel shows custom annotations",
], 16, GRAY)

add_card(slide, 0.8, 4.8, 11.7, 1.2, RGBColor(0x20, 0x30, 0x20))
add_text_box(slide, 1.1, 4.9, 11, 0.4, "Key Insight", 20, GREEN, True)
add_text_box(slide, 1.1, 5.3, 11, 0.6,
             "Tracing answers the #1 debugging question: \"What did the model actually see, and what did it return?\"", 16, WHITE)

add_card(slide, 0.8, 6.1, 11.7, 0.8, RGBColor(0x30, 0x20, 0x20))
add_text_box(slide, 1.1, 6.2, 11, 0.6,
             "Tip: If traces are missing in the UI, disable the \"fast (preview)\" toggle at the top of the Tracing page. "
             "It uses ClickHouse which may be incomplete in self-hosted setups.", 14, YELLOW)

# ==========================================================================
# SLIDE 6 — Demo 02: Prompt Management
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 8, 0.7, "Demo 02: Prompt Management", 36, WHITE, True)
add_text_box(slide, 0.8, 0.9, 11, 0.5, "Prompts are your LLM's source code — manage them accordingly", 18, ACCENT_LIGHT)

add_text_box(slide, 0.8, 1.6, 5.5, 0.5, "How it works:", 22, YELLOW, True)
add_bullet_slide(slide, 0.8, 2.1, 5.5, 2.5, [
    "  Create prompts with variables: {{topic}}",
    "  Version them: v1 (production), v2 (staging)",
    "  Fetch by label, not version number",
    "  Config (temperature, model) lives with the prompt",
], 16, GRAY)

add_text_box(slide, 7, 1.6, 5.5, 0.5, "Why it matters:", 22, GREEN, True)
add_bullet_slide(slide, 7, 2.1, 5.8, 2.5, [
    "  Iterate on prompts without redeploying code",
    "  A/B test prompt versions with labels",
    "  Track which prompt version produced which output",
    "  Rollback instantly by moving the label",
], 16, GRAY)

add_card(slide, 0.8, 4.5, 11.7, 2.0, RGBColor(0x20, 0x20, 0x35))
add_text_box(slide, 1.1, 4.6, 11, 0.4, "The Workflow", 20, ACCENT_LIGHT, True)
add_text_box(slide, 1.1, 5.1, 11, 1.2,
             "1. Create prompt v1, label it 'production'\n"
             "2. Code fetches get_prompt('summarizer', label='production')\n"
             "3. Create prompt v2 with improvements, label it 'staging'\n"
             "4. Test v2, then move 'production' label to v2 — zero code changes", 16, WHITE)

# ==========================================================================
# SLIDE 7 — Demo 03: Sessions & Users
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 8, 0.7, "Demo 03: Sessions & Users", 36, WHITE, True)
add_text_box(slide, 0.8, 0.9, 11, 0.5, "Real apps have conversations, not isolated requests", 18, ACCENT_LIGHT)

add_text_box(slide, 0.8, 1.6, 5.5, 0.5, "Sessions:", 22, YELLOW, True)
add_bullet_slide(slide, 0.8, 2.1, 5.5, 2, [
    "  Group related traces into a conversation",
    "  See the full user journey, not just one turn",
    "  Debug multi-turn context issues",
], 16, GRAY)

add_text_box(slide, 7, 1.6, 5.5, 0.5, "Users:", 22, GREEN, True)
add_bullet_slide(slide, 7, 2.1, 5.8, 2, [
    "  Track per-user behavior and costs",
    "  Investigate issues: \"User X had a problem\"",
    "  Aggregate metrics by user segment",
], 16, GRAY)

add_card(slide, 0.8, 4.3, 11.7, 1.5, RGBColor(0x20, 0x30, 0x20))
add_text_box(slide, 1.1, 4.4, 11, 0.4, "Key Insight", 20, GREEN, True)
add_text_box(slide, 1.1, 4.85, 11, 1.0,
             "session_id and user_id transform Langfuse from a debugging tool into a product analytics platform. "
             "You can answer: \"What did this user experience?\" and \"How does usage differ across user segments?\"", 16, WHITE)

# ==========================================================================
# SLIDE 8 — Demo 04: Datasets & Experiments
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 8, 0.7, "Demo 04: Datasets & Experiments", 36, WHITE, True)
add_text_box(slide, 0.8, 0.9, 11, 0.5, "Repeatable benchmarks — know if your changes help or hurt", 18, ACCENT_LIGHT)

add_text_box(slide, 0.8, 1.6, 11.7, 0.5, "The Problem:", 22, ORANGE, True)
add_text_box(slide, 0.8, 2.1, 11.7, 0.5,
             "You changed a prompt. Quality seems better on a few test queries. But is it actually better across the board?",
             16, GRAY)

add_text_box(slide, 0.8, 2.9, 5.5, 0.5, "The Solution:", 22, YELLOW, True)
add_bullet_slide(slide, 0.8, 3.4, 5.5, 2.5, [
    "  Create a golden dataset: inputs + expected outputs",
    "  Run experiments: pipeline against the dataset",
    "  Compare runs: which version performs better?",
    "  Track regression: catch quality drops before prod",
], 16, GRAY)

add_text_box(slide, 7, 2.9, 5.5, 0.5, "In the UI:", 22, GREEN, True)
add_bullet_slide(slide, 7, 3.4, 5.8, 2.5, [
    "  Datasets (sidebar) > qa-golden-set > 5 items",
    "  Each item links to experiment runs",
    "  Side-by-side comparison of outputs",
    "  Foundation for CI/CD quality gates",
], 16, GRAY)

# ==========================================================================
# SLIDE 9 — Demo 05: Scores & Feedback
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 8, 0.7, "Demo 05: Scores & Feedback", 36, WHITE, True)
add_text_box(slide, 0.8, 0.9, 11, 0.5, "Quantify quality — Tracing (sidebar) > click trace > Scores tab, or Scores (sidebar)", 18, ACCENT_LIGHT)

# Score types
types = [
    ("Numeric", "0-1 scale (e.g., user satisfaction)", "user-feedback: 0 or 1"),
    ("Categorical", "Labels (e.g., quality tiers)", "quality-label: good / poor / excellent"),
    ("Boolean", "Pass/fail checks", "format-valid: true / false"),
    ("Programmatic", "Computed from output", "response-length: normalized 0-1"),
]

for i, (stype, desc, example) in enumerate(types):
    y = 1.6 + i * 1.15
    add_card(slide, 0.8, y, 11.7, 1.0)
    add_text_box(slide, 1.1, y + 0.05, 2.5, 0.4, stype, 20, YELLOW, True)
    add_text_box(slide, 3.8, y + 0.05, 4.0, 0.4, desc, 16, GRAY)
    add_text_box(slide, 8.0, y + 0.05, 4.2, 0.4, example, 14, ACCENT_LIGHT)

add_card(slide, 0.8, 6.0, 11.7, 1.0, RGBColor(0x20, 0x30, 0x20))
add_text_box(slide, 1.1, 6.1, 11, 0.4, "Key Insight", 20, GREEN, True)
add_text_box(slide, 1.1, 6.5, 11, 0.5,
             "Scores turn subjective quality into data you can track, alert on, and optimize against.", 16, WHITE)

# ==========================================================================
# SLIDE 10 — Demo 06: LLM-as-a-Judge
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 8, 0.7, "Demo 06: LLM-as-a-Judge", 36, WHITE, True)
add_text_box(slide, 0.8, 0.9, 11, 0.5, "Automated evaluation at scale — because humans don't scale", 18, ACCENT_LIGHT)

add_text_box(slide, 0.8, 1.6, 5.5, 0.5, "How it works:", 22, YELLOW, True)
add_bullet_slide(slide, 0.8, 2.1, 5.5, 3, [
    "  1. Register rubric prompts in Langfuse",
    "  2. Your app generates an answer",
    "  3. Judge LLM evaluates using the rubric",
    "  4. Scores + reasoning attached to trace",
    "  5. Rubric linked via Prompts > Linked Generations",
], 16, GRAY)

add_text_box(slide, 7, 1.6, 5.5, 0.5, "Evaluation dimensions:", 22, GREEN, True)
add_bullet_slide(slide, 7, 2.1, 5.8, 3, [
    "  Relevance — Does it answer the question?",
    "  Conciseness — Is it appropriately brief?",
    "  Factuality — Is it accurate vs. reference?",
    "  (Define your own dimensions & rubrics)",
], 16, GRAY)

add_card(slide, 0.8, 5.2, 11.7, 1.8, RGBColor(0x20, 0x20, 0x35))
add_text_box(slide, 1.1, 5.3, 11, 0.4, "Production Pattern + Server-Side Evals", 20, ACCENT_LIGHT, True)
add_text_box(slide, 1.1, 5.75, 11, 1.2,
             "SDK: store judge rubrics as versioned prompts, track via Linked Generations.\n"
             "Server-side: Settings > LLM Connections (OpenAI provider, http://ollama:11434/v1,\n"
             "model: gemma4:26b or gemma4:e2b). Set Output token limit to 4096+ for thinking models.", 16, WHITE)

# ==========================================================================
# SLIDE 11 — Demo 07: Cost Tracking
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 8, 0.7, "Demo 07: Cost Tracking", 36, WHITE, True)
add_text_box(slide, 0.8, 0.9, 11, 0.5, "Dashboards (sidebar) — turn \"we spent $X this month\" into actionable cost intelligence", 18, ACCENT_LIGHT)

add_text_box(slide, 0.8, 1.6, 5.5, 0.5, "What you can track:", 22, YELLOW, True)
add_bullet_slide(slide, 0.8, 2.1, 5.5, 2.5, [
    "  Input tokens vs. output tokens per call",
    "  Cost per user / per feature / per model",
    "  Trends over time (is cost growing?)",
    "  Custom model pricing definitions",
], 16, GRAY)

add_text_box(slide, 7, 1.6, 5.5, 0.5, "Optimization levers:", 22, GREEN, True)
add_bullet_slide(slide, 7, 2.1, 5.8, 2.5, [
    "  Shorten system prompts (biggest cost driver)",
    "  Cache frequent identical requests",
    "  Use smaller models for simpler tasks",
    "  Set per-user or per-feature budgets",
], 16, GRAY)

add_card(slide, 0.8, 4.8, 11.7, 1.5, RGBColor(0x30, 0x25, 0x15))
add_text_box(slide, 1.1, 4.9, 11, 0.4, "Real-World Impact", 20, ORANGE, True)
add_text_box(slide, 1.1, 5.35, 11, 1.0,
             "Teams that track LLM costs typically find 30-60% of spend is avoidable: "
             "over-long prompts, redundant calls, expensive models used for simple tasks. "
             "You can't optimize what you don't measure.", 16, WHITE)

# ==========================================================================
# SLIDE 12 — Configuring Model Costs
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 8, 0.7, "Configuring Model Costs", 36, WHITE, True)
add_text_box(slide, 0.8, 0.9, 11, 0.5,
             "Popular models (OpenAI, Anthropic, Google) have built-in pricing. Custom models need manual setup.", 18, ACCENT_LIGHT)

add_text_box(slide, 0.8, 1.6, 5.5, 0.5, "Option A: Via the UI", 22, YELLOW, True)
add_bullet_slide(slide, 0.8, 2.1, 5.5, 3.0, [
    "  Settings (sidebar) > Models tab",
    "  Click + Add model definition",
    "  Set model name, match pattern (regex),",
    "    input price, output price, tokenizer",
    "  Match pattern maps model names in traces",
    "    to this pricing definition",
], 16, GRAY)

add_text_box(slide, 7, 1.6, 5.5, 0.5, "Option B: Via the API", 22, GREEN, True)
add_bullet_slide(slide, 7, 2.1, 5.8, 3.0, [
    "  from langfuse.api import LangfuseAPI",
    "  rest_api.models.create(",
    "    model_name, match_pattern,",
    "    unit=\"TOKENS\",",
    "    input_price, output_price,",
    "    tokenizer_id, tokenizer_config)",
    "  See 07_cost_tracking.py for full example",
], 15, GRAY)

# Model definition fields table
fields = [
    ("Model name", "Display name", "gemini-3.1-flash-lite-preview"),
    ("Match pattern", "Regex against model param in traces", r"gemini-3\.1-flash-lite.*"),
    ("Input / Output price", "Cost per token", "$0.10 / $0.40 per 1M tokens"),
    ("Tokenizer", "How Langfuse counts tokens", "openai (tokenizerModel: gpt-4o)"),
]

add_text_box(slide, 0.8, 5.2, 11.7, 0.4, "Fields to configure:", 18, WHITE, True)
for i, (field, desc, example) in enumerate(fields):
    y = 5.65 + i * 0.45
    add_text_box(slide, 1.0, y, 2.8, 0.4, field, 14, ORANGE, True)
    add_text_box(slide, 3.9, y, 3.5, 0.4, desc, 14, GRAY)
    add_text_box(slide, 7.5, y, 4.8, 0.4, example, 13, ACCENT_LIGHT)

# ==========================================================================
# SLIDE 13 — Quick Start Summary
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 11.7, 0.7, "Quick Start", 36, WHITE, True)

steps = [
    ("1", "docker compose up -d", "Start the full stack"),
    ("2", "uv sync", "Install Python dependencies (creates .venv automatically)"),
    ("3", "python scripts/00_setup.py", "Pull model + verify connectivity"),
    ("4", "python scripts/01_tracing_basics.py", "Run first demo"),
    ("5", "Open http://localhost:3000", "Explore the Langfuse UI (Tracing, Dashboards, Prompts, ...)"),
]

for i, (num, cmd, desc) in enumerate(steps):
    y = 1.3 + i * 1.1
    add_card(slide, 0.8, y, 11.7, 0.95)
    add_text_box(slide, 1.1, y + 0.1, 0.6, 0.5, num, 28, ACCENT, True, PP_ALIGN.CENTER)
    add_text_box(slide, 1.8, y + 0.05, 5.5, 0.5, cmd, 18, GREEN, True)
    add_text_box(slide, 1.8, y + 0.45, 5.5, 0.4, desc, 14, GRAY)

add_text_box(slide, 0.8, 6.8, 11.7, 0.5,
             "Login:  admin@example.com  /  admin123", 18, YELLOW, False, PP_ALIGN.CENTER)

# ==========================================================================
# SLIDE — Switching Providers & Models
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 11.7, 0.7, "Switching Providers & Models", 36, WHITE, True)
add_text_box(slide, 0.8, 0.9, 11.7, 0.5,
             "Two env vars control everything — zero code changes across all 8 demos and 91 lab scripts", 18, ACCENT_LIGHT)

add_card(slide, 0.8, 1.5, 5.2, 1.2, RGBColor(0x20, 0x30, 0x20))
add_text_box(slide, 1.1, 1.55, 4.8, 0.4, ".env — the two key variables:", 16, GREEN, True)
add_text_box(slide, 1.1, 1.95, 4.8, 0.6,
             "LLM_PROVIDER=ollama\n"
             "OLLAMA_MODEL=gemma4:e2b", 16, WHITE)

add_card(slide, 6.3, 1.5, 6.2, 1.2, RGBColor(0x20, 0x20, 0x35))
add_text_box(slide, 6.5, 1.55, 5.8, 0.4, "Cloud extras:", 16, ACCENT_LIGHT, True)
add_text_box(slide, 6.5, 1.95, 5.8, 0.6,
             "uv sync --extra azure\n"
             "uv sync --extra gcp\n"
             "uv sync --extra aws", 14, GRAY)

# Model catalog
providers = [
    ("Ollama", "ollama", [
        ("gemma4:e2b", "7.2 GB, default"),
        ("gemma4:e4b", "9.6 GB, edge 4.5B"),
        ("gemma4:26b", "18 GB, judge/eval"),
        ("gemma4:31b", "20 GB, highest quality"),
    ], GREEN),
    ("Azure OpenAI", "azure", [
        ("gpt-4o", "Flagship multimodal"),
        ("gpt-4.1", "Latest reasoning"),
        ("gpt-4.1-mini", "Cheaper reasoning"),
        ("gpt-4.1-nano", "Fastest, lowest cost"),
    ], ACCENT_LIGHT),
    ("Google Gemini", "gcp", [
        ("gemini-2.5-flash", "Fast, balanced"),
        ("gemini-2.5-pro", "Highest quality"),
        ("gemini-2.0-flash-lite", "Cheapest"),
        ("", ""),
    ], YELLOW),
    ("AWS Bedrock", "aws", [
        ("claude-sonnet-4-5-*", "Claude Sonnet 4.5"),
        ("claude-haiku-4-5-*", "Claude Haiku 4.5"),
        ("nova-pro-v1:0", "Amazon Nova Pro"),
        ("mistral-large-3-*", "Mistral Large 3"),
    ], ORANGE),
]

for col, (name, provider_key, models, color) in enumerate(providers):
    x = 0.8 + col * 3.15
    y_top = 3.0
    add_card(slide, x, y_top, 3.0, 3.8, BG_CARD)
    add_text_box(slide, x + 0.15, y_top + 0.05, 2.7, 0.35, name, 16, color, True, PP_ALIGN.CENTER)
    add_text_box(slide, x + 0.15, y_top + 0.35, 2.7, 0.25,
                 f"LLM_PROVIDER={provider_key}", 11, GRAY, False, PP_ALIGN.CENTER)
    for j, (model, desc) in enumerate(models):
        my = y_top + 0.75 + j * 0.72
        if model:
            add_text_box(slide, x + 0.15, my, 2.7, 0.3, model, 12, WHITE, True)
            add_text_box(slide, x + 0.15, my + 0.28, 2.7, 0.3, desc, 10, GRAY)

# ==========================================================================
# SLIDE — Prompt Management: File vs. Langfuse
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 11.7, 0.7, "Prompt Management: File vs. Langfuse", 36, WHITE, True)
add_text_box(slide, 0.8, 0.9, 11.7, 0.5,
             "All scripts support both prompt sources — switch with one env var", 18, ACCENT_LIGHT)

# File mode
add_card(slide, 0.5, 1.5, 6.0, 2.5, RGBColor(0x20, 0x20, 0x35))
add_text_box(slide, 0.7, 1.55, 5.6, 0.4, "PROMPT_SOURCE=file  (default)", 18, YELLOW, True)
add_bullet_slide(slide, 0.7, 2.0, 5.6, 2.0, [
    "  Prompts in prompts/*.txt on disk",
    "  No Langfuse setup needed",
    "  Great for development and learning",
    "  Edit files, re-run script",
], 15, GRAY)

# Langfuse mode
add_card(slide, 6.7, 1.5, 6.0, 2.5, RGBColor(0x1A, 0x30, 0x20))
add_text_box(slide, 6.9, 1.55, 5.6, 0.4, "PROMPT_SOURCE=langfuse  (production)", 18, GREEN, True)
add_bullet_slide(slide, 6.9, 2.0, 5.6, 2.0, [
    "  Prompts versioned in Langfuse UI",
    "  Labels: production, staging, latest",
    "  Edit without code changes or redeploys",
    "  Track: Prompts > Linked Generations",
], 15, GRAY)

# Steps
add_card(slide, 0.5, 4.3, 12.2, 2.8, BG_CARD)
add_text_box(slide, 0.7, 4.35, 12, 0.4, "How to switch to Langfuse prompts:", 18, ACCENT_LIGHT, True)
add_bullet_slide(slide, 0.7, 4.8, 12, 2.0, [
    "  1. python scripts/upload_prompts.py              # upload all 28+ prompts with 'production' label",
    "  2. Set PROMPT_SOURCE=langfuse in .env             # scripts now fetch from Langfuse",
    "  3. Edit prompts in Langfuse UI: Prompts (sidebar) # version, label, iterate",
    "  4. python scripts/upload_prompts.py --list        # verify which prompts are uploaded",
    "  5. python scripts/upload_prompts.py --label staging  # A/B test with different labels",
], 14, GRAY)

# ==========================================================================
# SLIDE 13 — Build Your Own
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 11.7, 0.7, "Build Your Own: Hello World Exercise", 36, WHITE, True)
add_text_box(slide, 0.8, 0.9, 11.7, 0.5, "Create my-app/ folder with your own traced LLM application", 18, ACCENT_LIGHT)

add_text_box(slide, 0.8, 1.6, 5.5, 0.5, "Steps:", 22, YELLOW, True)
add_bullet_slide(slide, 0.8, 2.1, 5.5, 3.5, [
    "  1. mkdir my-app",
    "  2. Write system_prompt.txt (external file)",
    "  3. Write app.py with @observe + OllamaClient",
    "  4. Set user_id via propagate_attributes()",
    "  5. Record input/output on generation",
    "  6. langfuse.flush() before exit",
    "  7. Check Tracing + Users in Langfuse UI",
], 16, GRAY)

add_text_box(slide, 7, 1.6, 5.5, 0.5, "Key patterns:", 22, GREEN, True)
add_bullet_slide(slide, 7, 2.1, 5.8, 3.5, [
    "  as_type: generation, agent, tool, retriever, evaluator, chain",
    "  OllamaClient (not OpenAI) for think:false",
    "  propagate_attributes() for session_id / user_id",
    "  prompt= to link managed prompts",
    "  External files for all prompts/data",
    "  flush() before script exit",
], 16, GRAY)

add_card(slide, 0.8, 5.8, 11.7, 1.2, RGBColor(0x20, 0x30, 0x20))
add_text_box(slide, 1.1, 5.9, 11, 0.4, "Stretch Goals", 20, GREEN, True)
add_text_box(slide, 1.1, 6.3, 11, 0.6,
             "Add scoring (score_current_trace)  |  Prompt management (get_prompt + prompt=)  |  "
             "Sessions (session_id via propagate_attributes)  |  LLM-as-a-Judge (judge rubrics as managed prompts)", 15, GRAY)

# ==========================================================================
# SLIDE — Agentic Architecture Labs Overview
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 11.7, 0.7, "Agentic Architecture Labs", 36, WHITE, True)
add_text_box(slide, 0.8, 0.9, 11.7, 0.5,
             "14 patterns x 4 frameworks x 2 variants + 32 OCR + 1 MCP = 145 lab scripts", 18, ACCENT_LIGHT)

labs_data = [
    ("01", "Pipeline Chain", "Customer feedback processing", "Per-stage timing"),
    ("02", "Router", "Support ticket routing", "Routing accuracy"),
    ("03", "Parallelization", "Product review multi-analysis", "Sibling span latency"),
    ("04", "Eval-Optimizer", "Technical Q&A refinement", "Quality progression"),
    ("05", "Tool Use", "Research assistant", "Tool selection tracking"),
    ("06", "ReAct Agent", "Fact verification", "Iteration depth"),
    ("07", "Planning Agent", "Technology research planner", "Plan completion ratio"),
    ("08", "RAG Agent", "Knowledge base Q&A", "Retrieval relevance"),
    ("09", "Tool Calling + MCP", "Multi-domain tool orchestration", "Tool chaining, MCP"),
    ("10", "RAG + Reranking", "Multi-strategy retrieval", "Rerank precision"),
    ("11", "GraphRAG", "Knowledge graph retrieval", "Graph connectivity"),
    ("12", "A2A Communication", "Agent-to-Agent routing", "Task routing"),
    ("13", "A2A Orchestrator", "Dynamic task decomposition", "Sub-task dispatch"),
    ("14", "A2A Debate", "Multi-perspective argumentation", "Consensus quality"),
]

# Table header
add_card(slide, 0.8, 1.5, 11.7, 0.4, ACCENT)
add_text_box(slide, 1.0, 1.51, 1.0, 0.35, "Lab", 11, WHITE, True)
add_text_box(slide, 2.1, 1.51, 2.5, 0.35, "Pattern", 11, WHITE, True)
add_text_box(slide, 4.7, 1.51, 3.5, 0.35, "Use Case", 11, WHITE, True)
add_text_box(slide, 8.5, 1.51, 3.8, 0.35, "Langfuse Focus", 11, WHITE, True)

for i, (num, pattern, use_case, lf_focus) in enumerate(labs_data):
    y = 1.95 + i * 0.33
    bg = BG_CARD if i % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
    add_card(slide, 0.8, y, 11.7, 0.31, bg)
    add_text_box(slide, 1.0, y + 0.02, 1.0, 0.28, num, 11, ACCENT_LIGHT, True)
    add_text_box(slide, 2.1, y + 0.02, 2.5, 0.28, pattern, 11, WHITE, True)
    add_text_box(slide, 4.7, y + 0.02, 3.5, 0.28, use_case, 10, GRAY)
    add_text_box(slide, 8.5, y + 0.02, 3.8, 0.28, lf_focus, 10, GREEN)

add_card(slide, 0.8, 6.65, 11.7, 0.6, RGBColor(0x20, 0x20, 0x35))
add_text_box(slide, 1.1, 6.68, 11, 0.28, "Running Labs", 16, YELLOW, True)
add_text_box(slide, 1.1, 6.95, 11, 0.28,
             "python labs/lab01_pipeline_chain/pydantic_ai_pipeline.py   |   "
             "...langgraph_pipeline.py   |   ...smolagents_pipeline.py", 12, GRAY)

# ==========================================================================
# SLIDE — Frameworks Comparison
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 11.7, 0.7, "Four Frameworks, One Pattern", 36, WHITE, True)
add_text_box(slide, 0.8, 0.9, 11.7, 0.5,
             "Each lab implements the same use case in 4 frameworks — install one at a time via uv, compare in Langfuse", 16, ACCENT_LIGHT)

# Pydantic AI
add_card(slide, 0.3, 1.6, 3.05, 4.6, RGBColor(0x1A, 0x30, 0x55))
add_text_box(slide, 0.45, 1.7, 2.75, 0.5, "Pydantic AI", 20, RGBColor(0x60, 0xA5, 0xFA), True, PP_ALIGN.CENTER)
add_text_box(slide, 0.45, 2.2, 2.75, 0.3, "v1.84  |  Primary", 11, GRAY, False, PP_ALIGN.CENTER)
add_bullet_slide(slide, 0.45, 2.55, 2.75, 3.5, [
    "  Type-safe run_sync()",
    "  @tool_plain decorators",
    "  asyncio.gather parallelism",
    "  20+ providers (Ollama, Azure)",
    "  Pydantic result_type",
    "  OTEL-native Langfuse",
    "  Most transparent",
], 11, GRAY)

# LangGraph
add_card(slide, 3.45, 1.6, 3.05, 4.6, RGBColor(0x2A, 0x1A, 0x45))
add_text_box(slide, 3.6, 1.7, 2.75, 0.5, "LangGraph", 20, RGBColor(0xA7, 0x8B, 0xFA), True, PP_ALIGN.CENTER)
add_text_box(slide, 3.6, 2.2, 2.75, 0.3, "v1.1.8  |  Stateful", 11, GRAY, False, PP_ALIGN.CENTER)
add_bullet_slide(slide, 3.6, 2.55, 2.75, 3.5, [
    "  StateGraph + TypedDict",
    "  Conditional edges",
    "  Cyclic edges for loops",
    "  Fan-out / fan-in",
    "  llm_client (no LC-openai)",
    "  @observe on nodes",
    "  Explicit control flow",
], 11, GRAY)

# smolagents
add_card(slide, 6.6, 1.6, 3.05, 4.6, RGBColor(0x1A, 0x35, 0x1A))
add_text_box(slide, 6.75, 1.7, 2.75, 0.5, "smolagents", 20, RGBColor(0x6E, 0xE7, 0xB7), True, PP_ALIGN.CENTER)
add_text_box(slide, 6.75, 2.2, 2.75, 0.3, "v1.24  |  Agent-native", 11, GRAY, False, PP_ALIGN.CENTER)
add_bullet_slide(slide, 6.75, 2.55, 2.75, 3.5, [
    "  ToolCallingAgent",
    "  @tool + Args: docstring",
    "  Agent picks tool order",
    "  Native ReAct loop",
    "  OpenAIServerModel (Ollama)",
    "  OTEL-native Langfuse",
    "  ~1,000 LOC core",
], 11, GRAY)

# Google ADK
add_card(slide, 9.75, 1.6, 3.05, 4.6, RGBColor(0x35, 0x28, 0x15))
add_text_box(slide, 9.9, 1.7, 2.75, 0.5, "Google ADK", 20, RGBColor(0xFB, 0xBF, 0x24), True, PP_ALIGN.CENTER)
add_text_box(slide, 9.9, 2.2, 2.75, 0.3, "v1.31  |  Production", 11, GRAY, False, PP_ALIGN.CENTER)
add_bullet_slide(slide, 9.9, 2.55, 2.75, 3.5, [
    "  LlmAgent + Runner",
    "  LiteLlm prefix routing",
    "  Plain Python tools",
    "  asyncio.run(run_async())",
    "  types.Content multimodal",
    "  @observe(as_type='agent')",
    "  OTEL passthrough",
], 11, GRAY)

add_card(slide, 0.5, 6.3, 12.4, 0.9, RGBColor(0x20, 0x30, 0x20))
add_text_box(slide, 0.8, 6.4, 12, 0.7,
             "Install one framework at a time: uv sync --extra <pydantic-ai|langgraph|smolagents|google-adk> --reinstall. "
             "Filter traces by tag in Langfuse to compare side-by-side.", 13, YELLOW)

# ==========================================================================
# SLIDE 14 — Recap / Key Takeaways
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.3, 11.7, 0.7, "Key Takeaways", 36, WHITE, True)

takeaways = [
    "Tracing is the foundation — every feature (scores, evals, cost) attaches to traces",
    "Manage prompts like code: version, label, deploy independently from your application",
    "Datasets + Experiments give you repeatable benchmarks for regression testing",
    "Scores quantify quality; LLM-as-a-Judge scales evaluation to thousands of traces/day",
    "Cost tracking turns opaque LLM spend into actionable per-feature, per-user intelligence",
    "Langfuse is open-source and self-hostable — full control over your observability data",
]

for i, t in enumerate(takeaways):
    y = 1.3 + i * 0.95
    add_card(slide, 0.8, y, 11.7, 0.8)
    add_text_box(slide, 1.1, y + 0.1, 0.5, 0.5, str(i + 1), 22, ACCENT_LIGHT, True, PP_ALIGN.CENTER)
    add_text_box(slide, 1.7, y + 0.1, 10.5, 0.6, t, 17, WHITE)

# ==========================================================================
# SLIDE 14 — References
# ==========================================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_text_box(slide, 0.8, 0.5, 11.7, 0.7, "References & Next Steps", 36, WHITE, True)

refs = [
    ("Langfuse Docs", "langfuse.com/docs"),
    ("Langfuse Self-Hosting", "langfuse.com/self-hosting"),
    ("Langfuse Python SDK v4", "langfuse.com/docs/observability/sdk/overview"),
    ("Ollama Model Library", "ollama.com/library"),
    ("Langfuse GitHub", "github.com/langfuse/langfuse"),
    ("Agentic Labs (14 patterns x 4 frameworks)", "docs/labs-guide.md  |  synthetic_data/"),
]

for i, (name, url) in enumerate(refs):
    y = 1.5 + i * 0.8
    add_text_box(slide, 1.5, y, 4, 0.4, name, 20, ACCENT_LIGHT, True)
    add_text_box(slide, 5.5, y, 7, 0.4, url, 18, GRAY)

add_text_box(slide, 0.8, 6.2, 11.7, 0.5, "Happy tracing!", 28, GREEN, False, PP_ALIGN.CENTER)

# ==========================================================================
# Save
# ==========================================================================
ROOT = Path(__file__).resolve().parent.parent
out_path = str(ROOT / "langfuse-hello-world-workshop.pptx")
prs.save(out_path)
print(f"Presentation saved to: {out_path}")
