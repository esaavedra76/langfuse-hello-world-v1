#!/usr/bin/env python3
"""Generate the Google ADK Guide presentation — deep dive with learning journey."""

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
tb(s, 1, 1.2, 11.3, 1, "Google ADK — Complete Guide", 44, W, True, PP_ALIGN.CENTER)
tb(s, 1, 2.4, 11.3, 0.8, "From LlmAgent to Production Event-Loop Agent", 28, TL, False, PP_ALIGN.CENTER)
tb(s, 1, 3.5, 11.3, 0.5, "Production-grade  |  LlmAgent + LiteLlm  |  InMemoryRunner  |  OTEL passthrough", 18, G, False, PP_ALIGN.CENTER)
cd(s, 3.5, 4.8, 6.3, 0.5, RGBColor(0x1A, 0x30, 0x25))
tb(s, 3.5, 4.83, 6.3, 0.4, "Quick-start  |  Tools  |  Runner  |  Multimodal  |  Pitfalls  |  Debugging", 14, TL, False, PP_ALIGN.CENTER)

# SLIDE — Learning Journey Diagram (fallback to a list-style overview since we may not yet have SVGs)
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.5, "Google ADK — Learning Journey & Top Pitfalls", 32, TL, True)
tb(s, 0.8, 0.85, 11.7, 0.4, "What you'll learn, in order", 16, ALIGHT)

journey = [
    ("1", "Install & configure", "pip install google-adk>=1.31 — LiteLlm for multi-provider", TL),
    ("2", "First agent", "LlmAgent(name, model, instruction, tools) — plain functions as tools", GR),
    ("3", "Run via Runner", "InMemoryRunner + run_async — wrap in asyncio.run() for sync code", BL),
    ("4", "Langfuse tracing", "@observe(as_type='agent') wraps the call — OTEL passes generations through", PU),
    ("5", "Multimodal", "types.Content + Part + Blob(data=bytes, mime_type='image/jpeg')", OR),
    ("6", "Production", "Switch LiteLlm model prefix: ollama_chat/ → gemini/ → azure/ → bedrock/", YE),
]
for i, (num, title, desc, color) in enumerate(journey):
    y = 1.35 + i * 0.9
    cd(s, 0.8, y, 11.7, 0.8, CARD)
    tb(s, 1.1, y + 0.05, 0.5, 0.4, num, 22, color, True, PP_ALIGN.CENTER)
    tb(s, 1.7, y + 0.05, 3.5, 0.4, title, 18, color, True)
    tb(s, 5.4, y + 0.05, 7.1, 0.7, desc, 14, W)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Quick-Start", "Your first ADK agent in 5 minutes", TL)

s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Quick-Start: Minimal Agent", 36, TL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "One function + LlmAgent + InMemoryRunner = working agent", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 3.2, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Step 1: Define Tool + Agent", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.5, [
    "from google.adk.agents import LlmAgent",
    "from google.adk.models.lite_llm import LiteLlm",
    "",
    "def calculate(expression: str) -> str:",
    '    """Evaluate a math expression.',
    "    Args:",
    "        expression: Math expression.",
    '    """',
    "    return str(eval(expression))",
    "",
    "model = LiteLlm(",
    "    model='ollama_chat/gemma4:e2b',",
    "    api_base='http://localhost:11434')",
    "agent = LlmAgent(name='calc',",
    "    model=model, tools=[calculate],",
    "    instruction='Use calculate for math.')",
])

cd(s, 6.7, 1.3, 6.0, 3.2, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Step 2: Run via InMemoryRunner", 18, GR, True)
code_block(s, 6.9, 1.8, 5.6, 2.5, [
    "import asyncio",
    "from google.adk.runners import InMemoryRunner",
    "from google.genai import types",
    "",
    "runner = InMemoryRunner(agent=agent, app_name='x')",
    "async def go():",
    "    s = await runner.session_service.create_session(",
    "        app_name='x', user_id='u1')",
    "    msg = types.Content(role='user',",
    "        parts=[types.Part(text='42 * 17?')])",
    "    async for ev in runner.run_async(",
    "        user_id='u1', session_id=s.id,",
    "        new_message=msg):",
    "        if ev.is_final_response():",
    "            print(ev.content.parts[0].text)",
    "asyncio.run(go())",
])

# Critical rule
cd(s, 0.5, 4.7, 12.3, 0.6, RGBColor(0x30, 0x15, 0x15))
tb(s, 0.7, 4.73, 12, 0.5,
   "CRITICAL: ADK has no run_sync. InMemoryRunner.run_async() returns an AsyncIterator[Event] — wrap in asyncio.run().",
   14, RD)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Tools in ADK", "Plain Python functions — no decorator, but docstrings still matter", TL)

s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Tools — Anatomy & Rules", 36, TL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Docstring structure, type hints, and return contract", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 3.5, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Correct Tool Anatomy", 18, GR, True)
code_block(s, 0.7, 1.8, 5.6, 2.8, [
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
    "",
    "agent = LlmAgent(..., tools=[search_facts])",
])

cd(s, 6.7, 1.3, 6.0, 3.5, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "5 Mandatory Rules", 18, RD, True)

rules = [
    ("1", "No @tool decorator", "ADK takes naked functions — don't copy @tool from smolagents", RD),
    ("2", "Args: section required", "ADK reads it to extract parameter descriptions", OR),
    ("3", "Type-hint every param", "str, int, float, bool, list → JSON schema", YE),
    ("4", "Return a string", "Agent treats return as observation text", BL),
    ("5", "Descriptive first line", "Agent uses it to decide when to call the tool", PU),
]
for i, (num, title, desc, color) in enumerate(rules):
    y = 1.85 + i * 0.5
    cd(s, 6.9, y, 5.4, 0.4, RGBColor(0x20, 0x20, 0x35))
    tb(s, 7.1, y + 0.02, 0.3, 0.3, num, 14, color, True)
    tb(s, 7.5, y + 0.02, 2.3, 0.3, title, 12, color, True)
    tb(s, 9.9, y + 0.02, 2.3, 0.3, desc, 10, G)

# Bad vs Good
cd(s, 0.5, 5.0, 6.0, 2.2, RGBColor(0x30, 0x15, 0x15))
tb(s, 0.7, 5.05, 5.6, 0.35, "BAD: Copied @tool from smolagents", 16, RD, True)
code_block(s, 0.7, 5.45, 5.6, 1.5, [
    "@tool  # ← wrong framework!",
    "def calc(expression: str) -> str:",
    '    """Eval math. Args: expression: expr."""',
    "    return str(eval(expression))",
    "",
    "# ADK can't introspect the wrapper →",
    "# silently becomes a text-only agent",
], 10)

cd(s, 6.7, 5.0, 6.0, 2.2, RGBColor(0x1A, 0x30, 0x20))
tb(s, 6.9, 5.05, 5.6, 0.35, "GOOD: Plain function", 16, GR, True)
code_block(s, 6.9, 5.45, 5.6, 1.5, [
    "def calc(expression: str) -> str:",
    '    """Evaluate a math expression.',
    "    Args:",
    "        expression: Math expression to eval.",
    '    """',
    "    return str(eval(expression))",
], 10)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Runner & Langfuse", "Event iteration, sync wrapping, and OTEL passthrough", GR)

s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Running ADK & Tracing to Langfuse", 36, TL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Wrap the event generator, wrap the call with @observe", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 2.8, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Sync Wrapper Pattern", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.1, [
    "def run_adk_agent_sync(agent, text, *, app_name):",
    "    runner = InMemoryRunner(agent=agent,",
    "        app_name=app_name)",
    "    async def _run():",
    "        session = await runner.session_service",
    "            .create_session(app_name=app_name,",
    "                user_id='lab-user')",
    "        msg = types.Content(role='user',",
    "            parts=[types.Part(text=text)])",
    "        out = ''",
    "        async for ev in runner.run_async(...,",
    "            new_message=msg):",
    "            if ev.is_final_response():",
    "                out = ''.join(p.text for p in",
    "                    ev.content.parts if p.text)",
    "        return out",
    "    return asyncio.run(_run())",
])

cd(s, 6.7, 1.3, 6.0, 2.8, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Langfuse Integration", 18, GR, True)
code_block(s, 6.9, 1.8, 5.6, 2.1, [
    "from langfuse import get_client, observe",
    "langfuse = get_client()",
    "",
    "@observe(name='adk-agent', as_type='agent')",
    "def answer_query(query: str) -> str:",
    "    langfuse.update_current_span(",
    "        input=query,",
    "        metadata={'framework': 'google-adk'})",
    "    result = run_adk_agent_sync(agent, query,",
    "        app_name='my-app')",
    "    langfuse.update_current_span(output=result)",
    "    return result",
])

cd(s, 0.5, 4.3, 12.3, 0.5, RGBColor(0x1A, 0x30, 0x20))
tb(s, 0.7, 4.33, 12, 0.4,
   "ADK uses OTEL passthrough: @observe wraps the outer span; LiteLLM's generations arrive as child spans automatically",
   14, GR)

# Multimodal
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Multimodal — Images via Content + Part + Blob", 36, TL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Pair text with inline image bytes for OCR / vision tasks", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 3.5, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Build Multimodal Content", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.8, [
    "from google.genai import types",
    "",
    "def adk_image_content(prompt_text, img_bytes,",
    "                      mime_type='image/jpeg'):",
    "    return types.Content(",
    "        role='user',",
    "        parts=[",
    "            types.Part(text=prompt_text),",
    "            types.Part(",
    "                inline_data=types.Blob(",
    "                    data=img_bytes,",
    "                    mime_type=mime_type)),",
    "        ])",
    "",
    "# Use in runner.run_async(new_message=content)",
])

cd(s, 6.7, 1.3, 6.0, 3.5, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Common Mistakes", 18, RD, True)
mm_mistakes = [
    ("OpenAI-style image_url payload", "Silently drops to text-only call", RD),
    ("Loading image as text string", "base64 str in Part(text=...) → garbage", OR),
    ("Wrong mime_type", "model rejects image — use jpeg/png/webp", YE),
    ("Too-large image", "model truncates or errors — downscale first", BL),
]
for i, (problem, fix, color) in enumerate(mm_mistakes):
    y = 1.85 + i * 0.7
    cd(s, 6.9, y, 5.4, 0.6, RGBColor(0x20, 0x20, 0x35))
    tb(s, 7.1, y + 0.05, 5.1, 0.3, problem, 13, color, True)
    tb(s, 7.1, y + 0.3, 5.1, 0.3, fix, 11, G)

# ══════════════════════════════════════════════════════════════════════════
section_divider("Common Pitfalls & Debugging", "The mistakes everyone makes — and how to fix them", RD)

s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Common Pitfalls & Fixes", 36, RD, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Six mistakes everyone makes with Google ADK", 18, ALIGHT)

pitfalls = [
    ("Calling run_sync", "ADK has no run_sync — AttributeError", "Use asyncio.run() wrapper or run_adk_agent_sync helper", RD),
    ("Missing LiteLlm prefix", "LiteLLM defaults to OpenAI → auth error", "Always prefix: ollama_chat/, gemini/, azure/, bedrock/", OR),
    ("Using @tool decorator", "ADK can't introspect wrapper → no tool calls", "Use plain Python functions — no decorator needed", YE),
    ("Multimodal as OpenAI JSON", "Text-only call, image silently ignored", "Build types.Content with Part(text=) + Part(inline_data=Blob)", BL),
    ("Missing Args: in docstring", "Tool parameters have no descriptions", "Google-style docstring with Args: section required", PU),
    ("Session not created first", "Runner raises SessionNotFound", "await runner.session_service.create_session(...) before run_async", TL),
]
for i, (problem, symptom, fix, color) in enumerate(pitfalls):
    y = 1.3 + i * 0.95
    cd(s, 0.5, y, 12.3, 0.85, CARD)
    tb(s, 0.7, y + 0.02, 0.4, 0.35, str(i + 1), 18, color, True)
    tb(s, 1.2, y + 0.02, 3.8, 0.35, problem, 14, color, True)
    tb(s, 1.2, y + 0.42, 3.8, 0.3, symptom, 11, G)
    tb(s, 5.2, y + 0.02, 7.3, 0.35, "Fix: " + fix, 13, GR)

# Comparison slide
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "ADK vs. Pydantic AI vs. LangGraph vs. smolagents", 32, TL, True)
tb(s, 0.8, 0.85, 11.7, 0.4, "How they differ on five axes", 16, ALIGHT)

table_rows = [
    ("Axis", "Pydantic AI", "LangGraph", "smolagents", "Google ADK"),
    ("Tool API", "@agent.tool_plain", "dispatch + parse", "@tool", "plain function"),
    ("Sync runner", "run_sync()", "asyncio.run()", "agent.run()", "asyncio.run() wrapper"),
    ("Multi-provider", "per-model class", "per-model class", "per-model class", "LiteLlm prefix"),
    ("Langfuse", "OTEL-native", "@observe per node", "OTEL-native", "@observe + OTEL passthrough"),
    ("Multimodal", "image_url or blob", "image_url or blob", "image_url", "Content + Part + Blob"),
    ("Best for", "Structured output", "Stateful graphs", "Minimal ReAct", "Production Gemini apps"),
]
col_widths = [1.8, 2.5, 2.6, 2.4, 3.0]
col_x = [0.5]
for w in col_widths[:-1]:
    col_x.append(col_x[-1] + w)

for row_idx, row in enumerate(table_rows):
    y = 1.4 + row_idx * 0.55
    is_header = row_idx == 0
    is_adk = True  # highlight the last column
    for col_idx, cell in enumerate(row):
        x = col_x[col_idx]
        w = col_widths[col_idx]
        color = ACCENT if is_header else (CARD if col_idx < 4 else RGBColor(0x1A, 0x30, 0x25))
        cd(s, x, y, w - 0.05, 0.5, color)
        text_color = W if is_header else (TL if col_idx == 4 else G)
        tb(s, x + 0.1, y + 0.08, w - 0.2, 0.35, cell, 11, text_color, is_header)

# Key Takeaways
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Key Takeaways", 36, W, True)
takeaways = [
    ("LlmAgent + LiteLlm + Runner", "Three imports, one event loop — production-grade from day one", TL),
    ("Tools = plain functions", "No decorator; just a Google-style docstring with an Args: section", RD),
    ("Runner is async-only", "Wrap run_async() in asyncio.run() — no synchronous counterpart exists", GR),
    ("LiteLlm routes by prefix", "ollama_chat/, gemini/, azure/, bedrock/ — switch providers via one env var", BL),
    ("Langfuse via @observe", "Wrap the outer call; LiteLLM generations pass through via OTEL automatically", OR),
    ("Multimodal = Content+Part+Blob", "types.Part(inline_data=types.Blob(data=bytes, mime_type=...)) — not image_url", YE),
]
for i, (title, desc, color) in enumerate(takeaways):
    y = 1.0 + i * 1.0
    cd(s, 0.8, y, 11.7, 0.85)
    tb(s, 1.1, y + 0.05, 0.5, 0.4, str(i + 1), 22, color, True, PP_ALIGN.CENTER)
    tb(s, 1.7, y + 0.05, 4.3, 0.4, title, 18, color, True)
    tb(s, 6.2, y + 0.05, 6.3, 0.7, desc, 14, W)

# References
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.3, 11.7, 0.6, "References", 36, W, True)
refs = [
    ("Full Guide", "docs/guide-adk.md", "Complete reference with all code examples", TL),
    ("Google ADK Docs", "google.github.io/adk-docs", "Official documentation & samples", GR),
    ("Labs", "labs/lab01-14/adk_*.py", "14 patterns × standard + barebone + OCR variants", YE),
    ("Implementation Notes", "docs/implementation-notes.md", "run_async wrapper, LiteLlm prefix, Content/Blob rules", OR),
    ("Cross-framework Comparison", "docs/agentic-framework-comparison.md", "ADK vs. Pydantic AI vs. LangGraph vs. smolagents", BL),
]
for i, (name, path, desc, color) in enumerate(refs):
    y = 1.2 + i * 0.95
    cd(s, 0.8, y, 11.7, 0.8, CARD)
    tb(s, 1.1, y + 0.1, 3.2, 0.3, name, 16, color, True)
    tb(s, 4.5, y + 0.1, 3.8, 0.3, path, 12, GR)
    tb(s, 8.5, y + 0.1, 4.0, 0.3, desc, 12, G)

out = str(ROOT / "langfuse-guide-adk.pptx")
prs.save(out)
print(f"Presentation saved to: {out}")
