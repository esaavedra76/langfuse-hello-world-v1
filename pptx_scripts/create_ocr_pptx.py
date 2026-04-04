#!/usr/bin/env python3
"""Generate the OCR / Multimodal Document Processing presentation."""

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
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 1, 1.0, 11.3, 1, "OCR & Multimodal Document Processing", 42, W, True, PP_ALIGN.CENTER)
tb(s, 1, 2.3, 11.3, 0.8, "Vision-Based Extraction with Agentic Architectures", 26, OR, False, PP_ALIGN.CENTER)
tb(s, 1, 3.5, 11.3, 0.5, "Labs 01-04  |  5 document types  |  3 quality levels  |  Langfuse observability", 18, G, False, PP_ALIGN.CENTER)
cd(s, 3, 4.5, 7.3, 0.5, RGBColor(0x35, 0x2A, 0x1A))
tb(s, 3, 4.53, 7.3, 0.4, "No separate OCR step — multimodal models read images directly", 14, OR, False, PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 2 — Why Multimodal OCR?
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Why Multimodal OCR?", 36, OR, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Send document images directly to vision models — no separate OCR pipeline needed", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 2.5, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Traditional OCR Pipeline", 20, RD, True)
bl(s, 0.7, 1.8, 5.6, 2.0, [
    "  1. Scan/photograph document",
    "  2. Pre-process image (deskew, denoise, binarize)",
    "  3. Run OCR engine (Tesseract, etc.)",
    "  4. Post-process text (fix errors, structure)",
    "  5. Send clean text to LLM for understanding",
    "  Multiple tools, multiple failure points",
], 13, G)

cd(s, 6.7, 1.3, 6.0, 2.5, RGBColor(0x1A, 0x30, 0x20))
tb(s, 6.9, 1.35, 5.6, 0.35, "Multimodal Approach (This Project)", 20, GR, True)
bl(s, 6.9, 1.8, 5.6, 2.0, [
    "  1. Send document image directly to vision model",
    "  2. Model reads text AND understands layout/context",
    "  3. Extract structured data in one inference call",
    "  No OCR engine, no pre-processing, no post-processing",
    "  Works with: Gemma 4, GPT-4o, Gemini, etc.",
    "  Single model handles reading + understanding",
], 13, G)

cd(s, 0.5, 4.0, 12.3, 0.5, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.7, 4.03, 12, 0.4,
   "Key insight: Modern vision models eliminate the entire OCR pre-processing pipeline — send the image, get structured output",
   14, YE)

# Document types and quality levels
cd(s, 0.5, 4.7, 5.8, 2.5, CARD)
tb(s, 0.7, 4.75, 5.4, 0.35, "5 Document Types", 18, BL, True)
docs = [("Invoice", "Vendor, amounts, line items"), ("Receipt", "Date, total, payment method"),
        ("Letter", "Sender, recipient, body text"), ("Form", "Fields, checkboxes, signatures"),
        ("Report", "Title, sections, data tables")]
for i, (doc, fields) in enumerate(docs):
    y = 5.15 + i * 0.35
    tb(s, 0.9, y, 1.5, 0.3, doc, 13, BL, True)
    tb(s, 2.5, y, 3.5, 0.3, fields, 12, G)

cd(s, 6.5, 4.7, 6.3, 2.5, CARD)
tb(s, 6.7, 4.75, 5.9, 0.35, "3 Quality Levels", 18, PU, True)
levels = [
    ("Clean", "Perfect digital rendering, no artifacts", GR),
    ("Scanned", "Noise, slight rotation, blur — like a scanner", YE),
    ("Dirty", "Heavy noise, rotation, lighting, dirt spots, aging", RD),
]
for i, (level, desc, color) in enumerate(levels):
    y = 5.2 + i * 0.55
    cd(s, 6.7, y, 5.9, 0.45, RGBColor(0x20, 0x20, 0x35))
    tb(s, 6.9, y + 0.02, 1.2, 0.3, level, 14, color, True)
    tb(s, 8.2, y + 0.02, 4.2, 0.3, desc, 12, G)

# ══════════════════════════════════════════════════════════════════════════
section_divider("OCR × Architecture Patterns", "Labs 01-04 apply agentic patterns to document processing", OR)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — OCR Labs Overview
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "OCR Labs: 4 Patterns × 3 Frameworks", 36, OR, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Each architecture pattern applied to document processing with vision models", 18, ALIGHT)

# Header
cd(s, 0.5, 1.2, 12.3, 0.45, ACCENT)
tb(s, 0.6, 1.22, 0.5, 0.4, "#", 13, W, True)
tb(s, 1.1, 1.22, 2.5, 0.4, "Pattern + OCR Use Case", 13, W, True)
tb(s, 3.8, 1.22, 4.0, 0.4, "What It Does", 13, W, True)
tb(s, 7.9, 1.22, 4.5, 0.4, "Key Scores", 13, W, True)

labs = [
    ("01", "Pipeline → Document Processing",
     "Extract fields → classify doc type → generate record",
     "field-extraction-accuracy (NUM), doc-type-correct (BOOL)"),
    ("02", "Router → Document Routing",
     "Classify document type → route to specialist handler",
     "routing-accuracy (BOOLEAN)"),
    ("03", "Parallel → Multi-Analysis",
     "Entity extraction ‖ field extraction ‖ anomaly detection",
     "analysis-completeness (NUMERIC)"),
    ("04", "Eval-Opt → Extraction Refinement",
     "Extract → evaluate quality → re-extract if needed → iterate",
     "iteration-N-quality, final-quality (NUMERIC)"),
]

for i, (num, pattern, desc, scores) in enumerate(labs):
    y = 1.75 + i * 1.2
    bgc = CARD if i % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
    cd(s, 0.5, y, 12.3, 1.1, bgc)
    color = [GR, BL, PU, YE][i]
    tb(s, 0.6, y + 0.05, 0.5, 0.35, num, 16, color, True)
    tb(s, 1.1, y + 0.05, 2.5, 0.35, pattern, 13, color, True)
    tb(s, 3.8, y + 0.05, 4.0, 0.9, desc, 12, W)
    tb(s, 7.9, y + 0.05, 4.5, 0.9, scores, 11, GR)

cd(s, 0.5, 6.6, 12.3, 0.5, RGBColor(0x20, 0x30, 0x20))
tb(s, 0.7, 6.63, 12, 0.4,
   "All OCR scripts tagged with 'ocr' in Langfuse — filter by tag to see only OCR traces",
   14, GR)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Image Handling
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Sending Images to Multimodal Models", 36, OR, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "How to format image content for different providers", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 3.0, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "OpenAI-Compatible Format", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.3, [
    "# Works with: GPT-4o, Gemini, Ollama",
    "message = {",
    "    'role': 'user',",
    "    'content': [",
    "        {'type': 'text',",
    "         'text': 'Extract all fields...'},",
    "        {'type': 'image_url',",
    "         'image_url': {",
    "             'url': f'data:image/jpeg;base64,",
    "                      {base64_string}'",
    "         }},",
    "    ],",
    "}",
])

cd(s, 6.7, 1.3, 6.0, 3.0, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Langfuse Media Preview", 18, GR, True)
bl(s, 6.9, 1.8, 5.6, 2.3, [
    "  Langfuse shows image preview only for",
    "  OpenAI image_url format:",
    '  {"type": "image_url", "image_url": {"url": ...}}',
    "",
    "  Ollama's native format:",
    '  {"images": [base64]} — NOT previewed',
    "",
    "  Solution: Always use OpenAI format",
    "  for Langfuse logging, even with Ollama",
    "  (convert in _make_image_content helper)",
], 13, G)

# Provider comparison
cd(s, 0.5, 4.5, 12.3, 2.7, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.7, 4.55, 12, 0.35, "Provider-Specific Image Handling", 18, BL, True)

providers = [
    ("Ollama", "Use OpenAI-compat endpoint (/v1/chat)", "OllamaProvider does NOT support multimodal natively", RD),
    ("Gemini", "Use Gemini API with inlineData format", "GCP-specific API, not OpenAI-compatible", YE),
    ("GPT-4o", "Native OpenAI image_url format", "Standard format, works everywhere", GR),
    ("Azure", "Same as OpenAI with Azure endpoint", "Add api-version parameter", BL),
]
for i, (provider, approach, note, color) in enumerate(providers):
    y = 5.0 + i * 0.5
    tb(s, 0.9, y, 1.5, 0.3, provider, 13, color, True)
    tb(s, 2.5, y, 4.5, 0.3, approach, 12, G)
    tb(s, 7.2, y, 5.3, 0.3, note, 11, RGBColor(0x80, 0x80, 0x95))

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Langfuse Observability for OCR
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Langfuse Observability for OCR", 36, GR, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "What to look for in traces when debugging document processing pipelines", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 2.5, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "OCR-Specific Trace Features", 18, YE, True)
bl(s, 0.7, 1.8, 5.6, 2.0, [
    "  Image preview in generation input (OpenAI format)",
    "  Extraction accuracy scores per field",
    "  Document type classification scores (BOOLEAN)",
    "  Quality progression for eval-opt loops",
    "  Tagged with 'ocr' for easy filtering",
    "  Metadata: doc_type, quality_level, variant",
], 13, G)

cd(s, 6.7, 1.3, 6.0, 2.5, RGBColor(0x1A, 0x30, 0x20))
tb(s, 6.9, 1.35, 5.6, 0.35, "What to Debug", 18, RD, True)
bl(s, 6.9, 1.8, 5.6, 2.0, [
    "  Fields missing from extraction → check prompt specificity",
    "  Wrong doc type classification → check classifier prompt",
    "  Low extraction quality on 'dirty' images → expected,",
    "    compare clean vs dirty scores to calibrate thresholds",
    "  Image not visible in Langfuse → wrong format (use OpenAI)",
    "  High token usage → large images consume many tokens",
], 13, G)

# UI walkthrough
cd(s, 0.5, 4.0, 12.3, 3.2, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.7, 4.05, 12, 0.35, "Langfuse UI: How to Filter and Inspect OCR Traces", 18, GR, True)

steps = [
    ("1", "Filter by OCR tag", "Tracing → Tags dropdown → select 'ocr' → see only OCR traces"),
    ("2", "Check image preview", "Click trace → click generation → Input tab → image thumbnail visible"),
    ("3", "Compare quality levels", "Filter: ocr + tag 'clean' vs ocr + tag 'dirty' → compare scores"),
    ("4", "Score distribution", "Dashboard → filter by 'ocr' tag → score charts show field accuracy trends"),
    ("5", "Debug extraction", "Click generation → Output tab → verify extracted fields match the image"),
    ("6", "Cost per document", "Dashboard → filter by 'ocr' → cost chart shows per-document token spend"),
]
for i, (num, feature, how) in enumerate(steps):
    y = 4.5 + i * 0.42
    tb(s, 0.9, y, 0.3, 0.3, num, 13, GR, True)
    tb(s, 1.3, y, 2.5, 0.3, feature, 12, YE, True)
    tb(s, 4.0, y, 8.5, 0.3, how, 11, G)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Synthetic Data Generation
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Generating Test Documents", 36, OR, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "30 synthetic documents: 5 types × 3 quality levels × 2 variants", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 3.0, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Generation Commands", 18, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.3, [
    "# Generate all 30 images",
    "python synthetic_data/generate_images.py",
    "",
    "# Filter by document type",
    "python synthetic_data/generate_images.py \\",
    "    --type invoice",
    "",
    "# Filter by quality level",
    "python synthetic_data/generate_images.py \\",
    "    --variant dirty",
    "",
    "# Custom seed for varied degradation",
    "python synthetic_data/generate_images.py \\",
    "    --seed 99",
])

cd(s, 6.7, 1.3, 6.0, 3.0, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Degradation Effects", 18, PU, True)

effects = [
    ("Noise", "Scanner artifacts (Gaussian)", "scanned, dirty"),
    ("Rotation", "Misaligned scanning (±5°)", "scanned, dirty"),
    ("Blur", "Out-of-focus capture", "scanned, dirty"),
    ("Lighting", "Uneven brightness", "dirty"),
    ("Dirt", "Dark spots and smudges", "dirty"),
    ("Paper aging", "Yellowed/sepia paper", "dirty"),
]
for i, (effect, desc, used_in) in enumerate(effects):
    y = 1.8 + i * 0.4
    tb(s, 6.9, y, 1.5, 0.3, effect, 12, PU, True)
    tb(s, 8.5, y, 2.5, 0.3, desc, 11, G)
    tb(s, 11.1, y, 1.5, 0.3, used_in, 10, RGBColor(0x80, 0x80, 0x95))

# Running OCR labs
cd(s, 0.5, 4.5, 12.3, 2.5, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.7, 4.55, 12, 0.35, "Running OCR Labs", 18, GR, True)
code_block(s, 0.7, 5.0, 5.6, 1.8, [
    "# OCR variants for each lab (Lab 01 example)",
    "python labs/lab01_pipeline_chain/",
    "    pydantic_ai_pipeline_ocr.py",
    "python labs/lab01_pipeline_chain/",
    "    langgraph_pipeline_ocr.py",
    "python labs/lab01_pipeline_chain/",
    "    smolagents_pipeline_ocr.py",
    "",
    "# Barebone OCR variants also available",
    "    *_ocr_barebone.py",
], 10)
bl(s, 6.7, 5.0, 5.6, 1.8, [
    "  24 OCR scripts total:",
    "  Labs 01-04 × 3 frameworks × 2 variants",
    "  (standard + barebone)",
    "",
    "  All tagged with 'ocr' in Langfuse",
    "  Filter: Tags → 'ocr' to see only OCR traces",
    "",
    "  Images from: synthetic_data/images/",
], 13, G)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Key Takeaways
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Key Takeaways", 36, W, True)

takeaways = [
    ("Vision models replace OCR pipelines", "Send images directly — no pre-processing, no OCR engine, no post-processing", OR),
    ("Use OpenAI image_url format", "Required for Langfuse image preview — convert other formats in your code", GR),
    ("Score extraction accuracy per field", "field-extraction-accuracy lets you track quality per document type over time", BL),
    ("Compare clean vs dirty quality", "Expected: clean > scanned > dirty — calibrate thresholds accordingly", PU),
    ("Tag with 'ocr' for filtering", "All OCR traces tagged — filter in Langfuse to see only document processing", YE),
    ("24 runnable OCR scripts", "Labs 01-04 × 3 frameworks × 2 variants — run, compare, learn", TL),
]
for i, (title, desc, color) in enumerate(takeaways):
    y = 1.0 + i * 1.0
    cd(s, 0.8, y, 11.7, 0.85)
    tb(s, 1.1, y + 0.05, 0.5, 0.4, str(i + 1), 22, color, True, PP_ALIGN.CENTER)
    tb(s, 1.7, y + 0.05, 3.8, 0.4, title, 18, color, True)
    tb(s, 5.7, y + 0.08, 6.8, 0.8, desc, 15, W)

# ══════════════════════════════════════════════════════════════════════════
out = str(ROOT / "langfuse-ocr-multimodal.pptx")
prs.save(out)
print(f"Presentation saved to: {out}")
