#!/usr/bin/env python3
"""Generate the n8n + Langfuse Guide presentation — visual AI workflows with observability."""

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
N8N = RGBColor(0xEA, 0x45, 0x5D)  # n8n brand color (coral/red)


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


# ======================================================================
# SLIDE 1 — Title
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 1, 1.0, 11.3, 1, "n8n + Langfuse — Complete Guide", 44, W, True, PP_ALIGN.CENTER)
tb(s, 1, 2.2, 11.3, 0.8, "Visual AI Workflows with Full Observability", 28, N8N, False, PP_ALIGN.CENTER)
tb(s, 1, 3.3, 11.3, 0.5, "No-code AI agents  |  Ollama local LLMs  |  Langfuse tracing & scoring", 18, G, False, PP_ALIGN.CENTER)

cd(s, 3.5, 4.6, 6.3, 0.5, RGBColor(0x1E, 0x30, 0x50))
tb(s, 3.5, 4.63, 6.3, 0.4, "Setup  |  Integration  |  14 Lab Patterns  |  Pitfalls  |  Advanced", 14, BL, False, PP_ALIGN.CENTER)

# ======================================================================
# SLIDE 2 — What is n8n?
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "What is n8n?", 36, N8N, True)
tb(s, 0.8, 0.7, 11.7, 0.3, "Visual workflow automation platform with built-in AI agent capabilities", 16, ALIGHT)

cd(s, 0.5, 1.2, 4.0, 2.8, CARD)
tb(s, 0.7, 1.25, 3.6, 0.35, "Visual Builder", 18, BL, True)
bl(s, 0.7, 1.7, 3.6, 2.1, [
    "  Drag-and-drop node editor",
    "  Connect nodes with wires",
    "  Visual execution tracing",
    "  Real-time debugging",
    "  No code required for basic flows",
    "  JavaScript for custom logic",
], 12, G)

cd(s, 4.7, 1.2, 4.0, 2.8, CARD)
tb(s, 4.9, 1.25, 3.6, 0.35, "70+ AI Nodes", 18, GR, True)
bl(s, 4.9, 1.7, 3.6, 2.1, [
    "  AI Agents (Tools, ReAct, Plan)",
    "  LLM Chains (Basic, Q&A, Summary)",
    "  Vector Stores (Pinecone, Qdrant)",
    "  Memory (Buffer, PostgreSQL, Redis)",
    "  Tools (Code, MCP, Workflow Call)",
    "  Built on LangChain under the hood",
], 12, G)

cd(s, 8.9, 1.2, 3.9, 2.8, CARD)
tb(s, 9.1, 1.25, 3.5, 0.35, "Self-Hosted", 18, OR, True)
bl(s, 9.1, 1.7, 3.5, 2.1, [
    "  Docker deployment",
    "  PostgreSQL backend",
    "  Community nodes ecosystem",
    "  Webhook triggers",
    "  Credential encryption",
    "  100% local — no cloud needed",
], 12, G)

cd(s, 0.5, 4.2, 12.3, 3.0, CARD)
tb(s, 0.7, 4.25, 12, 0.35, "Architecture in This Project", 18, YE, True)
bl(s, 0.7, 4.7, 5.5, 2.3, [
    "  n8n (port 5678) — Workflow editor + execution",
    "  Ollama (port 11434) — Local LLM inference",
    "  Langfuse (port 3000) — Observability dashboard",
    "  PostgreSQL — Shared database (separate DBs)",
    "  All on Docker network — zero external dependencies",
], 13, G)
code_block(s, 6.5, 4.7, 6.0, 2.3, [
    "# Start everything",
    "docker compose up -d",
    "",
    "# Access points:",
    "# n8n Editor:   http://localhost:5678",
    "# Langfuse UI:  http://localhost:3000",
    "# Ollama API:   http://localhost:11434",
    "",
    "# Pull a model",
    "docker exec -it ollama ollama pull gemma4:e2b",
])

# ======================================================================
section_divider("Setup & Configuration", "From docker compose up to first workflow", BL)

# ======================================================================
# SLIDE — Docker Setup
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Docker Compose Setup", 36, BL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "n8n added to existing Langfuse + Ollama stack", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 5.5, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "docker-compose.yml (n8n service)", 16, YE, True)
code_block(s, 0.7, 1.8, 5.6, 4.8, [
    "n8n:",
    "  image: docker.n8n.io/n8nio/n8n:latest",
    "  container_name: n8n",
    "  restart: always",
    "  ports:",
    '    - "5678:5678"',
    "  environment:",
    "    - N8N_HOST=localhost",
    "    - N8N_PORT=5678",
    "    - N8N_SECURE_COOKIE=false",
    "    # PostgreSQL backend",
    "    - DB_TYPE=postgresdb",
    "    - DB_POSTGRESDB_HOST=postgres",
    "    - DB_POSTGRESDB_DATABASE=n8n",
    "    # Community nodes + external packages",
    "    - N8N_COMMUNITY_PACKAGES_ENABLED=true",
    "    - NODE_FUNCTION_ALLOW_EXTERNAL=*",
    "  volumes:",
    "    - n8n_data:/home/node/.n8n",
    "  depends_on:",
    "    postgres:",
    "      condition: service_healthy",
])

cd(s, 6.7, 1.3, 6.0, 2.5, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Key Environment Variables", 16, GR, True)
bl(s, 6.9, 1.8, 5.6, 2.0, [
    "  N8N_HOST — Hostname (localhost)",
    "  N8N_PORT — Editor port (5678)",
    "  DB_TYPE — postgresdb for production",
    "  DB_POSTGRESDB_DATABASE — n8n (separate DB)",
    "  N8N_COMMUNITY_PACKAGES_ENABLED — true",
    "  NODE_FUNCTION_ALLOW_EXTERNAL — * (all npm)",
    "  NODE_FUNCTION_ALLOW_BUILTIN — * (all Node.js)",
    "  N8N_SECURE_COOKIE — false (local dev)",
], 12, G)

cd(s, 6.7, 4.0, 6.0, 2.8, CARD)
tb(s, 6.9, 4.05, 5.6, 0.35, "Database Initialization", 16, OR, True)
bl(s, 6.9, 4.5, 5.6, 1.0, [
    "  init-n8n-db.sh creates the 'n8n' database",
    "  Mounted in postgres via docker-entrypoint-initdb.d",
    "  Runs automatically on first startup",
], 12, G)
code_block(s, 6.9, 5.5, 5.6, 1.1, [
    "# init-n8n-db.sh",
    "psql -U $POSTGRES_USER -d $POSTGRES_DB <<-EOSQL",
    "    SELECT 'CREATE DATABASE n8n'",
    "    WHERE NOT EXISTS (",
    "        SELECT FROM pg_database",
    "        WHERE datname = 'n8n'",
    "    )\\gexec",
    "EOSQL",
])

# ======================================================================
# SLIDE — Credential Setup
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Credential Configuration", 36, BL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Three credentials to configure in the n8n editor", 18, ALIGHT)

cd(s, 0.5, 1.3, 4.0, 3.5, CARD)
tb(s, 0.7, 1.35, 3.6, 0.35, "1. Ollama", 18, BL, True)
bl(s, 0.7, 1.8, 3.6, 1.0, [
    "  Settings > Credentials > Add",
    '  Type: "Ollama"',
    "  Base URL: http://ollama:11434",
], 12, G)
code_block(s, 0.7, 2.9, 3.6, 1.7, [
    "# n8n uses Docker network name",
    "# NOT localhost:11434",
    "",
    "# From n8n container:",
    "# http://ollama:11434",
    "",
    "# From your browser:",
    "# http://localhost:11434",
])

cd(s, 4.7, 1.3, 4.0, 3.5, CARD)
tb(s, 4.9, 1.35, 3.6, 0.35, "2. Langfuse API", 18, GR, True)
bl(s, 4.9, 1.8, 3.6, 1.0, [
    "  For the community prompt node",
    '  Install: @langfuse/n8n-nodes-langfuse',
    "  Then create credential:",
], 12, G)
code_block(s, 4.9, 2.9, 3.6, 1.7, [
    "Host:",
    "  http://langfuse-web:3000",
    "",
    "Public Key:",
    "  pk-lf-hello-world",
    "",
    "Secret Key:",
    "  sk-lf-hello-world",
])

cd(s, 8.9, 1.3, 3.9, 3.5, CARD)
tb(s, 9.1, 1.35, 3.5, 0.35, "3. HTTP Basic Auth", 18, OR, True)
bl(s, 9.1, 1.8, 3.5, 1.0, [
    "  For Langfuse Ingestion API calls",
    "  Used in HTTP Request nodes",
    "  Basic Auth header:",
], 12, G)
code_block(s, 9.1, 2.9, 3.5, 1.7, [
    "Username:",
    "  pk-lf-hello-world",
    "",
    "Password:",
    "  sk-lf-hello-world",
    "",
    "# Endpoint:",
    "# /api/public/ingestion",
])

cd(s, 0.5, 5.0, 12.3, 2.2, CARD)
tb(s, 0.7, 5.05, 12, 0.35, "Import Workflow", 18, YE, True)
bl(s, 0.7, 5.5, 5.5, 1.5, [
    "  1. Go to Workflows in n8n sidebar",
    "  2. Click Import from File",
    "  3. Select n8n/workflows/lab*.json",
    "  4. Re-assign credentials after import",
    "  5. Click Execute Workflow to run",
], 13, G)
bl(s, 6.5, 5.5, 5.5, 1.5, [
    "  Credentials are never stored in exported JSON",
    "  (security by design). After import, click each",
    "  node that needs credentials and select the ones",
    "  you created above.",
    "",
    "  Pull a model first: ollama pull gemma4:e2b",
], 12, RD)

# ======================================================================
section_divider("Langfuse Integration", "Three methods: Prompt Management, HTTP Tracing, Community Nodes", GR)

# ======================================================================
# SLIDE — Integration Methods Overview
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Langfuse Integration Methods", 36, GR, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Three complementary approaches — use all three together", 18, ALIGHT)

cd(s, 0.5, 1.3, 4.0, 5.8, CARD)
tb(s, 0.7, 1.35, 3.6, 0.35, "1. Prompt Management", 18, BL, True)
tb(s, 0.7, 1.75, 3.6, 0.3, "Official community node", 13, G)
bl(s, 0.7, 2.1, 3.6, 1.5, [
    "  @langfuse/n8n-nodes-langfuse",
    "  Fetches prompts by name + label",
    "  Version control in Langfuse UI",
    "  A/B test prompt variants",
    "",
    "  Prompt Management ONLY",
    "  Does NOT do tracing",
], 12, G)
code_block(s, 0.7, 3.8, 3.6, 3.0, [
    "# In n8n workflow:",
    "# [Langfuse: Get Prompt]",
    "#   -> prompt text",
    "#   -> [AI Agent system message]",
    "",
    "# Node parameters:",
    "# Prompt Name: lab01_extract",
    '# Label: "production"',
    "",
    "# Returns prompt text that",
    "# feeds into LLM Chain/Agent",
])

cd(s, 4.7, 1.3, 4.0, 5.8, RGBColor(0x1A, 0x30, 0x20))
tb(s, 4.9, 1.35, 3.6, 0.35, "2. HTTP Request (Tracing)", 18, GR, True)
tb(s, 4.9, 1.75, 3.6, 0.3, "Full tracing via Ingestion API", 13, G)
bl(s, 4.9, 2.1, 3.6, 1.5, [
    "  POST /api/public/ingestion",
    "  Basic Auth (public:secret key)",
    "  Batch multiple events",
    "  trace-create, generation-create",
    "  span-create, score-create",
    "  Works out of the box",
    "  Most reliable method",
], 12, G)
code_block(s, 4.9, 3.8, 3.6, 3.0, [
    '{ "batch": [',
    '  { "type": "trace-create",',
    '    "id": "evt-uuid",',
    '    "body": {',
    '      "id": "trace-uuid",',
    '      "name": "n8n-lab-01",',
    '      "sessionId": "n8n-sess",',
    '      "metadata": {',
    '        "source": "n8n",',
    '        "lab": "01"',
    "      }",
    "    }",
    "  }",
    "] }",
])

cd(s, 8.9, 1.3, 3.9, 5.8, RGBColor(0x30, 0x1A, 0x25))
tb(s, 9.1, 1.35, 3.5, 0.35, "3. Community Nodes", 18, N8N, True)
tb(s, 9.1, 1.75, 3.5, 0.3, "Auto-trace agents and LLM calls", 13, G)
bl(s, 9.1, 2.1, 3.5, 1.5, [
    "  n8n-nodes-ai-agent-langfuse",
    "  Traces agent reasoning + tools",
    "  n8n-nodes-openai-langfuse",
    "  Traces OpenAI-compat LLM calls",
    "  n8n-nodes-llm-langfuse",
    "  Multi-provider tracing",
    "  Install via Settings > Community",
], 12, G)
code_block(s, 9.1, 3.8, 3.5, 3.0, [
    "# Replaces standard AI Agent",
    "# with traced version",
    "",
    "# Automatically captures:",
    "#  - LLM reasoning steps",
    "#  - Tool call args + results",
    "#  - Token usage + cost",
    "#  - Session + user IDs",
    "",
    "# Works with Ollama via",
    "# OpenAI-compat endpoint",
    "# http://ollama:11434/v1",
])

# ======================================================================
# SLIDE — Tracing Pattern
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Standard Tracing Pattern", 36, GR, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Every lab workflow follows this structure for Langfuse integration", 18, ALIGHT)

cd(s, 0.5, 1.3, 12.3, 2.5, CARD)
tb(s, 0.7, 1.35, 12, 0.35, "Workflow Structure", 18, YE, True)
bl(s, 0.7, 1.8, 12, 2.0, [
    "  [Manual Trigger] --> [Set Input Data] --> [Code: Generate Trace IDs] --> [HTTP Request: Create Trace]",
    "       --> [Lab-Specific AI Nodes (Agent, Chain, Tools, etc.)]",
    "       --> [Code: Prepare Generation Data] --> [HTTP Request: Log Generations]",
    "       --> [Code: Prepare Score Data] --> [HTTP Request: Score Trace] --> [Output Results]",
], 13, TL)

cd(s, 0.5, 4.0, 6.0, 3.2, CARD)
tb(s, 0.7, 4.05, 5.6, 0.35, "Code Node: Generate Trace IDs", 16, BL, True)
code_block(s, 0.7, 4.5, 5.6, 2.5, [
    "// Place at start of every workflow",
    "const traceId = crypto.randomUUID();",
    "const ts = new Date().toISOString();",
    "",
    "return {",
    "  json: {",
    "    traceId: traceId,",
    "    traceEventId: `evt-${crypto.randomUUID()}`,",
    "    timestamp: ts,",
    "    input: $input.first().json.feedback",
    "  }",
    "};",
])

cd(s, 6.7, 4.0, 6.0, 3.2, CARD)
tb(s, 6.9, 4.05, 5.6, 0.35, "Langfuse Trace Tree", 16, GR, True)
bl(s, 6.9, 4.5, 5.6, 2.5, [
    "  Trace: n8n-lab-01-pipeline",
    "    +-- Generation: extract-issues",
    "    |     model: gemma4:e2b",
    "    |     input: [system, user messages]",
    "    |     output: extracted issues text",
    "    +-- Generation: classify-feedback",
    "    |     input: [issues + original]",
    "    |     output: sentiment + urgency",
    "    +-- Generation: summarize-actions",
    "          input: [all context]",
    "          output: action summary",
    "  Scores: pipeline-completeness (0.0-1.0)",
    "          classification-valid (BOOLEAN)",
], 11, TL)

# ======================================================================
section_divider("AI Node Types", "Agents, Chains, Tools, Memory — the n8n AI toolkit", BL)

# ======================================================================
# SLIDE — AI Nodes
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "n8n AI Node Types", 36, BL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Root nodes (main) + sub-nodes (language model, tools, memory, parsers)", 18, ALIGHT)

nodes = [
    ("AI Agent", "Autonomous agent with tools + reasoning", "Labs 05-14", BL),
    ("Basic LLM Chain", "Single LLM call with system/user messages", "Labs 01-04", GR),
    ("Tools Agent", "Agent using tool-calling for function invocation", "Labs 05, 08-14", PU),
    ("ReAct Agent", "Reasoning + Acting pattern", "Lab 06", OR),
    ("Plan and Execute", "Plans before executing", "Lab 07", YE),
    ("Code Tool", "Custom JavaScript tool for agents", "All tool labs", TL),
    ("Ollama Chat Model", "Sub-node connecting to local Ollama", "All labs", N8N),
    ("Window Buffer Memory", "Conversation history sub-node", "Chat labs", BL),
]

for i, (name, desc, lab, color) in enumerate(nodes):
    y = 1.2 + i * 0.75
    cd(s, 0.5, y, 12.3, 0.65, CARD)
    tb(s, 0.8, y + 0.05, 3.0, 0.3, name, 15, color, True)
    tb(s, 4.0, y + 0.05, 5.5, 0.3, desc, 13, G)
    tb(s, 9.8, y + 0.05, 2.5, 0.3, lab, 12, ALIGHT)

# ======================================================================
# SLIDE — Sub-Node Connections
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Sub-Node Connection Types", 36, BL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "AI sub-nodes connect to root nodes via typed connections", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 3.0, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Connection Types in Workflow JSON", 16, YE, True)
code_block(s, 0.7, 1.8, 5.6, 2.3, [
    '"connections": {',
    '  "Ollama Chat Model": {',
    '    "ai_languageModel": [[',
    '      { "node": "AI Agent",',
    '        "type": "ai_languageModel",',
    '        "index": 0 }',
    '    ]]',
    '  },',
    '  "Calculator Tool": {',
    '    "ai_tool": [[',
    '      { "node": "AI Agent",',
    '        "type": "ai_tool",',
    '        "index": 0 }',
    '    ]]',
    '  }',
    "}",
])

cd(s, 6.7, 1.3, 6.0, 3.0, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Connection Type Reference", 16, GR, True)
conns = [
    ("ai_languageModel", "Language Model sub-node", "Required for all AI nodes", BL),
    ("ai_tool", "Tool sub-node", "One per tool on Agent nodes", GR),
    ("ai_memory", "Memory sub-node", "Optional, for conversation state", PU),
    ("ai_outputParser", "Output Parser sub-node", "Optional, structured output", OR),
    ("main", "Standard data flow", "Normal node-to-node connections", G),
]
for i, (conn_type, desc, usage, color) in enumerate(conns):
    y = 1.8 + i * 0.45
    tb(s, 6.9, y, 2.5, 0.3, conn_type, 12, color, True)
    tb(s, 9.5, y, 3.5, 0.3, f"{desc} — {usage}", 11, G)

cd(s, 0.5, 4.5, 12.3, 2.8, CARD)
tb(s, 0.7, 4.55, 12, 0.35, "Example: AI Agent with Tools + Ollama", 16, N8N, True)
code_block(s, 0.7, 5.0, 5.6, 2.1, [
    "# Visual representation:",
    "#",
    "# [Ollama Chat Model] --ai_languageModel-->",
    "#                                          |",
    "#     [Calculator] --ai_tool----------> [AI Agent]",
    "#                                          |",
    "#     [KB Lookup]  --ai_tool----------->   |",
    "#                                          |",
    "#              main output --------------> [Next Node]",
])
bl(s, 6.7, 5.0, 5.6, 2.0, [
    "  In n8n's visual editor:",
    "  - Sub-nodes appear below the Agent node",
    "  - Language Model connects on the left",
    "  - Tools connect on the bottom-left",
    "  - Main output flows right to next node",
    "",
    "  Agent node parameters:",
    "  - Agent Type: Tools Agent",
    "  - System Message: custom prompt",
    "  - Max Iterations: 10 (prevent loops)",
], 12, G)

# ======================================================================
section_divider("Lab Patterns", "All 14 agentic architectures as visual n8n workflows", N8N)

# ======================================================================
# SLIDE — Labs 01-07
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Labs 01-07: Foundation Patterns", 36, N8N, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Pipeline, Router, Parallel, Eval-Optimize, Tools, ReAct, Planning", 18, ALIGHT)

labs_1 = [
    ("01", "Pipeline Chain", "3 sequential Basic LLM Chains (extract -> classify -> summarize)", "pipeline-completeness", BL),
    ("02", "Router", "Classify + Switch node + 3 handler chains (tech/billing/general)", "routing-accuracy", GR),
    ("03", "Parallelization", "3 parallel LLM Chains (sentiment/features/recs) + Merge + aggregate", "parallel-completeness", PU),
    ("04", "Eval-Optimizer", "Generate + Evaluate + IF (score < 0.8) + Optimize loop", "final-quality, iterations", OR),
    ("05", "Tool Use", "AI Agent + 3 Code Tools (calculator, KB lookup, text analyzer)", "tool-usage, tool-count", YE),
    ("06", "ReAct Agent", "AI Agent + search_facts + verify_claim tools (reason-act loop)", "verification-accuracy", TL),
    ("07", "Planning Agent", "LLM Chain (plan) + Loop + AI Agent (execute per step)", "plan-quality", N8N),
]

for i, (num, name, impl, scores, color) in enumerate(labs_1):
    y = 1.2 + i * 0.85
    cd(s, 0.5, y, 12.3, 0.75, CARD)
    tb(s, 0.7, y + 0.05, 0.6, 0.3, num, 16, color, True)
    tb(s, 1.4, y + 0.05, 2.2, 0.3, name, 14, color, True)
    tb(s, 3.8, y + 0.05, 6.0, 0.3, impl, 11, G)
    tb(s, 10.0, y + 0.05, 2.5, 0.3, scores, 10, TL)

# ======================================================================
# SLIDE — Labs 08-14
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Labs 08-14: Advanced Patterns", 36, N8N, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "RAG, Multi-Tool, Rerank, GraphRAG, A2A Communication, Orchestrator, Debate", 18, ALIGHT)

labs_2 = [
    ("08", "RAG", "AI Agent + BM25 search_documents + evaluate_relevance tools", "retrieval-relevance", BL),
    ("09", "Multi-Tool", "AI Agent + 8 Code Tools (calc, KB, text, units, date, format, summary, reverse)", "tool-selection-accuracy", GR),
    ("10", "RAG Rerank", "BM25 retrieval + LLM reranking + RRF fusion + Agent answer", "rerank-precision", PU),
    ("11", "GraphRAG", "AI Agent + query_knowledge_graph + list_communities tools", "entity-coverage", OR),
    ("12", "A2A Comm", "Coordinator Agent + discover/route/synthesize tools (internal LLM calls)", "routing-accuracy", YE),
    ("13", "Orchestrator", "Orchestrator Agent + decompose/execute/search tools (worker dispatch)", "decomposition-quality", TL),
    ("14", "Debate", "Moderator Agent + submit_argument/judge_arguments tools (multi-perspective)", "debate-coverage", N8N),
]

for i, (num, name, impl, scores, color) in enumerate(labs_2):
    y = 1.2 + i * 0.85
    cd(s, 0.5, y, 12.3, 0.75, CARD)
    tb(s, 0.7, y + 0.05, 0.6, 0.3, num, 16, color, True)
    tb(s, 1.4, y + 0.05, 2.2, 0.3, name, 14, color, True)
    tb(s, 3.8, y + 0.05, 6.0, 0.3, impl, 11, G)
    tb(s, 10.0, y + 0.05, 2.5, 0.3, scores, 10, TL)

# ======================================================================
# SLIDE — Lab 01 Deep Dive
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Lab 01: Pipeline Chain — Deep Dive", 36, BL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Three sequential LLM chains processing customer feedback", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 2.7, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "n8n Workflow Structure", 16, YE, True)
bl(s, 0.7, 1.8, 5.6, 2.0, [
    "  1. Manual Trigger",
    "  2. Set: Customer feedback text",
    "  3. Code: Generate trace ID",
    "  4. HTTP Request: Create Langfuse trace",
    "  5. Basic LLM Chain: Extract Issues",
    "  6. Basic LLM Chain: Classify (sentiment + urgency)",
    "  7. Basic LLM Chain: Summarize Actions",
    "  8. Code: Prepare generation data",
    "  9. HTTP Request: Log 3 generations to Langfuse",
    "  10. HTTP Request: Score trace",
], 12, G)

cd(s, 6.7, 1.3, 6.0, 2.7, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "System Prompts", 16, GR, True)
code_block(s, 6.9, 1.8, 5.6, 2.0, [
    "# Extract Issues:",
    '"You extract key issues from customer',
    ' feedback. List each issue as a bullet',
    ' point. Be concise."',
    "",
    "# Classify:",
    '"Output exactly:',
    ' Sentiment: positive|negative|neutral',
    ' Urgency: high|medium|low"',
    "",
    "# Summarize:",
    '"Write a 2-3 sentence action summary',
    ' with specific recommendations."',
])

cd(s, 0.5, 4.2, 12.3, 3.0, CARD)
tb(s, 0.7, 4.25, 12, 0.35, "Data Flow Between Stages", 16, N8N, True)
bl(s, 0.7, 4.7, 12, 2.3, [
    "  Stage 1 (Extract):    Input = raw feedback text",
    "  Stage 2 (Classify):   Input = original feedback + extracted issues from Stage 1",
    "  Stage 3 (Summarize):  Input = original feedback + extracted issues + classification from Stage 2",
    "",
    "  Each Basic LLM Chain node has its own Ollama Chat Model sub-node (gemma4:e2b)",
    "  Output of each stage is captured and sent to Langfuse as a separate generation event",
    "  Final scores: pipeline-completeness (did all 3 stages produce output?) + classification-valid (sentiment + urgency present?)",
], 12, G)

# ======================================================================
# SLIDE — Lab 05 Deep Dive
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Lab 05: Tool Use — Deep Dive", 36, GR, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "AI Agent with three callable tools — calculator, KB lookup, text analyzer", 18, ALIGHT)

cd(s, 0.5, 1.3, 4.0, 2.5, CARD)
tb(s, 0.7, 1.35, 3.6, 0.35, "Tool: calculator", 16, BL, True)
code_block(s, 0.7, 1.8, 3.6, 1.8, [
    "// Code Tool node",
    "// Name: calculator",
    "// Description: Evaluate a math",
    "//   expression like '15/100 * 2500'",
    "",
    "const expr = $input.first()",
    "  .json.expression;",
    "const result = eval(expr);",
    'return `Result: ${result}`;',
])

cd(s, 4.7, 1.3, 4.0, 2.5, CARD)
tb(s, 4.9, 1.35, 3.6, 0.35, "Tool: knowledge_lookup", 16, GR, True)
code_block(s, 4.9, 1.8, 3.6, 1.8, [
    "const kb = {",
    '  python: "High-level lang...",',
    '  rust: "Systems lang...",',
    '  docker: "Containerization...",',
    '  kubernetes: "Orchestration...",',
    '  langfuse: "LLM observability...",',
    "};",
    "const topic = query.toLowerCase();",
    'return kb[topic] || "Not found";',
])

cd(s, 8.9, 1.3, 3.9, 2.5, CARD)
tb(s, 9.1, 1.35, 3.5, 0.35, "Tool: text_analyzer", 16, OR, True)
code_block(s, 9.1, 1.8, 3.5, 1.8, [
    "const text = $input.first()",
    "  .json.text;",
    "const metric = $input.first()",
    "  .json.metric;",
    "const words = text.split(' ');",
    "if (metric === 'words')",
    "  return `Count: ${words.length}`;",
    "if (metric === 'chars')",
    "  return `Count: ${text.length}`;",
])

cd(s, 0.5, 4.0, 12.3, 3.2, CARD)
tb(s, 0.7, 4.05, 12, 0.35, "Agent System Message + Langfuse Scoring", 16, YE, True)
code_block(s, 0.7, 4.5, 5.6, 2.5, [
    "// System message for the AI Agent:",
    '"You are a research assistant.',
    " Use the available tools to answer",
    " questions accurately. Always use",
    " tools when a calculation or lookup",
    " is needed - never guess.",
    "",
    ' Available tools:',
    '   calculator, knowledge_lookup,',
    '   text_analyzer"',
])
code_block(s, 6.7, 4.5, 5.6, 2.5, [
    "// Langfuse scoring (HTTP Request):",
    '{ "batch": [',
    '  { "type": "score-create",',
    '    "body": {',
    '      "traceId": traceId,',
    '      "name": "tool-usage",',
    '      "value": 1.0,  // used tools?',
    '      "dataType": "NUMERIC"',
    "    }",
    "  },",
    '  { "type": "score-create",',
    '    "body": {',
    '      "name": "tool-count",',
    '      "value": 3  // how many calls',
    "  } }",
    "] }",
])

# ======================================================================
# SLIDE — Lab 12 Deep Dive (A2A)
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Lab 12: A2A Communication — Deep Dive", 36, YE, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Coordinator routes subtasks to specialist agents via internal LLM calls", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 5.5, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "route_to_specialist Tool", 16, GR, True)
code_block(s, 0.7, 1.8, 5.6, 4.8, [
    "// Code Tool: route_to_specialist",
    "// Calls Ollama API to simulate",
    "// specialist agent response",
    "",
    "const specialist = $input.first()",
    "  .json.specialist_name;",
    "const subtask = $input.first()",
    "  .json.subtask;",
    "",
    "const resp = await fetch(",
    "  'http://ollama:11434/v1/chat/completions',",
    "  {",
    "    method: 'POST',",
    "    headers: {",
    "      'Content-Type': 'application/json'",
    "    },",
    "    body: JSON.stringify({",
    "      model: 'gemma4:e2b',",
    "      messages: [",
    "        { role: 'system',",
    "          content: `You are a",
    "            ${specialist} specialist.` },",
    "        { role: 'user',",
    "          content: subtask }",
    "      ]",
    "    })",
    "  }",
    ");",
    "const data = await resp.json();",
    "return data.choices[0].message.content;",
])

cd(s, 6.7, 1.3, 6.0, 3.0, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Coordinator Agent Flow", 16, BL, True)
bl(s, 6.9, 1.8, 5.6, 2.3, [
    "  1. Coordinator receives complex question",
    "  2. Calls discover_agents() to see specialists",
    "     Returns: security, performance, architecture",
    "  3. Routes subtask to best specialist",
    "     Calls route_to_specialist(name, subtask)",
    "     Tool internally calls Ollama API",
    "  4. May route to multiple specialists",
    "  5. Calls synthesize_results(all_responses)",
    "  6. Returns combined answer",
], 13, G)

cd(s, 6.7, 4.5, 6.0, 2.3, CARD)
tb(s, 6.9, 4.55, 5.6, 0.35, "Langfuse Trace Structure", 16, GR, True)
bl(s, 6.9, 5.0, 5.6, 1.5, [
    "  Trace: n8n-lab-12-a2a",
    "    +-- Generation: coordinator reasoning",
    "    +-- Tool: discover_agents",
    "    +-- Tool: route_to_specialist (security)",
    "    |     +-- Internal LLM call to Ollama",
    "    +-- Tool: route_to_specialist (performance)",
    "    |     +-- Internal LLM call to Ollama",
    "    +-- Tool: synthesize_results",
    "  Scores: routing-accuracy, agent-count",
], 11, TL)

# ======================================================================
section_divider("Comparison with Code Frameworks", "n8n vs Pydantic AI vs LangGraph vs smolagents", PU)

# ======================================================================
# SLIDE — Framework Comparison
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Framework Comparison", 36, PU, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "n8n (visual) vs code-based frameworks — strengths and trade-offs", 18, ALIGHT)

headers = ["Feature", "n8n", "Pydantic AI", "LangGraph", "smolagents"]
header_colors = [G, N8N, BL, GR, OR]
rows = [
    ["Interface", "Visual (drag-drop)", "Code (Python)", "Code (Python)", "Code (Python)"],
    ["Agent loop", "Built-in nodes", "run_sync()", "StateGraph", "ToolCallingAgent"],
    ["Tool definition", "Code Tool (JS)", "@tool_plain (Py)", "Functions", "@tool (Python)"],
    ["Langfuse tracing", "HTTP Request nodes", "OTEL auto-trace", "Manual @observe", "OTEL auto-trace"],
    ["Memory", "Sub-node", "Manual state", "StateGraph state", "Built-in"],
    ["Parallel exec", "Multiple outputs", "asyncio.gather()", "Parallel branches", "Built-in"],
    ["Debugging", "Visual exec trace", "all_messages()", "State inspection", "Agent logs"],
    ["Best for", "Rapid prototyping", "Production, types", "Complex state", "Quick experiments"],
]

# Headers
for j, (header, color) in enumerate(zip(headers, header_colors)):
    x = 0.5 + j * 2.5
    w = 2.3 if j > 0 else 2.3
    cd(s, x, 1.2, w, 0.45, RGBColor(0x2A, 0x2A, 0x50))
    tb(s, x + 0.1, 1.23, w - 0.2, 0.4, header, 13, color, True, PP_ALIGN.CENTER)

# Rows
for i, row in enumerate(rows):
    y = 1.75 + i * 0.7
    for j, cell in enumerate(row):
        x = 0.5 + j * 2.5
        w = 2.3
        cd(s, x, y, w, 0.6, CARD)
        c = header_colors[j] if j == 0 else G
        tb(s, x + 0.1, y + 0.05, w - 0.2, 0.5, cell, 11, c, j == 0)

# ======================================================================
section_divider("Common Pitfalls & Fixes", "The mistakes everyone makes with n8n + Langfuse", RD)

# ======================================================================
# SLIDE — Pitfalls
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Common Pitfalls & Fixes", 36, RD, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Eight mistakes everyone makes — with concrete fixes", 18, ALIGHT)

pitfalls = [
    ("Ollama URL wrong in Docker", "Connection refused", "Use http://ollama:11434 (Docker name)", RD),
    ("Langfuse URL wrong", "404 / connection error", "Use http://langfuse-web:3000 (Docker name)", OR),
    ("Missing creds after import", "Credentials not found", "Re-create Ollama + HTTP Auth in n8n", YE),
    ("Code Tool returns object", "Agent sees [object Object]", "Always JSON.stringify() or return string", BL),
    ("Community node not visible", "Not in node palette", "Restart n8n container after install", PU),
    ("Langfuse traces missing", "No data in dashboard", "Check Basic Auth creds and URL", GR),
    ("Agent loops indefinitely", "Execution timeout", "Set Max Iterations on Agent node (10)", TL),
    ("Model not found", "model not found error", "docker exec ollama ollama pull gemma4:e2b", N8N),
]

for i, (problem, symptom, fix, color) in enumerate(pitfalls):
    y = 1.3 + i * 0.75
    cd(s, 0.5, y, 12.3, 0.65, CARD)
    tb(s, 0.7, y + 0.02, 0.4, 0.3, str(i + 1), 16, color, True)
    tb(s, 1.2, y + 0.02, 3.2, 0.3, problem, 13, color, True)
    tb(s, 1.2, y + 0.32, 3.2, 0.25, symptom, 10, G)
    tb(s, 4.7, y + 0.02, 7.5, 0.3, "Fix: " + fix, 12, GR)

# ======================================================================
section_divider("Advanced Topics", "OpenTelemetry, community nodes, production considerations", BL)

# ======================================================================
# SLIDE — Advanced: OTEL + Production
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Advanced: OpenTelemetry & Production", 36, BL, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Full workflow-level tracing via OTEL spans (proof of concept)", 18, ALIGHT)

cd(s, 0.5, 1.3, 6.0, 3.0, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "OTEL Approach (rwb-truelime/n8n-langfuse)", 16, YE, True)
bl(s, 0.7, 1.8, 5.6, 2.3, [
    "  Patches n8n's WorkflowExecute class",
    "  Every node becomes an OTEL span",
    "  Auto-maps n8n node types to Langfuse:",
    "    LLM nodes -> generation",
    "    HTTP Request -> tool",
    "    AI Agent -> agent",
    "    Vector stores -> retriever",
    "",
    "  WARNING: Proof of concept only",
    "  Not recommended for production",
], 12, G)

cd(s, 6.7, 1.3, 6.0, 3.0, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "OTEL Configuration", 16, GR, True)
code_block(s, 6.9, 1.8, 5.6, 2.3, [
    "# Environment variables for n8n:",
    "",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=",
    "  http://langfuse-web:3000/api/public/",
    "  otel/v1/traces",
    "",
    "OTEL_EXPORTER_OTLP_HEADERS=",
    "  Authorization=Basic <base64>",
    "",
    "# Generate token:",
    "echo -n 'pk-lf-hello-world:",
    "sk-lf-hello-world' | base64",
])

cd(s, 0.5, 4.5, 6.0, 2.8, CARD)
tb(s, 0.7, 4.55, 5.6, 0.35, "Community Nodes for Tracing", 16, N8N, True)
conns_list = [
    ("@langfuse/n8n-nodes-langfuse", "Official — Prompt Management only", BL),
    ("n8n-nodes-ai-agent-langfuse", "Agent tracing (tools, reasoning)", GR),
    ("n8n-nodes-openai-langfuse", "OpenAI-compat LLM tracing", PU),
    ("n8n-nodes-llm-langfuse", "Multi-provider LLM tracing", OR),
]
for i, (pkg, desc, color) in enumerate(conns_list):
    y = 5.0 + i * 0.5
    tb(s, 0.9, y, 3.0, 0.3, pkg, 11, color, True)
    tb(s, 3.9, y, 2.5, 0.3, desc, 10, G)

cd(s, 6.7, 4.5, 6.0, 2.8, CARD)
tb(s, 6.9, 4.55, 5.6, 0.35, "Production Considerations", 16, RD, True)
bl(s, 6.9, 5.0, 5.6, 2.0, [
    "  Use PostgreSQL backend (not SQLite)",
    "  Set N8N_ENCRYPTION_KEY for secrets",
    "  Enable N8N_SECURE_COOKIE in production",
    "  Restrict NODE_FUNCTION_ALLOW_EXTERNAL",
    "  Set up webhook domain for triggers",
    "  Monitor n8n execution logs",
    "  Rotate Langfuse API keys periodically",
    "  Consider queue mode for high throughput",
], 12, G)

# ======================================================================
# SLIDE — Key Takeaways
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Key Takeaways", 36, W, True)

takeaways = [
    ("n8n = Visual AI Workflows", "Build agentic architectures with drag-and-drop instead of code", N8N),
    ("Three Langfuse integrations", "Prompt Mgmt (node) + HTTP Tracing (API) + Community Nodes (auto)", GR),
    ("Ollama over Docker network", "Use http://ollama:11434 — not localhost — from n8n container", BL),
    ("HTTP Request = most reliable", "POST /api/public/ingestion with Basic Auth for full observability", OR),
    ("All 14 labs migrated", "Same patterns, same scoring — different interface (visual vs code)", PU),
    ("Code Tools are JavaScript", "Custom logic in Code Tool sub-nodes — always return strings", YE),
]
for i, (title, desc, color) in enumerate(takeaways):
    y = 1.0 + i * 1.0
    cd(s, 0.8, y, 11.7, 0.85)
    tb(s, 1.1, y + 0.05, 0.5, 0.4, str(i + 1), 22, color, True, PP_ALIGN.CENTER)
    tb(s, 1.7, y + 0.05, 3.8, 0.4, title, 18, color, True)
    tb(s, 5.7, y + 0.05, 6.8, 0.7, desc, 15, W)

# ======================================================================
# SLIDE — References
# ======================================================================
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.3, 11.7, 0.6, "References", 36, W, True)

refs = [
    ("Full Guide", "docs/guide-n8n.md", "Complete reference with all integration details", N8N),
    ("Lab Workflows", "n8n/workflows/lab01-14*.json", "14 importable n8n workflow files", BL),
    ("Docker Setup", "docker-compose.yml", "n8n service configuration", GR),
    ("n8n AI Docs", "docs.n8n.io/advanced-ai/", "Official n8n AI documentation", YE),
    ("Langfuse n8n Integration", "langfuse.com/integrations/no-code/n8n", "Official integration guide", PU),
    ("Official Langfuse Node", "github.com/langfuse/n8n-nodes-langfuse", "Prompt Management community node", OR),
]
for i, (name, path, desc, color) in enumerate(refs):
    y = 1.2 + i * 0.85
    cd(s, 0.8, y, 11.7, 0.75, CARD)
    tb(s, 1.1, y + 0.08, 3.0, 0.3, name, 16, color, True)
    tb(s, 4.3, y + 0.08, 3.5, 0.3, path, 12, GR)
    tb(s, 8.0, y + 0.08, 4.3, 0.3, desc, 12, G)

# ======================================================================
out = str(ROOT / "langfuse-guide-n8n.pptx")
prs.save(out)
print(f"Presentation saved to: {out}")
