#!/usr/bin/env python3
"""Generate the MCP (Model Context Protocol) Deep Dive presentation."""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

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
BLUE = RGBColor(0x60, 0xA5, 0xFA)
PURPLE = RGBColor(0xA7, 0x8B, 0xFA)
TEAL = RGBColor(0x6E, 0xE7, 0xB7)
RED_LIGHT = RGBColor(0xFC, 0x84, 0x84)


def add_bg(slide):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG_DARK


def tb(slide, left, top, width, height, text, size=18, color=WHITE, bold=False,
       align=PP_ALIGN.LEFT):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = "Segoe UI"
    p.alignment = align
    return tf


def bullets(slide, left, top, width, height, items, size=16, color=GRAY):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.font.name = "Segoe UI"
        p.space_after = Pt(6)
    return tf


def card(slide, left, top, width, height, color=BG_CARD):
    s = slide.shapes.add_shape(1, Inches(left), Inches(top), Inches(width), Inches(height))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    s.shadow.inherit = False
    return s


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 1 — Title
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 1, 1.2, 11.3, 1, "Model Context Protocol (MCP) Deep Dive", 44, WHITE, True, PP_ALIGN.CENTER)
tb(s, 1, 2.5, 11.3, 0.8, "Connecting LLM agents to tools, resources, and data", 26, ACCENT_LIGHT, False, PP_ALIGN.CENTER)
tb(s, 1, 3.8, 11.3, 0.5, "Open standard by Anthropic  |  JSON-RPC 2.0  |  Streamable HTTP transport", 18, GRAY, False, PP_ALIGN.CENTER)
tb(s, 1, 5.0, 11.3, 0.5, "2 Docker MCP servers  |  11 tools  |  3 framework integrations  |  Langfuse observability", 20, GREEN, False, PP_ALIGN.CENTER)
tb(s, 1, 6.0, 11.3, 0.5, "Lab 05 (Tool Use)  |  Lab 09 (Tool Calling + MCP)", 14, GRAY, False, PP_ALIGN.CENTER)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 2 — What is MCP
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "What is MCP?", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Model Context Protocol — a universal interface between LLM applications and external tools", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 5.8, 2.5, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 5.4, 0.5, "The Problem", 22, ORANGE, True)
bullets(s, 0.7, 2.1, 5.4, 1.8, [
    "  Every framework has its own tool interface",
    "  N frameworks x M tools = N*M integrations",
    "  No standard for tool discovery or schemas",
    "  Tight coupling between agents and backends",
], 15)

card(s, 6.7, 1.5, 5.8, 2.5, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 6.9, 1.6, 5.4, 0.5, "The MCP Solution", 22, GREEN, True)
bullets(s, 6.9, 2.1, 5.4, 1.8, [
    "  One protocol, any framework, any tool",
    "  \"USB-C for AI\" — plug any tool into any agent",
    "  Created by Anthropic, released as open standard",
    "  Built on JSON-RPC 2.0 — battle-tested foundation",
], 15)

card(s, 0.5, 4.3, 12.3, 2.8, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 4.35, 12, 0.35, "Key Properties", 22, YELLOW, True)
bullets(s, 0.8, 4.8, 5.8, 2.2, [
    "  Open standard — not locked to Anthropic",
    "  Language-agnostic — Python, TypeScript, Go SDKs",
    "  Transport-agnostic — stdio, HTTP, WebSocket",
    "  Schema-first — tools declare their input/output",
], 15)
bullets(s, 6.8, 4.8, 5.8, 2.2, [
    "  Auto-discovery — clients list available tools",
    "  Stateful sessions — persistent client-server connection",
    "  Composable — multiple servers per client",
    "  Growing ecosystem — 1000+ community servers",
], 15)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 3 — Protocol Architecture
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Protocol Architecture", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Client-server model over JSON-RPC 2.0 with capability negotiation", 18, ACCENT_LIGHT)

# Flow: Host > Client > Server
card(s, 0.5, 1.5, 3.5, 3.0, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 0.7, 1.6, 3.1, 0.4, "Host Application", 20, PURPLE, True, PP_ALIGN.CENTER)
bullets(s, 0.7, 2.1, 3.1, 2.2, [
    "  LLM-powered app",
    "  (Claude Desktop, IDE,",
    "   your Python script)",
    "  Creates MCP clients",
    "  Manages permissions",
], 14)

tb(s, 4.1, 2.6, 0.5, 0.5, ">>>", 20, ACCENT_LIGHT, True, PP_ALIGN.CENTER)

card(s, 4.7, 1.5, 3.5, 3.0, RGBColor(0x1A, 0x30, 0x55))
tb(s, 4.9, 1.6, 3.1, 0.4, "MCP Client", 20, BLUE, True, PP_ALIGN.CENTER)
bullets(s, 4.9, 2.1, 3.1, 2.2, [
    "  1:1 with a server",
    "  Sends JSON-RPC requests",
    "  tools/list, tools/call",
    "  Handles responses",
    "  Manages transport",
], 14)

tb(s, 8.3, 2.6, 0.5, 0.5, ">>>", 20, ACCENT_LIGHT, True, PP_ALIGN.CENTER)

card(s, 8.9, 1.5, 3.5, 3.0, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 9.1, 1.6, 3.1, 0.4, "MCP Server", 20, GREEN, True, PP_ALIGN.CENTER)
bullets(s, 9.1, 2.1, 3.1, 2.2, [
    "  Exposes capabilities:",
    "    Tools (functions)",
    "    Resources (data)",
    "    Prompts (templates)",
    "  Runs locally or remote",
], 14)

# JSON-RPC detail
card(s, 0.5, 4.8, 6.0, 2.4, BG_CARD)
tb(s, 0.7, 4.85, 5.6, 0.35, "JSON-RPC 2.0 Messages", 20, YELLOW, True)
bullets(s, 0.7, 5.3, 5.6, 1.8, [
    "  Request:   {jsonrpc: \"2.0\", method: \"tools/call\", params: {...}, id: 1}",
    "  Response:  {jsonrpc: \"2.0\", result: {...}, id: 1}",
    "  Notification: {jsonrpc: \"2.0\", method: \"notifications/...\"}",
    "  Bidirectional — server can also send requests to client",
], 13)

card(s, 6.7, 4.8, 6.0, 2.4, BG_CARD)
tb(s, 6.9, 4.85, 5.6, 0.35, "Session Lifecycle", 20, YELLOW, True)
bullets(s, 6.9, 5.3, 5.6, 1.8, [
    "  1. initialize — capability negotiation",
    "  2. initialized — confirmation notification",
    "  3. tools/list — discover available tools",
    "  4. tools/call — invoke tools as needed",
    "  5. Close session (HTTP: DELETE /mcp)",
], 13)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 4 — Core Concepts (Tools, Resources, Prompts)
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Core Concepts", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Three capability types an MCP server can expose to clients", 18, ACCENT_LIGHT)

# Tools card
card(s, 0.5, 1.5, 3.8, 5.3, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 3.4, 0.5, "Tools", 26, BLUE, True, PP_ALIGN.CENTER)
tb(s, 0.7, 2.1, 3.4, 0.3, "Model-controlled functions", 14, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 0.7, 2.5, 3.4, 4.0, [
    "  LLM decides when to call",
    "  Has name, description, schema",
    "  Input validated by JSON Schema",
    "  Returns text or structured data",
    "",
    "  Example:",
    "  @mcp.tool()",
    "  def calculator(expression):",
    "      return str(eval(expression))",
    "",
    "  Our project: 11 tools",
    "  across 2 MCP servers",
], 13)

# Resources card
card(s, 4.6, 1.5, 3.8, 5.3, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 4.8, 1.6, 3.4, 0.5, "Resources", 26, PURPLE, True, PP_ALIGN.CENTER)
tb(s, 4.8, 2.1, 3.4, 0.3, "Application-controlled data", 14, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 4.8, 2.5, 3.4, 4.0, [
    "  App decides what to attach",
    "  URI-based: file://, db://, api://",
    "  Read-only by default",
    "  Supports subscriptions",
    "",
    "  Example:",
    "  @mcp.resource(\"config://app\")",
    "  def get_config():",
    "      return read_config()",
    "",
    "  Context for the LLM",
    "  without tool overhead",
], 13)

# Prompts card
card(s, 8.7, 1.5, 3.8, 5.3, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 8.9, 1.6, 3.4, 0.5, "Prompts", 26, GREEN, True, PP_ALIGN.CENTER)
tb(s, 8.9, 2.1, 3.4, 0.3, "User-controlled templates", 14, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 8.9, 2.5, 3.4, 4.0, [
    "  User selects which to use",
    "  Parameterized templates",
    "  Can include context + tools",
    "  Reusable across clients",
    "",
    "  Example:",
    "  @mcp.prompt()",
    "  def review_code(code):",
    "      return f\"Review: {code}\"",
    "",
    "  Standardize common",
    "  interaction patterns",
], 13)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 5 — Transport Layers
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Transport Layers", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "How MCP clients and servers communicate — two primary transports", 18, ACCENT_LIGHT)

# stdio card
card(s, 0.5, 1.5, 5.8, 3.5, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 0.7, 1.6, 5.4, 0.4, "stdio (Standard I/O)", 24, PURPLE, True)
bullets(s, 0.7, 2.1, 5.4, 2.5, [
    "  Server runs as subprocess of the client",
    "  JSON-RPC over stdin/stdout",
    "  stderr for logging (not protocol)",
    "  Best for: local tools, CLI integrations",
    "  Used by: Claude Desktop, Cursor, Windsurf",
    "  No network setup required",
    "  1:1 — one client per server process",
], 15)

# Streamable HTTP card
card(s, 6.7, 1.5, 5.8, 3.5, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 6.9, 1.6, 5.4, 0.4, "Streamable HTTP (replaces SSE)", 24, GREEN, True)
bullets(s, 6.9, 2.1, 5.4, 2.5, [
    "  Server is a remote HTTP service",
    "  POST /mcp for requests and responses",
    "  Server-Sent Events for streaming",
    "  Best for: remote servers, Docker, cloud",
    "  Used by: our project (ports 8001, 8002)",
    "  Supports multiple concurrent clients",
    "  Session management via Mcp-Session-Id header",
], 15)

# Comparison table
card(s, 0.5, 5.3, 12.3, 0.35, ACCENT)
tb(s, 0.7, 5.31, 3.0, 0.3, "Aspect", 12, WHITE, True)
tb(s, 3.8, 5.31, 4.0, 0.3, "stdio", 12, WHITE, True)
tb(s, 8.0, 5.31, 4.5, 0.3, "Streamable HTTP", 12, WHITE, True)

rows = [
    ("Network", "None (local process)", "HTTP (local or remote)"),
    ("Concurrency", "1 client per process", "Many clients per server"),
    ("Deployment", "Bundled with host app", "Docker container / cloud"),
    ("Session", "Process lifetime", "Mcp-Session-Id header"),
    ("Our usage", "Not used in this project", "Both servers on 8001 + 8002"),
]
for i, (aspect, stdio_val, http_val) in enumerate(rows):
    y = 5.68 + i * 0.35
    bg = BG_CARD if i % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
    card(s, 0.5, y, 12.3, 0.33, bg)
    tb(s, 0.7, y + 0.03, 3.0, 0.28, aspect, 11, WHITE, True)
    tb(s, 3.8, y + 0.03, 4.0, 0.28, stdio_val, 11, GRAY)
    tb(s, 8.0, y + 0.03, 4.5, 0.28, http_val, 11, GREEN)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 6 — MCP in This Project
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "MCP in This Project", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Two Docker MCP servers exposing 11 tools over Streamable HTTP", 18, ACCENT_LIGHT)

# IoT server card
card(s, 0.5, 1.5, 5.8, 5.0, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 5.4, 0.5, "IoT Sensor Server", 24, BLUE, True)
tb(s, 0.7, 2.1, 5.4, 0.3, "Port 8001  |  mcp_server/server.py  |  Lab 09", 13, GREEN)
bullets(s, 0.7, 2.5, 5.4, 3.8, [
    "  FastMCP + MongoDB backend",
    "  12 IoT sensors across 4 locations",
    "  30 days of synthetic measurement data",
    "  8 tools for querying sensor data:",
    "",
    "    list_sensors         — by location",
    "    get_sensor_info      — sensor metadata",
    "    get_latest_reading   — most recent value",
    "    query_measurements   — historical data",
    "    aggregate_measurements — min/max/avg stats",
    "    compare_sensors      — cross-sensor comparison",
    "    detect_anomalies     — flagged readings",
    "    get_sensor_summary   — location overview",
], 13)

# Research tools card
card(s, 6.7, 1.5, 5.8, 5.0, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 6.9, 1.6, 5.4, 0.5, "Research Tools Server", 24, GREEN, True)
tb(s, 6.9, 2.1, 5.4, 0.3, "Port 8002  |  mcp_tools_server/server.py  |  Lab 05", 13, BLUE)
bullets(s, 6.9, 2.5, 5.4, 3.8, [
    "  FastMCP, no database needed",
    "  General-purpose research tools",
    "  3 tools for research tasks:",
    "",
    "    calculator",
    "      Evaluate Python math expressions",
    "      Supports abs, round, min, max, pow",
    "",
    "    knowledge_lookup",
    "      Built-in KB: python, rust, docker,",
    "      kubernetes, langfuse",
    "",
    "    text_analyzer",
    "      Metrics: words, chars, sentences, keywords",
], 13)

# Bottom: how to start
card(s, 0.5, 6.7, 12.3, 0.6, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 6.72, 12, 0.18, "Start both servers:", 13, YELLOW, True)
tb(s, 0.8, 7.0, 12, 0.18, "docker compose up -d mcp-server mcp-tools-server mongodb", 12, GREEN)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 7 — IoT Sensor Server Detail
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "IoT Sensor Server — 8 Tools", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "FastMCP + MongoDB  |  http://localhost:8001/mcp  |  Seeds 30 days of data on startup", 18, ACCENT_LIGHT)

# Sensor locations
tb(s, 0.8, 1.5, 12, 0.4, "12 Sensors Across 4 Locations", 22, YELLOW, True)

locations = [
    ("Greenhouse", "temp, humidity, soil moisture, light", "4 sensors", GREEN),
    ("Warehouse", "temperature, humidity, CO2", "3 sensors", BLUE),
    ("Rooftop", "wind speed, barometric pressure", "2 sensors", PURPLE),
    ("Server Room", "temp rack A, temp rack B, humidity", "3 sensors", ORANGE),
]
for i, (loc, types, count, clr) in enumerate(locations):
    x = 0.5 + i * 3.1
    card(s, x, 1.95, 2.9, 1.3, BG_CARD)
    tb(s, x + 0.15, 1.98, 2.6, 0.3, loc, 15, clr, True)
    tb(s, x + 0.15, 2.32, 2.6, 0.4, types, 11, GRAY)
    tb(s, x + 0.15, 2.85, 2.6, 0.3, count, 12, ACCENT_LIGHT, True)

# Tools table
tb(s, 0.8, 3.5, 12, 0.4, "Tool Reference", 22, BLUE, True)

card(s, 0.5, 3.95, 12.3, 0.35, ACCENT)
tb(s, 0.7, 3.97, 2.8, 0.3, "Tool", 11, WHITE, True)
tb(s, 3.6, 3.97, 3.0, 0.3, "Parameters", 11, WHITE, True)
tb(s, 6.7, 3.97, 5.8, 0.3, "Returns", 11, WHITE, True)

tools = [
    ("list_sensors", "location (optional)", "JSON array of sensor metadata"),
    ("get_sensor_info", "sensor_id", "JSON object with sensor details"),
    ("get_latest_reading", "sensor_id", "Timestamp + value + unit"),
    ("query_measurements", "sensor_id, hours_back, limit", "Array of measurements (desc by time)"),
    ("aggregate_measurements", "sensor_id, hours_back", "Min, max, avg, count + unit"),
    ("compare_sensors", "sensor_ids, hours_back", "Aggregated stats per sensor"),
    ("detect_anomalies", "sensor_id, hours_back", "Array of flagged anomalous readings"),
    ("get_sensor_summary", "location (optional)", "Latest value + 24h stats per sensor"),
]
for i, (tool, params, returns) in enumerate(tools):
    y = 4.34 + i * 0.37
    bg = BG_CARD if i % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
    card(s, 0.5, y, 12.3, 0.35, bg)
    tb(s, 0.7, y + 0.03, 2.8, 0.28, tool, 11, GREEN, True)
    tb(s, 3.6, y + 0.03, 3.0, 0.28, params, 11, GRAY)
    tb(s, 6.7, y + 0.03, 5.8, 0.28, returns, 11, ACCENT_LIGHT)

card(s, 0.5, 7.3, 12.3, 0.15, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 7.3, 12, 0.15, "Data: daily sinusoidal patterns + Gaussian noise + random anomalies (~2% of readings flagged)", 10, GRAY)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 8 — Research Tools Server Detail
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Research Tools Server — 3 Tools", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "FastMCP (no database)  |  http://localhost:8002/mcp  |  Swagger UI at /docs", 18, ACCENT_LIGHT)

# Calculator
card(s, 0.5, 1.5, 3.8, 5.0, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 3.4, 0.5, "calculator", 22, BLUE, True, PP_ALIGN.CENTER)
bullets(s, 0.7, 2.2, 3.4, 4.0, [
    "  Evaluate Python math",
    "  expressions safely",
    "",
    "  Input: expression (str)",
    "  e.g. '15/100 * 2500'",
    "",
    "  Allowed builtins:",
    "  abs, round, min,",
    "  max, pow",
    "",
    "  Returns: 'Result: 375.0'",
    "  or 'Error: ...'",
], 13)

# knowledge_lookup
card(s, 4.6, 1.5, 3.8, 5.0, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 4.8, 1.6, 3.4, 0.5, "knowledge_lookup", 22, PURPLE, True, PP_ALIGN.CENTER)
bullets(s, 4.8, 2.2, 3.4, 4.0, [
    "  Look up technology",
    "  topics from built-in KB",
    "",
    "  Input: topic (str)",
    "",
    "  Available topics:",
    "    python",
    "    rust",
    "    docker",
    "    kubernetes",
    "    langfuse",
    "",
    "  Returns topic info or",
    "  list of valid topics",
], 13)

# text_analyzer
card(s, 8.7, 1.5, 3.8, 5.0, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 8.9, 1.6, 3.4, 0.5, "text_analyzer", 22, GREEN, True, PP_ALIGN.CENTER)
bullets(s, 8.9, 2.2, 3.4, 4.0, [
    "  Compute text metrics",
    "",
    "  Input: text, metric",
    "",
    "  Metrics available:",
    "    words — word count",
    "    chars — character count",
    "    sentences — sentence count",
    "    keywords — key terms",
    "",
    "  Keywords: unique words",
    "  > 4 chars, freq <= 2",
], 13)

card(s, 0.5, 6.7, 12.3, 0.5, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 6.72, 1.7, 0.25, "OpenAPI spec:", 13, YELLOW, True)
tb(s, 2.5, 6.72, 3.8, 0.25, "http://localhost:8002/openapi.json", 12, GREEN)
tb(s, 6.5, 6.72, 1.7, 0.25, "Swagger UI:", 13, YELLOW, True)
tb(s, 8.2, 6.72, 4.0, 0.25, "http://localhost:8002/docs", 12, GREEN)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 9 — Framework Integration: Pydantic AI
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Framework Integration — Pydantic AI", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Native MCP support — MCPServerStreamableHTTP auto-discovers and binds tools", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 5.8, 3.2, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 5.4, 0.4, "Setup (Lab 05 + Lab 09)", 20, BLUE, True)
bullets(s, 0.7, 2.1, 5.4, 2.5, [
    "  from pydantic_ai import Agent",
    "  from pydantic_ai.mcp import MCPServerStreamableHTTP",
    "",
    "  mcp_server = MCPServerStreamableHTTP(",
    "      url='http://localhost:8001/mcp')",
    "",
    "  agent = Agent(",
    "      model, system_prompt=PROMPT,",
    "      toolsets=[mcp_server])",
], 13)

card(s, 6.7, 1.5, 5.8, 3.2, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 6.9, 1.6, 5.4, 0.4, "Runtime", 20, GREEN, True)
bullets(s, 6.9, 2.1, 5.4, 2.5, [
    "  async with agent.run_mcp_servers():",
    "      result = await agent.run(query)",
    "",
    "  # What happens automatically:",
    "  # 1. Connects to MCP server",
    "  # 2. Calls tools/list to discover tools",
    "  # 3. Registers tools with the agent",
    "  # 4. Agent calls tools as needed",
    "  # 5. Closes session on context exit",
], 13)

card(s, 0.5, 5.0, 12.3, 2.2, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 5.05, 12, 0.35, "Key Advantages", 20, YELLOW, True)
bullets(s, 0.8, 5.5, 5.8, 1.5, [
    "  Zero manual tool definitions needed",
    "  Auto-discovery: tools/list populates agent",
    "  Schema validation from MCP JSON Schema",
    "  Async context manager handles lifecycle",
], 14)
bullets(s, 6.8, 5.5, 5.8, 1.5, [
    "  Multiple MCP servers: toolsets=[srv1, srv2]",
    "  Mix MCP + local tools in same agent",
    "  OTEL spans auto-generated for each tool call",
    "  Tool I/O captured in Langfuse traces",
], 14)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 10 — Framework Integration: LangGraph
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Framework Integration — LangGraph", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Manual JSON-RPC integration — tool discovery + dispatch via fastmcp.Client", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 5.8, 3.0, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 0.7, 1.6, 5.4, 0.4, "MCP Client Helper", 20, PURPLE, True)
bullets(s, 0.7, 2.1, 5.4, 2.3, [
    "  from fastmcp import Client",
    "",
    "  def _call_mcp(tool_name, args):",
    "      async with Client(MCP_URL) as client:",
    "          result = await client.call_tool(",
    "              tool_name, args)",
    "          return result.content[0].text",
], 13)

card(s, 6.7, 1.5, 5.8, 3.0, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 6.9, 1.6, 5.4, 0.4, "Tool Discovery at Startup", 20, GREEN, True)
bullets(s, 6.9, 2.1, 5.4, 2.3, [
    "  MCP_TOOLS = _discover_tools()  # tools/list",
    "",
    "  # Build system prompt dynamically:",
    "  for tool in MCP_TOOLS:",
    "      sig = ', '.join(tool.inputSchema.keys())",
    "      prompt += f'TOOL: {tool.name}({sig})'",
    "  prompt += 'ANSWER: your final answer'",
], 13)

card(s, 0.5, 4.8, 5.8, 2.5, BG_CARD)
tb(s, 0.7, 4.85, 5.4, 0.35, "Graph Structure", 20, YELLOW, True)
bullets(s, 0.7, 5.3, 5.4, 1.8, [
    "  StateGraph with tool_loop node",
    "  LLM outputs: TOOL: name(args) or ANSWER: ...",
    "  @observe(as_type='tool') on execute_tool()",
    "  Conditional edge: has answer? -> END, else loop",
    "  MAX_TOOL_ROUNDS = 10 safety limit",
], 13)

card(s, 6.7, 4.8, 5.8, 2.5, BG_CARD)
tb(s, 6.9, 4.85, 5.4, 0.35, "Langfuse Tracing", 20, GREEN, True)
bullets(s, 6.9, 5.3, 5.4, 1.8, [
    "  @observe(name='tool-calling-mcp', as_type='agent')",
    "  @observe(name='tool-loop') on graph node",
    "  @observe(name='execute-tool', as_type='tool')",
    "  traced_llm_call() for each LLM generation",
    "  Tool I/O captured via update_current_span()",
], 13)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 11 — Framework Integration: smolagents
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Framework Integration — smolagents", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "@tool wrappers delegate to MCP server via _call_mcp() helper", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 5.8, 4.0, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 0.7, 1.6, 5.4, 0.4, "Tool Wrapper Pattern", 20, TEAL, True)
bullets(s, 0.7, 2.1, 5.4, 3.2, [
    "  from smolagents import tool",
    "",
    "  @tool",
    "  def list_sensors(location: str = '') -> str:",
    "      \"\"\"List IoT sensors by location.",
    "",
    "      Args:",
    "          location: greenhouse, warehouse, ...",
    "      \"\"\"",
    "      return _call_mcp('list_sensors',",
    "                       {'location': location})",
    "",
    "  # Args: docstring section is REQUIRED",
], 13)

card(s, 6.7, 1.5, 5.8, 4.0, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 6.9, 1.6, 5.4, 0.4, "Agent Setup", 20, PURPLE, True)
bullets(s, 6.9, 2.1, 5.4, 3.2, [
    "  agent = ToolCallingAgent(",
    "      tools=[list_sensors, get_sensor_info,",
    "             get_latest_reading, ...],",
    "      model=get_smolagents_model(),",
    "      max_steps=8)",
    "",
    "  @observe(name='tool-calling-mcp')",
    "  def answer_query(query):",
    "      result = agent.run(query)",
    "      # Inspect via agent.memory.steps",
    "      for step in agent.memory.steps:",
    "          for tc in step.tool_calls:",
    "              print(tc.name, tc.arguments)",
], 13)

card(s, 0.5, 5.8, 12.3, 1.4, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 5.85, 12, 0.35, "smolagents MCP Trade-offs", 20, YELLOW, True)
bullets(s, 0.8, 6.3, 5.8, 0.8, [
    "  No native MCP support (yet)",
    "  Each MCP tool needs a @tool wrapper",
    "  Docstring Args: section is mandatory",
], 13)
bullets(s, 6.8, 6.3, 5.8, 0.8, [
    "  Agent decides call order by docstrings",
    "  OTEL auto-tracing captures tool calls",
    "  agent.memory.steps for post-run inspection",
], 13)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 12 — Langfuse Observability for MCP
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Langfuse Observability for MCP", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Full tool-call visibility: which tools, what input, what output, how long", 18, ACCENT_LIGHT)

# Observation types
card(s, 0.5, 1.5, 5.8, 3.2, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 5.4, 0.4, "Observation Types in MCP Traces", 20, BLUE, True)

obs_types = [
    ("agent", "Root span: tool-calling-mcp", GREEN),
    ("generation", "Each LLM call (model + tokens)", BLUE),
    ("tool", "Each MCP tool invocation", YELLOW),
    ("chain", "Tool loop iteration", PURPLE),
]
for i, (obs_type, desc, clr) in enumerate(obs_types):
    y = 2.15 + i * 0.55
    card(s, 0.6, y, 5.5, 0.48, BG_CARD)
    tb(s, 0.8, y + 0.02, 1.8, 0.3, obs_type, 14, clr, True)
    tb(s, 2.8, y + 0.02, 3.2, 0.3, desc, 13, GRAY)

card(s, 6.7, 1.5, 5.8, 3.2, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 6.9, 1.6, 5.4, 0.4, "Scores on MCP Traces", 20, GREEN, True)

scores = [
    ("tool-count", "NUMERIC", "How many tools were called"),
    ("tool-selection-accuracy", "NUMERIC", "Expected vs. actual tools (0-1)"),
    ("answer-quality", "NUMERIC", "1.0 if tools used, 0.5 otherwise"),
]
for i, (name, dtype, desc) in enumerate(scores):
    y = 2.15 + i * 0.78
    card(s, 6.8, y, 5.5, 0.68, BG_CARD)
    tb(s, 7.0, y + 0.02, 3.0, 0.22, name, 13, YELLOW, True)
    tb(s, 10.0, y + 0.02, 2.2, 0.22, dtype, 11, ACCENT_LIGHT)
    tb(s, 7.0, y + 0.34, 5.2, 0.25, desc, 12, GRAY)

# What to look for
card(s, 0.5, 5.0, 12.3, 2.2, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 5.05, 12, 0.35, "What to Look For in Langfuse", 20, YELLOW, True)
bullets(s, 0.8, 5.5, 5.8, 1.5, [
    "  Tool selection: did agent pick the right tools?",
    "  Tool chaining: did it compose multi-step queries?",
    "  Error handling: did it retry on tool errors?",
    "  Latency: network overhead of HTTP MCP calls",
], 14)
bullets(s, 6.8, 5.5, 5.8, 1.5, [
    "  Token efficiency: did it avoid redundant calls?",
    "  Metadata: mcp_url, tools_called, tool_count",
    "  Tags: lab-05, lab-09, tool-calling, mcp",
    "  Compare frameworks: filter by pydantic-ai / langgraph / smolagents",
], 14)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 13 — MCP vs A2A
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "MCP vs A2A (Agent-to-Agent)", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Complementary protocols — tools vs. agents, often used together", 18, ACCENT_LIGHT)

# Comparison table
card(s, 0.5, 1.55, 12.3, 0.4, ACCENT)
tb(s, 0.7, 1.57, 2.8, 0.35, "Aspect", 13, WHITE, True)
tb(s, 3.6, 1.57, 4.2, 0.35, "MCP (Model Context Protocol)", 13, WHITE, True)
tb(s, 8.0, 1.57, 4.5, 0.35, "A2A (Agent-to-Agent)", 13, WHITE, True)

comparisons = [
    ("Purpose", "Connect agents to tools & data", "Connect agents to other agents"),
    ("Analogy", "\"USB-C for AI\" — peripheral access", "\"HTTP for agents\" — peer communication"),
    ("Communication", "Client calls server tools", "Agent sends tasks to agent"),
    ("Protocol", "JSON-RPC 2.0 over stdio/HTTP", "REST + JSON-RPC (Google spec)"),
    ("State", "Stateful sessions (Mcp-Session-Id)", "Stateful tasks with lifecycle"),
    ("Discovery", "tools/list, resources/list", "Agent Card (.well-known/agent.json)"),
    ("Granularity", "Function-level (single tool call)", "Task-level (may involve many tools)"),
    ("Streaming", "SSE for partial results", "SSE for progress updates"),
    ("Created by", "Anthropic (open standard)", "Google (open standard)"),
    ("In this project", "Lab 05, Lab 09 (ports 8001, 8002)", "Labs 12, 13, 14 (port 8003)"),
    ("Best for", "Tools, databases, APIs, file systems", "Multi-agent orchestration, delegation"),
]
for i, (aspect, mcp_val, a2a_val) in enumerate(comparisons):
    y = 1.98 + i * 0.40
    bg = BG_CARD if i % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
    card(s, 0.5, y, 12.3, 0.38, bg)
    tb(s, 0.7, y + 0.04, 2.8, 0.3, aspect, 11, WHITE, True)
    tb(s, 3.6, y + 0.04, 4.2, 0.3, mcp_val, 11, BLUE)
    tb(s, 8.0, y + 0.04, 4.5, 0.3, a2a_val, 11, GREEN)

card(s, 0.5, 6.5, 12.3, 0.75, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 6.53, 12, 0.25, "They work together: an A2A agent can use MCP tools internally", 16, YELLOW, True, PP_ALIGN.CENTER)
tb(s, 0.8, 6.88, 12, 0.25, "Example: A2A orchestrator dispatches to specialist agents, each using MCP tools for data access", 13, GRAY, False, PP_ALIGN.CENTER)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 14 — Best Practices
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "MCP Best Practices", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Lessons from building and integrating MCP servers in this project", 18, ACCENT_LIGHT)

practices = [
    ("1", "Write clear tool descriptions", "The LLM reads your docstrings to decide when to call a tool. Vague descriptions = wrong tool selection.", BLUE),
    ("2", "Keep tools focused and atomic", "One tool = one action. Don't combine 'list + filter + aggregate' into a single tool.", GREEN),
    ("3", "Validate inputs with JSON Schema", "MCP tools declare input schemas. Use required fields, types, and enums to prevent bad calls.", PURPLE),
    ("4", "Return structured, parseable output", "Return JSON or clearly formatted text. The LLM needs to extract information from tool results.", ORANGE),
    ("5", "Handle errors gracefully", "Return error messages as text, not exceptions. The LLM can retry or adjust its approach.", YELLOW),
    ("6", "Set tool-call limits", "MAX_TOOL_ROUNDS = 10 in LangGraph, max_steps=8 in smolagents. Prevents infinite loops.", RED_LIGHT),
    ("7", "Trace everything with Langfuse", "Score tool-count, tool-selection-accuracy, and answer-quality. Compare across frameworks.", TEAL),
]
for i, (num, title, desc, clr) in enumerate(practices):
    y = 1.5 + i * 0.80
    card(s, 0.5, y, 12.3, 0.72, BG_CARD)
    tb(s, 0.7, y + 0.05, 0.5, 0.4, num, 22, clr, True, PP_ALIGN.CENTER)
    tb(s, 1.3, y + 0.05, 4.5, 0.35, title, 17, WHITE, True)
    tb(s, 1.3, y + 0.38, 11.2, 0.3, desc, 13, GRAY)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 15 — Labs Using MCP
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Labs Using MCP", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Two labs demonstrate MCP tool integration across all three frameworks", 18, ACCENT_LIGHT)

# Lab 05 card
card(s, 0.5, 1.5, 5.8, 4.5, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 5.4, 0.5, "Lab 05 — Tool Use", 24, BLUE, True)
tb(s, 0.7, 2.1, 5.4, 0.3, "Research assistant using 3 MCP tools", 14, GRAY)
bullets(s, 0.7, 2.5, 5.4, 3.2, [
    "  MCP Server: localhost:8002 (Research Tools)",
    "  Tools: calculator, knowledge_lookup, text_analyzer",
    "  Pattern: agent decides which tool to use",
    "",
    "  Scripts (labs/lab05_tool_use/):",
    "    pydantic_ai_tools.py — MCPServerStreamableHTTP",
    "    langgraph_tools.py — StateGraph + _call_mcp()",
    "    smolagents_tools.py — @tool wrappers",
    "    + 3 barebone variants",
    "",
    "  Scores: tool-usage, tool-count",
    "  Tags: lab-05, tool-use",
], 13)

# Lab 09 card
card(s, 6.7, 1.5, 5.8, 4.5, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 6.9, 1.6, 5.4, 0.5, "Lab 09 — Tool Calling + MCP", 24, GREEN, True)
tb(s, 6.9, 2.1, 5.4, 0.3, "IoT sensor monitoring with 8 MCP tools", 14, GRAY)
bullets(s, 6.9, 2.5, 5.4, 3.2, [
    "  MCP Server: localhost:8001 (IoT Sensors)",
    "  Tools: list, info, latest, query, aggregate,",
    "         compare, anomalies, summary",
    "  Pattern: multi-tool orchestration + chaining",
    "",
    "  Scripts (labs/lab09_tool_calling_mcp/):",
    "    pydantic_ai_mcp.py — native async MCP",
    "    langgraph_mcp.py — TOOL:/ANSWER: parsing",
    "    smolagents_mcp.py — 8 @tool wrappers",
    "    + 3 barebone variants",
    "",
    "  Scores: tool-count, tool-selection-accuracy",
    "  Tags: lab-09, tool-calling, mcp",
], 13)

# Bottom: run commands
card(s, 0.5, 6.3, 12.3, 0.95, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 6.33, 12, 0.22, "Quick Start", 14, YELLOW, True)
bullets(s, 0.8, 6.65, 12, 0.55, [
    "  Lab 05: docker compose up -d mcp-tools-server  &&  python labs/lab05_tool_use/pydantic_ai_tools.py",
    "  Lab 09: docker compose up -d mcp-server mongodb  &&  python labs/lab09_tool_calling_mcp/pydantic_ai_mcp.py",
], 12, GREEN)

# ═══════════════════════════════════════════════════════════════════════════
ROOT = Path(__file__).resolve().parent.parent
out = str(ROOT / "langfuse-mcp-deep-dive.pptx")
prs.save(out)
print(f"Presentation saved to: {out}")
