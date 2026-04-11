#!/usr/bin/env python3
"""Generate the Observability Stack Deep Dive presentation."""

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


# =====================================================================
# SLIDE 1 -- Title
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 1, 1.5, 11.3, 1, "Observability Stack Deep Dive", 44, WHITE, True, PP_ALIGN.CENTER)
tb(s, 1, 2.8, 11.3, 0.6, "Metrics, Logs, Traces & Alerts", 40, ACCENT_LIGHT, True, PP_ALIGN.CENTER)
tb(s, 1, 3.8, 11.3, 0.5, "Full-stack monitoring for LLM applications with Langfuse, Prometheus, Grafana, and Loki", 22, GRAY, False, PP_ALIGN.CENTER)
tb(s, 1, 5.0, 11.3, 0.5, "Langfuse Tracing  |  Prometheus Metrics  |  Grafana Dashboards  |  Loki Logs  |  Alertmanager", 18, GREEN, False, PP_ALIGN.CENTER)
tb(s, 1, 6.0, 11.3, 0.5, "langfuse-hello-world-v1 -- Self-hosted Docker stack on localhost", 14, GRAY, False, PP_ALIGN.CENTER)

# =====================================================================
# SLIDE 2 -- Architecture Overview
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Architecture Overview", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Seven components forming a complete observability pipeline", 18, ACCENT_LIGHT)

# Row 1: Application layer
card(s, 0.5, 1.7, 2.8, 1.6, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.8, 2.4, 0.28, "A2A Server", 20, BLUE, True, PP_ALIGN.CENTER)
tb(s, 0.7, 2.18, 2.4, 0.22, "FastAPI :8003", 13, GRAY, False, PP_ALIGN.CENTER)
tb(s, 0.7, 2.5, 2.4, 0.22, "/metrics endpoint", 12, GREEN, False, PP_ALIGN.CENTER)

card(s, 3.6, 1.7, 2.8, 1.6, RGBColor(0x35, 0x2A, 0x1A))
tb(s, 3.8, 1.8, 2.4, 0.28, "Langfuse", 20, ORANGE, True, PP_ALIGN.CENTER)
tb(s, 3.8, 2.18, 2.4, 0.22, "Server :3000", 13, GRAY, False, PP_ALIGN.CENTER)
tb(s, 3.8, 2.5, 2.4, 0.22, "Traces + Scores", 12, GREEN, False, PP_ALIGN.CENTER)

card(s, 6.7, 1.7, 2.8, 1.6, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 6.9, 1.8, 2.4, 0.28, "Ollama", 20, GREEN, True, PP_ALIGN.CENTER)
tb(s, 6.9, 2.18, 2.4, 0.22, "LLM :11434", 13, GRAY, False, PP_ALIGN.CENTER)
tb(s, 6.9, 2.5, 2.4, 0.22, "Model inference", 12, GREEN, False, PP_ALIGN.CENTER)

card(s, 9.8, 1.7, 2.8, 1.6, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 10.0, 1.8, 2.4, 0.28, "MCP Server", 20, PURPLE, True, PP_ALIGN.CENTER)
tb(s, 10.0, 2.18, 2.4, 0.22, "FastAPI :8001", 13, GRAY, False, PP_ALIGN.CENTER)
tb(s, 10.0, 2.5, 2.4, 0.22, "/metrics endpoint", 12, GREEN, False, PP_ALIGN.CENTER)

# Arrows down
tb(s, 1.4, 3.35, 1.0, 0.3, "v  v  v", 14, ACCENT_LIGHT, True, PP_ALIGN.CENTER)
tb(s, 4.5, 3.35, 1.0, 0.3, "v  v  v", 14, ACCENT_LIGHT, True, PP_ALIGN.CENTER)
tb(s, 7.6, 3.35, 1.0, 0.3, "v  v  v", 14, ACCENT_LIGHT, True, PP_ALIGN.CENTER)
tb(s, 10.7, 3.35, 1.0, 0.3, "v  v  v", 14, ACCENT_LIGHT, True, PP_ALIGN.CENTER)

# Row 2: Collection layer
card(s, 0.5, 3.8, 3.8, 1.5, RGBColor(0x2A, 0x2A, 0x55))
tb(s, 0.7, 3.9, 3.4, 0.28, "Prometheus", 20, YELLOW, True, PP_ALIGN.CENTER)
tb(s, 0.7, 4.28, 3.4, 0.22, "Scrapes /metrics every 15s", 12, GRAY, False, PP_ALIGN.CENTER)
tb(s, 0.7, 4.6, 3.4, 0.22, "Stores time-series data", 12, GRAY, False, PP_ALIGN.CENTER)

card(s, 4.6, 3.8, 3.8, 1.5, RGBColor(0x2A, 0x35, 0x2A))
tb(s, 4.8, 3.9, 3.4, 0.28, "Grafana Alloy", 20, TEAL, True, PP_ALIGN.CENTER)
tb(s, 4.8, 4.28, 3.4, 0.22, "Docker log auto-discovery", 12, GRAY, False, PP_ALIGN.CENTER)
tb(s, 4.8, 4.6, 3.4, 0.22, "Pushes logs to Loki", 12, GRAY, False, PP_ALIGN.CENTER)

card(s, 8.7, 3.8, 3.8, 1.5, RGBColor(0x35, 0x1A, 0x1A))
tb(s, 8.9, 3.9, 3.4, 0.28, "Blackbox Exporter", 20, RED_LIGHT, True, PP_ALIGN.CENTER)
tb(s, 8.9, 4.28, 3.4, 0.22, "HTTP health probes", 12, GRAY, False, PP_ALIGN.CENTER)
tb(s, 8.9, 4.6, 3.4, 0.22, "Up/down + latency", 12, GRAY, False, PP_ALIGN.CENTER)

# Arrows down
tb(s, 1.9, 5.35, 1.0, 0.3, "v  v  v", 14, ACCENT_LIGHT, True, PP_ALIGN.CENTER)
tb(s, 6.0, 5.35, 1.0, 0.3, "v  v  v", 14, ACCENT_LIGHT, True, PP_ALIGN.CENTER)
tb(s, 10.1, 5.35, 1.0, 0.3, "v  v  v", 14, ACCENT_LIGHT, True, PP_ALIGN.CENTER)

# Row 3: Visualization & Alerting
card(s, 0.5, 5.8, 5.5, 1.4, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 5.9, 5.1, 0.28, "Grafana (:3001)", 20, BLUE, True, PP_ALIGN.CENTER)
tb(s, 0.7, 6.28, 5.1, 0.22, "5 dashboards -- metrics + logs visualization", 13, GRAY, False, PP_ALIGN.CENTER)
tb(s, 0.7, 6.6, 5.1, 0.22, "Datasources: Prometheus + Loki (auto-provisioned)", 12, GRAY, False, PP_ALIGN.CENTER)

card(s, 6.3, 5.8, 3.0, 1.4, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 6.5, 5.9, 2.6, 0.28, "Loki", 20, PURPLE, True, PP_ALIGN.CENTER)
tb(s, 6.5, 6.28, 2.6, 0.22, "Log storage", 13, GRAY, False, PP_ALIGN.CENTER)
tb(s, 6.5, 6.6, 2.6, 0.22, "LogQL queries", 12, GRAY, False, PP_ALIGN.CENTER)

card(s, 9.6, 5.8, 3.2, 1.4, RGBColor(0x45, 0x1A, 0x1A))
tb(s, 9.8, 5.9, 2.8, 0.28, "Alertmanager", 20, RED_LIGHT, True, PP_ALIGN.CENTER)
tb(s, 9.8, 6.28, 2.8, 0.22, "Alert routing", 13, GRAY, False, PP_ALIGN.CENTER)
tb(s, 9.8, 6.6, 2.8, 0.22, "Grouping + silencing", 12, GRAY, False, PP_ALIGN.CENTER)

# =====================================================================
# SLIDE 3 -- Prometheus + Alertmanager
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Prometheus + Alertmanager", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Metrics collection, alerting rules, and SLO enforcement", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 6.0, 2.8, BG_CARD)
tb(s, 0.7, 1.6, 5.6, 0.4, "Scrape Configuration", 22, YELLOW, True)
bullets(s, 0.7, 2.1, 5.6, 2.0, [
    "  monitoring/prometheus/prometheus.yml",
    "  Scrape interval: 15s globally",
    "  Targets:",
    "    a2a-server:8003/metrics",
    "    mcp-server:8001/metrics",
    "    blackbox-exporter:9115/metrics",
    "    prometheus:9090/metrics (self-monitoring)",
], 13)

card(s, 6.8, 1.5, 6.0, 2.8, BG_CARD)
tb(s, 7.0, 1.6, 5.6, 0.4, "Alert Rules", 22, RED_LIGHT, True)
bullets(s, 7.0, 2.1, 5.6, 2.0, [
    "  monitoring/prometheus/alert_rules.yml",
    "  ServiceDown: probe_success == 0 for 1m",
    "  HighLatency: P95 response > 2s for 5m",
    "  HighErrorRate: 5xx rate > 5% for 5m",
    "  LLMSlowResponse: Ollama P95 > 30s for 5m",
    "  ErrorBudgetBurn: budget remaining < 50%",
], 13)

card(s, 0.5, 4.6, 6.0, 2.8, BG_CARD)
tb(s, 0.7, 4.7, 5.6, 0.4, "Blackbox Exporter Probes", 22, GREEN, True)
bullets(s, 0.7, 5.2, 5.6, 2.0, [
    "  monitoring/blackbox/blackbox.yml",
    "  HTTP probes for each service:",
    "    Langfuse: http://langfuse-server:3000/api/public/health",
    "    A2A Server: http://a2a-server:8003/health",
    "    MCP Server: http://mcp-server:8001/health",
    "    Ollama: http://ollama:11434/api/tags",
    "  Timeout: 5s per probe, valid status codes: 2xx",
], 13)

card(s, 6.8, 4.6, 6.0, 2.8, BG_CARD)
tb(s, 7.0, 4.7, 5.6, 0.4, "Alertmanager", 22, ORANGE, True)
bullets(s, 7.0, 5.2, 5.6, 2.0, [
    "  monitoring/alertmanager/alertmanager.yml",
    "  Routes alerts by severity label",
    "  Grouping: by alertname, service",
    "  Group wait: 10s, group interval: 5m",
    "  Repeat interval: 4h",
    "  Default receiver: webhook or email",
    "  UI: http://localhost:9093",
], 13)

# =====================================================================
# SLIDE 4 -- Loki + Grafana Alloy
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Loki + Grafana Alloy", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Log aggregation with Docker auto-discovery and pipeline processing", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 6.0, 3.0, BG_CARD)
tb(s, 0.7, 1.6, 5.6, 0.4, "Grafana Alloy -- Log Collector", 22, TEAL, True)
bullets(s, 0.7, 2.1, 5.6, 2.2, [
    "  monitoring/alloy/config.alloy",
    "  Docker auto-discovery: discovers all containers",
    "  Labels extracted automatically:",
    "    container_name, compose_service, compose_project",
    "  Pipeline stages:",
    "    1. docker {} -- parse Docker JSON log format",
    "    2. labels {} -- extract container metadata",
    "    3. Forward to Loki push endpoint",
    "  No per-container configuration needed",
], 13)

card(s, 6.8, 1.5, 6.0, 3.0, BG_CARD)
tb(s, 7.0, 1.6, 5.6, 0.4, "Loki -- Log Storage & Query", 22, PURPLE, True)
bullets(s, 7.0, 2.1, 5.6, 2.2, [
    "  monitoring/loki/loki.yml",
    "  Storage: local filesystem (/loki/chunks)",
    "  Retention: 168h (7 days)",
    "  Port: 3100 (internal), not exposed externally",
    "  Query via Grafana datasource",
    "  LogQL examples:",
    '    {compose_service="a2a-server"} |= "error"',
    '    {compose_service=~"a2a.*|mcp.*"} | json',
], 13)

card(s, 0.5, 4.8, 12.3, 2.4, BG_CARD)
tb(s, 0.7, 4.9, 11.9, 0.4, "Log Flow Pipeline", 22, YELLOW, True)

# Pipeline flow as boxes
card(s, 0.8, 5.5, 2.3, 1.0, RGBColor(0x2A, 0x2A, 0x55))
tb(s, 0.8, 5.6, 2.3, 0.4, "Docker Containers", 13, WHITE, True, PP_ALIGN.CENTER)
tb(s, 0.8, 5.95, 2.3, 0.3, "stdout/stderr logs", 11, GRAY, False, PP_ALIGN.CENTER)

tb(s, 3.2, 5.9, 0.6, 0.3, ">>>", 18, ACCENT_LIGHT, True, PP_ALIGN.CENTER)

card(s, 3.9, 5.5, 2.3, 1.0, RGBColor(0x2A, 0x35, 0x2A))
tb(s, 3.9, 5.6, 2.3, 0.4, "Alloy Discovery", 13, TEAL, True, PP_ALIGN.CENTER)
tb(s, 3.9, 5.95, 2.3, 0.3, "Auto-find + label", 11, GRAY, False, PP_ALIGN.CENTER)

tb(s, 6.3, 5.9, 0.6, 0.3, ">>>", 18, ACCENT_LIGHT, True, PP_ALIGN.CENTER)

card(s, 7.0, 5.5, 2.3, 1.0, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 7.0, 5.6, 2.3, 0.4, "Alloy Pipeline", 13, PURPLE, True, PP_ALIGN.CENTER)
tb(s, 7.0, 5.95, 2.3, 0.3, "Parse + enrich", 11, GRAY, False, PP_ALIGN.CENTER)

tb(s, 9.4, 5.9, 0.6, 0.3, ">>>", 18, ACCENT_LIGHT, True, PP_ALIGN.CENTER)

card(s, 10.1, 5.5, 2.3, 1.0, RGBColor(0x1A, 0x30, 0x55))
tb(s, 10.1, 5.6, 2.3, 0.4, "Loki Storage", 13, BLUE, True, PP_ALIGN.CENTER)
tb(s, 10.1, 5.95, 2.3, 0.3, "Index + query", 11, GRAY, False, PP_ALIGN.CENTER)

# =====================================================================
# SLIDE 5 -- Grafana Dashboards
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Grafana Dashboards", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Five auto-provisioned dashboards covering all aspects of the stack", 18, ACCENT_LIGHT)

# Dashboard 1
card(s, 0.5, 1.5, 5.9, 2.2, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 5.5, 0.4, "1. Service Health Overview", 20, BLUE, True)
bullets(s, 0.7, 2.1, 5.5, 1.5, [
    "  Blackbox probe results for all services",
    "  Up/down status panels with color indicators",
    "  Response time trends per service",
    "  Overall availability percentage",
], 13)

# Dashboard 2
card(s, 6.7, 1.5, 5.9, 2.2, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 6.9, 1.6, 5.5, 0.4, "2. A2A Server Metrics", 20, PURPLE, True)
bullets(s, 6.9, 2.1, 5.5, 1.5, [
    "  Request rate, error rate, latency histograms",
    "  Requests by endpoint and status code",
    "  Active agent count, task throughput",
    "  Ollama inference time distribution",
], 13)

# Dashboard 3
card(s, 0.5, 3.9, 3.8, 2.5, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 0.7, 4.0, 3.4, 0.4, "3. LLM Performance", 20, GREEN, True)
bullets(s, 0.7, 4.5, 3.4, 1.8, [
    "  Token usage (input/output)",
    "  Model inference latency",
    "  Request volume over time",
    "  Error rates by model",
], 13)

# Dashboard 4
card(s, 4.6, 3.9, 3.8, 2.5, RGBColor(0x35, 0x2A, 0x1A))
tb(s, 4.8, 4.0, 3.4, 0.4, "4. SLO Dashboard", 20, ORANGE, True)
bullets(s, 4.8, 4.5, 3.4, 1.8, [
    "  Availability vs 99.5% target",
    "  P95 latency vs 2s target",
    "  Error budget remaining %",
    "  Burn rate alerts status",
], 13)

# Dashboard 5
card(s, 8.7, 3.9, 3.8, 2.5, RGBColor(0x2A, 0x2A, 0x55))
tb(s, 8.9, 4.0, 3.4, 0.4, "5. Container Logs", 20, YELLOW, True)
bullets(s, 8.9, 4.5, 3.4, 1.8, [
    "  Live log stream from Loki",
    "  Filter by service name",
    "  Search for errors/warnings",
    "  JSON log parsing",
], 13)

card(s, 0.5, 6.6, 12.3, 0.6, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 6.65, 12, 0.3, "All dashboards auto-provisioned via monitoring/grafana/provisioning/ -- no manual import needed", 14, GRAY, False, PP_ALIGN.CENTER)

# =====================================================================
# SLIDE 6 -- Application Metrics
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Application Metrics", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "A2A and MCP servers expose /metrics endpoints for Prometheus scraping", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 6.0, 3.0, BG_CARD)
tb(s, 0.7, 1.6, 5.6, 0.4, "HTTP Request Metrics", 22, BLUE, True)
bullets(s, 0.7, 2.1, 5.6, 2.2, [
    "  http_requests_total{method, endpoint, status}",
    "    Counter -- total requests by method/path/status",
    "  http_request_duration_seconds{method, endpoint}",
    "    Histogram -- latency distribution",
    "    Buckets: 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10",
    "  http_requests_in_progress",
    "    Gauge -- currently active requests",
], 13)

card(s, 6.8, 1.5, 6.0, 3.0, BG_CARD)
tb(s, 7.0, 1.6, 5.6, 0.4, "LLM / Business Metrics", 22, GREEN, True)
bullets(s, 7.0, 2.1, 5.6, 2.2, [
    "  llm_requests_total{model, provider}",
    "    Counter -- LLM inference calls",
    "  llm_request_duration_seconds{model}",
    "    Histogram -- model response time",
    "  llm_tokens_total{model, type}",
    "    Counter -- tokens used (input/output)",
    "  a2a_tasks_total{agent, status}",
    "    Counter -- task completions/failures",
], 13)

card(s, 0.5, 4.8, 6.0, 2.4, BG_CARD)
tb(s, 0.7, 4.9, 5.6, 0.4, "OTEL Instrumentation", 22, PURPLE, True)
bullets(s, 0.7, 5.4, 5.6, 1.7, [
    "  prometheus_client Python library",
    "  Middleware wraps every FastAPI request",
    "  Labels auto-populated from request context",
    "  Custom metrics registered at startup",
    "  /metrics endpoint serves Prometheus format",
], 13)

card(s, 6.8, 4.8, 6.0, 2.4, BG_CARD)
tb(s, 7.0, 4.9, 5.6, 0.4, "Example PromQL Queries", 22, YELLOW, True)
bullets(s, 7.0, 5.4, 5.6, 1.7, [
    "  Request rate: rate(http_requests_total[5m])",
    "  P95 latency: histogram_quantile(0.95,",
    "    rate(http_request_duration_seconds_bucket[5m]))",
    "  Error rate: rate(http_requests_total{status=~'5..'}[5m])",
    "    / rate(http_requests_total[5m])",
], 13)

# =====================================================================
# SLIDE 7 -- Langfuse Tracing
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Langfuse Tracing", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "@observe decorator creates hierarchical trace trees for every operation", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 6.0, 3.0, BG_CARD)
tb(s, 0.7, 1.6, 5.6, 0.4, "@observe Decorator", 22, ORANGE, True)
bullets(s, 0.7, 2.1, 5.6, 2.2, [
    "  from langfuse.decorators import observe, langfuse_context",
    "",
    "  @observe(name='my-operation')",
    "  def my_function(input_text):",
    "      # Automatically creates a span",
    "      # Nested @observe calls become child spans",
    "      langfuse_context.update_current_trace(",
    "          tags=['a2a-server'], metadata={...})",
    "      return result",
], 13)

card(s, 6.8, 1.5, 6.0, 3.0, BG_CARD)
tb(s, 7.0, 1.6, 5.6, 0.4, "Span Types", 22, BLUE, True)
bullets(s, 7.0, 2.1, 5.6, 2.2, [
    "  TRACE: Root span, one per request/lab run",
    "  SPAN: Generic child span (@observe function)",
    "  GENERATION: LLM call with model, tokens, cost",
    "  EVENT: Point-in-time markers (errors, decisions)",
    "",
    "  Hierarchy example:",
    "    TRACE: a2a-task",
    "      SPAN: search-kb > SPAN: call-ollama",
    "        GENERATION: ollama-chat (model, tokens)",
], 13)

card(s, 0.5, 4.8, 6.0, 2.4, BG_CARD)
tb(s, 0.7, 4.9, 5.6, 0.4, "Trace Metadata", 22, GREEN, True)
bullets(s, 0.7, 5.4, 5.6, 1.7, [
    "  Tags: lab-12, a2a-server, pydantic-ai, etc.",
    "  Session ID: groups related traces together",
    "  User ID: identifies the calling user/agent",
    "  Metadata: arbitrary dict (model, provider, config)",
    "  Input/Output: captured automatically or manually set",
], 13)

card(s, 6.8, 4.8, 6.0, 2.4, BG_CARD)
tb(s, 7.0, 4.9, 5.6, 0.4, "Scoring System", 22, YELLOW, True)
bullets(s, 7.0, 5.4, 5.6, 1.7, [
    "  langfuse_context.score_current_trace(",
    "      name='quality', value=0.85)",
    "  Score types: numeric (0-1), boolean, categorical",
    "  Applied to traces or individual spans",
    "  Drives dashboards and evaluation analytics",
], 13)

# =====================================================================
# SLIDE 8 -- Online Evaluations
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Online Evaluations", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Async LLM-as-judge pipeline evaluates traces on three quality dimensions", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 4.0, 3.0, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 3.6, 0.4, "Relevance", 22, BLUE, True, PP_ALIGN.CENTER)
tb(s, 0.7, 2.1, 3.6, 0.3, "Score: 0.0 - 1.0", 14, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 0.7, 2.5, 3.6, 1.8, [
    "  Does the response address",
    "  the user's actual question?",
    "  Penalizes off-topic answers",
    "  and hallucinated requirements",
    "  Weight: 40% of final score",
], 13)

card(s, 4.7, 1.5, 4.0, 3.0, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 4.9, 1.6, 3.6, 0.4, "Faithfulness", 22, PURPLE, True, PP_ALIGN.CENTER)
tb(s, 4.9, 2.1, 3.6, 0.3, "Score: 0.0 - 1.0", 14, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 4.9, 2.5, 3.6, 1.8, [
    "  Is the response grounded in",
    "  the provided context/KB docs?",
    "  Catches fabricated facts",
    "  and unsupported claims",
    "  Weight: 35% of final score",
], 13)

card(s, 8.9, 1.5, 3.9, 3.0, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 9.1, 1.6, 3.5, 0.4, "Helpfulness", 22, GREEN, True, PP_ALIGN.CENTER)
tb(s, 9.1, 2.1, 3.5, 0.3, "Score: 0.0 - 1.0", 14, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 9.1, 2.5, 3.5, 1.8, [
    "  Is the response actionable",
    "  and well-structured?",
    "  Rewards clear explanations",
    "  and practical guidance",
    "  Weight: 25% of final score",
], 13)

card(s, 0.5, 4.8, 6.0, 2.4, BG_CARD)
tb(s, 0.7, 4.9, 5.6, 0.4, "Evaluation Pipeline", 22, ORANGE, True)
bullets(s, 0.7, 5.4, 5.6, 1.7, [
    "  1. Trace completes in Langfuse",
    "  2. Async evaluator picks up trace (sampling: configurable %)",
    "  3. LLM judge scores on each dimension with reasoning",
    "  4. Scores written back to Langfuse via score_trace()",
    "  5. Results visible in Langfuse dashboard analytics",
], 13)

card(s, 6.8, 4.8, 6.0, 2.4, BG_CARD)
tb(s, 7.0, 4.9, 5.6, 0.4, "Configuration", 22, YELLOW, True)
bullets(s, 7.0, 5.4, 5.6, 1.7, [
    "  Judge model: configurable (Ollama or cloud LLM)",
    "  Sampling rate: % of traces evaluated (cost control)",
    "  Evaluation prompts: structured rubrics per dimension",
    "  Score names: relevance, faithfulness, helpfulness",
    "  Async: does not block the original request",
], 13)

# =====================================================================
# SLIDE 9 -- Guardrail Evaluations
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Guardrail Evaluations", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Safety checks on inputs and outputs: PII, toxicity, hallucination, prompt injection", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 3.0, 3.2, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 2.6, 0.4, "PII Detection", 20, BLUE, True, PP_ALIGN.CENTER)
bullets(s, 0.7, 2.1, 2.6, 2.4, [
    "  Scans for personal data:",
    "    Email addresses",
    "    Phone numbers",
    "    Credit card numbers",
    "    SSN / ID numbers",
    "  Score: pii-detected",
    "  Action: flag or redact",
], 13)

card(s, 3.7, 1.5, 3.0, 3.2, RGBColor(0x45, 0x1A, 0x1A))
tb(s, 3.9, 1.6, 2.6, 0.4, "Toxicity", 20, RED_LIGHT, True, PP_ALIGN.CENTER)
bullets(s, 3.9, 2.1, 2.6, 2.4, [
    "  Detects harmful content:",
    "    Hate speech",
    "    Threats / violence",
    "    Profanity",
    "    Harassment",
    "  Score: toxicity-score",
    "  Threshold: configurable",
], 13)

card(s, 6.9, 1.5, 3.0, 3.2, RGBColor(0x35, 0x2A, 0x1A))
tb(s, 7.1, 1.6, 2.6, 0.4, "Hallucination", 20, ORANGE, True, PP_ALIGN.CENTER)
bullets(s, 7.1, 2.1, 2.6, 2.4, [
    "  Checks output against",
    "  provided context:",
    "    Unsupported claims",
    "    Fabricated references",
    "    Contradictions",
    "  Score: hallucination",
    "  Boolean: pass/fail",
], 13)

card(s, 10.1, 1.5, 2.8, 3.2, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 10.3, 1.6, 2.4, 0.4, "Prompt Injection", 18, PURPLE, True, PP_ALIGN.CENTER)
bullets(s, 10.3, 2.1, 2.4, 2.4, [
    "  Detects attempts to",
    "  override instructions:",
    "    Ignore previous",
    "    System prompt leak",
    "    Role-play attacks",
    "  Score: injection-risk",
    "  Boolean: pass/fail",
], 13)

card(s, 0.5, 5.0, 12.3, 2.2, BG_CARD)
tb(s, 0.7, 5.1, 11.9, 0.4, "Guardrail Pipeline Integration", 22, GREEN, True)
bullets(s, 0.7, 5.6, 11.9, 1.5, [
    "  Pre-LLM (input guardrails): PII detection + prompt injection check run BEFORE sending to model",
    "  Post-LLM (output guardrails): Toxicity + hallucination check run AFTER model responds",
    "  All scores recorded on the Langfuse trace -- visible in trace detail view and analytics dashboards",
    "  Failed guardrails can trigger alerts via Prometheus metrics (guardrail_failures_total counter)",
], 14)

# =====================================================================
# SLIDE 10 -- SLOs & Error Budgets
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "SLOs & Error Budgets", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Service Level Objectives define reliability targets with measurable error budgets", 18, ACCENT_LIGHT)

# SLO 1 - Availability
card(s, 0.5, 1.5, 3.9, 3.0, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 0.7, 1.6, 3.5, 0.4, "Availability SLO", 22, GREEN, True, PP_ALIGN.CENTER)
tb(s, 0.7, 2.1, 3.5, 0.3, "Target: 99.5%", 18, WHITE, True, PP_ALIGN.CENTER)
bullets(s, 0.7, 2.5, 3.5, 1.8, [
    "  SLI: probe_success from",
    "    Blackbox Exporter",
    "  Window: 30 days rolling",
    "  Budget: 3.6 hours/month",
    "  Alert at: < 50% remaining",
    "  Measured per service",
], 13)

# SLO 2 - Latency
card(s, 4.7, 1.5, 3.9, 3.0, RGBColor(0x1A, 0x30, 0x55))
tb(s, 4.9, 1.6, 3.5, 0.4, "Latency SLO", 22, BLUE, True, PP_ALIGN.CENTER)
tb(s, 4.9, 2.1, 3.5, 0.3, "Target: P95 < 2s", 18, WHITE, True, PP_ALIGN.CENTER)
bullets(s, 4.9, 2.5, 3.5, 1.8, [
    "  SLI: http_request_duration",
    "    _seconds histogram",
    "  Excludes LLM inference time",
    "  Budget: 5% of requests can",
    "    exceed 2s threshold",
    "  Separate from Ollama latency",
], 13)

# SLO 3 - Error Rate
card(s, 8.9, 1.5, 3.9, 3.0, RGBColor(0x45, 0x1A, 0x1A))
tb(s, 9.1, 1.6, 3.5, 0.4, "Error Rate SLO", 22, RED_LIGHT, True, PP_ALIGN.CENTER)
tb(s, 9.1, 2.1, 3.5, 0.3, "Target: < 0.5% 5xx", 18, WHITE, True, PP_ALIGN.CENTER)
bullets(s, 9.1, 2.5, 3.5, 1.8, [
    "  SLI: http_requests_total",
    "    {status=~'5..'} / total",
    "  Window: 30 days rolling",
    "  Budget: 0.5% of all requests",
    "  Alert: > 5% 5xx over 5m",
    "  Excludes client errors (4xx)",
], 13)

card(s, 0.5, 4.8, 12.3, 2.4, BG_CARD)
tb(s, 0.7, 4.9, 11.9, 0.4, "Error Budget Calculation & Burn Rate", 22, YELLOW, True)
bullets(s, 0.7, 5.4, 5.6, 1.7, [
    "  Error Budget = 1 - SLO target",
    "  For 99.5%: budget = 0.5% = 3.6h / 30 days",
    "  Remaining = budget - consumed errors",
    "  Expressed as percentage: (remaining / total) * 100",
    "  Grafana SLO dashboard tracks this in real time",
], 13)

bullets(s, 6.8, 5.4, 5.6, 1.7, [
    "  Burn Rate Alerts (multi-window):",
    "  Fast burn: > 14x rate over 1h  (page immediately)",
    "  Medium burn: > 6x rate over 6h  (notify team)",
    "  Slow burn: > 3x rate over 24h  (review next day)",
    "  Ensures budget is not silently depleted",
], 13)

# =====================================================================
# SLIDE 11 -- Multi-Provider LLM Monitoring
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Multi-Provider LLM Monitoring", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Monitor performance across Ollama, Azure, GCP, and AWS providers", 18, ACCENT_LIGHT)

# Provider cards
card(s, 0.5, 1.5, 3.0, 2.8, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 0.7, 1.6, 2.6, 0.4, "Ollama (Local)", 20, GREEN, True, PP_ALIGN.CENTER)
bullets(s, 0.7, 2.1, 2.6, 2.0, [
    "  Default provider",
    "  Models: gemma4:e2b",
    "  Port: 11434",
    "  Latency: 2-15s typical",
    "  Cost: $0 (local GPU)",
    "  Tracing via @observe",
], 13)

card(s, 3.7, 1.5, 3.0, 2.8, RGBColor(0x1A, 0x30, 0x55))
tb(s, 3.9, 1.6, 2.6, 0.4, "Azure OpenAI", 20, BLUE, True, PP_ALIGN.CENTER)
bullets(s, 3.9, 2.1, 2.6, 2.0, [
    "  Cloud provider option",
    "  Models: GPT-4o, GPT-4",
    "  Endpoint: Azure portal",
    "  Latency: 1-5s typical",
    "  Cost: per-token billing",
    "  API key in .env",
], 13)

card(s, 6.9, 1.5, 3.0, 2.8, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 7.1, 1.6, 2.6, 0.4, "GCP Vertex AI", 20, PURPLE, True, PP_ALIGN.CENTER)
bullets(s, 7.1, 2.1, 2.6, 2.0, [
    "  Cloud provider option",
    "  Models: Gemini Pro",
    "  Endpoint: Vertex API",
    "  Latency: 1-4s typical",
    "  Cost: per-token billing",
    "  Service account auth",
], 13)

card(s, 10.1, 1.5, 2.8, 2.8, RGBColor(0x35, 0x2A, 0x1A))
tb(s, 10.3, 1.6, 2.4, 0.4, "AWS Bedrock", 20, ORANGE, True, PP_ALIGN.CENTER)
bullets(s, 10.3, 2.1, 2.4, 2.0, [
    "  Cloud provider option",
    "  Models: Claude, Titan",
    "  Endpoint: Bedrock",
    "  Latency: 1-6s typical",
    "  Cost: per-token",
    "  IAM role auth",
], 13)

card(s, 0.5, 4.6, 6.0, 2.6, BG_CARD)
tb(s, 0.7, 4.7, 5.6, 0.4, "Provider Switching", 22, TEAL, True)
bullets(s, 0.7, 5.2, 5.6, 1.9, [
    "  Configured via environment variables:",
    "    LLM_PROVIDER=ollama|azure|gcp|aws",
    "    OLLAMA_BASE_URL, AZURE_OPENAI_ENDPOINT, etc.",
    "  Switch at deploy time -- no code changes needed",
    "  All providers expose same interface to the app",
    "  Langfuse traces include provider + model metadata",
], 13)

card(s, 6.8, 4.6, 6.0, 2.6, BG_CARD)
tb(s, 7.0, 4.7, 5.6, 0.4, "Cross-Provider Monitoring", 22, YELLOW, True)
bullets(s, 7.0, 5.2, 5.6, 1.9, [
    "  Prometheus metrics tagged by {provider, model}",
    "  Compare latency distributions across providers",
    "  Track cost per provider in Langfuse (token pricing)",
    "  Alert on provider-specific error spikes",
    "  Grafana dashboard: filter panels by provider label",
    "  Enables data-driven provider selection decisions",
], 13)

# =====================================================================
# SLIDE 12 -- Summary & Resources
# =====================================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Summary & Resources", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Quick reference for the complete observability stack", 18, ACCENT_LIGHT)

card(s, 0.5, 1.5, 6.0, 2.6, BG_CARD)
tb(s, 0.7, 1.6, 5.6, 0.4, "Service URLs", 22, BLUE, True)
bullets(s, 0.7, 2.1, 5.6, 1.9, [
    "  Langfuse:       http://localhost:3000",
    "  Grafana:        http://localhost:3001",
    "  Prometheus:     http://localhost:9090",
    "  Alertmanager:   http://localhost:9093",
    "  A2A Server:     http://localhost:8003",
    "  MCP Server:     http://localhost:8001",
], 13)

card(s, 6.8, 1.5, 6.0, 2.6, BG_CARD)
tb(s, 7.0, 1.6, 5.6, 0.4, "Key Commands", 22, GREEN, True)
bullets(s, 7.0, 2.1, 5.6, 1.9, [
    "  docker compose up -d              (start all services)",
    "  docker compose logs -f a2a-server (tail server logs)",
    "  curl localhost:8003/metrics        (check app metrics)",
    "  curl localhost:8003/health         (health check)",
    "  docker compose restart prometheus  (reload config)",
], 13)

card(s, 0.5, 4.4, 6.0, 2.8, BG_CARD)
tb(s, 0.7, 4.5, 5.6, 0.4, "What to Check First", 22, YELLOW, True)
bullets(s, 0.7, 5.0, 5.6, 2.0, [
    "  1. Grafana Service Health dashboard -- are all services up?",
    "  2. Langfuse traces -- are requests being traced?",
    "  3. Prometheus targets page -- all scrape targets healthy?",
    "  4. Grafana SLO dashboard -- error budget status?",
    "  5. Alertmanager -- any firing alerts?",
    "  6. Container logs in Grafana -- any errors in Loki?",
], 13)

card(s, 6.8, 4.4, 6.0, 2.8, BG_CARD)
tb(s, 7.0, 4.5, 5.6, 0.4, "Configuration Files", 22, ORANGE, True)
bullets(s, 7.0, 5.0, 5.6, 2.0, [
    "  monitoring/prometheus/prometheus.yml    (scrape config)",
    "  monitoring/prometheus/alert_rules.yml   (alert rules)",
    "  monitoring/alertmanager/alertmanager.yml (routing)",
    "  monitoring/grafana/provisioning/        (dashboards)",
    "  monitoring/loki/loki.yml                (log storage)",
    "  monitoring/alloy/config.alloy           (log collection)",
    "  monitoring/blackbox/blackbox.yml        (health probes)",
], 13)

# =====================================================================
ROOT = Path(__file__).resolve().parent.parent
out = str(ROOT / "langfuse-observability-stack.pptx")
prs.save(out)
print(f"Presentation saved to: {out}")
