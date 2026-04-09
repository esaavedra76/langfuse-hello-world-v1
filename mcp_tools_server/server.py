"""
MCP Tools Server — Research Assistant Tools (FastMCP)

Exposes three general-purpose research tools over streamable HTTP:
calculator, knowledge_lookup, and text_analyzer.

Run locally:  python server.py
Docker:       Built and started via docker-compose (mcp-tools-server service)
Transport:    Streamable HTTP on port 8002
"""

import os
import json
import time
import logging
from starlette.requests import Request
from starlette.responses import JSONResponse, HTMLResponse
from fastmcp import FastMCP

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("mcp-tools")

mcp = FastMCP("research-tools-server")

# ── Knowledge base ───────────────────────────────────────────────────────

KNOWLEDGE_BASE = {
    "python": "Python was created by Guido van Rossum in 1991. It emphasizes code readability with significant whitespace.",
    "rust": "Rust is a systems programming language focused on safety and performance. It was first released in 2015 by Mozilla.",
    "docker": "Docker is a platform for containerized applications. It uses OS-level virtualization to deliver software in containers.",
    "kubernetes": "Kubernetes (K8s) is an open-source container orchestration platform originally developed by Google.",
    "langfuse": "Langfuse is an open-source LLM observability platform supporting traces, scores, prompts, and experiments.",
}

# ── Tool 1: calculator ──────────────────────────────────────────────────

@mcp.tool()
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Input should be a Python math expression like '15/100 * 2500' or '42 * 17'.

    Args:
        expression: A Python math expression to evaluate.

    Returns:
        The result of the calculation or an error message.
    """
    t0 = time.perf_counter()
    log.info("calculator | expression=%r", expression)
    try:
        allowed = {"abs": abs, "round": round, "min": min, "max": max, "pow": pow}
        result = eval(expression, {"__builtins__": {}}, allowed)
        log.info("calculator | result=%s | %.1fms", result, (time.perf_counter() - t0) * 1000)
        return f"Result: {result}"
    except Exception as e:
        log.warning("calculator | error: %s | %.1fms", e, (time.perf_counter() - t0) * 1000)
        return f"Error: {e}"


# ── Tool 2: knowledge_lookup ────────────────────────────────────────────

@mcp.tool()
def knowledge_lookup(topic: str) -> str:
    """Look up information about a technology topic. Available topics: python, rust, docker, kubernetes, langfuse.

    Args:
        topic: The technology topic to look up.

    Returns:
        Information about the topic or available topics if not found.
    """
    t0 = time.perf_counter()
    log.info("knowledge_lookup | topic=%r", topic)
    topic = topic.lower().strip()
    if topic in KNOWLEDGE_BASE:
        log.info("knowledge_lookup | found %r (%d chars) | %.1fms", topic, len(KNOWLEDGE_BASE[topic]), (time.perf_counter() - t0) * 1000)
        return KNOWLEDGE_BASE[topic]
    log.warning("knowledge_lookup | not found: %r | %.1fms", topic, (time.perf_counter() - t0) * 1000)
    return f"No information found for '{topic}'. Available: {', '.join(KNOWLEDGE_BASE.keys())}"


# ── Tool 3: text_analyzer ──────────────────────────────────────────────

@mcp.tool()
def text_analyzer(text: str, metric: str) -> str:
    """Analyze text. metric can be: 'words' (word count), 'chars' (character count), 'sentences' (sentence count), 'keywords' (extract key terms).

    Args:
        text: The text to analyze.
        metric: The metric to compute: words, chars, sentences, or keywords.

    Returns:
        The requested text metric.
    """
    t0 = time.perf_counter()
    log.info("text_analyzer | metric=%r text_len=%d", metric, len(text))
    metric = metric.lower()
    if metric == "words":
        result = f"Word count: {len(text.split())}"
    elif metric == "chars":
        result = f"Character count: {len(text)}"
    elif metric == "sentences":
        result = f"Sentence count: {text.count('.') + text.count('!') + text.count('?')}"
    elif metric == "keywords":
        words = text.lower().split()
        keywords = [w for w in set(words) if len(w) > 4 and words.count(w) <= 2]
        result = f"Keywords: {', '.join(sorted(keywords)[:10])}"
    else:
        log.warning("text_analyzer | unknown metric %r | %.1fms", metric, (time.perf_counter() - t0) * 1000)
        return f"Unknown metric '{metric}'. Use: words, chars, sentences, keywords"
    log.info("text_analyzer | %s | %.1fms", result, (time.perf_counter() - t0) * 1000)
    return result


# =============================================================================
# OpenAPI spec
# =============================================================================

OPENAPI_SPEC = {
    "openapi": "3.1.0",
    "info": {
        "title": "Research Tools MCP Server",
        "version": "1.0.0",
        "description": (
            "MCP server exposing general-purpose research tools.\n\n"
            "**Transport:** MCP Streamable HTTP at `/mcp`\n\n"
            "Clients connect using an MCP SDK. The paths below describe each "
            "tool's semantics, not REST endpoints."
        ),
    },
    "servers": [{"url": "http://localhost:8002", "description": "Local Docker"}],
    "paths": {
        "/tool/calculator": {
            "post": {
                "operationId": "calculator",
                "summary": "Evaluate a mathematical expression",
                "description": "Evaluates a Python math expression. Supports abs, round, min, max, pow.",
                "requestBody": {"required": True, "content": {"application/json": {"schema": {
                    "type": "object",
                    "required": ["expression"],
                    "properties": {"expression": {"type": "string", "example": "15/100 * 2500"}},
                }}}},
                "responses": {"200": {"description": "Calculation result", "content": {"application/json": {"schema": {"type": "string", "example": "Result: 375.0"}}}}},
            },
        },
        "/tool/knowledge_lookup": {
            "post": {
                "operationId": "knowledge_lookup",
                "summary": "Look up a technology topic",
                "description": "Returns information about a technology topic from the built-in knowledge base.",
                "requestBody": {"required": True, "content": {"application/json": {"schema": {
                    "type": "object",
                    "required": ["topic"],
                    "properties": {"topic": {"type": "string", "enum": ["python", "rust", "docker", "kubernetes", "langfuse"]}},
                }}}},
                "responses": {"200": {"description": "Topic information", "content": {"application/json": {"schema": {"type": "string"}}}}},
            },
        },
        "/tool/text_analyzer": {
            "post": {
                "operationId": "text_analyzer",
                "summary": "Analyze text metrics",
                "description": "Computes a text metric: word count, character count, sentence count, or keyword extraction.",
                "requestBody": {"required": True, "content": {"application/json": {"schema": {
                    "type": "object",
                    "required": ["text", "metric"],
                    "properties": {
                        "text": {"type": "string", "example": "Python was created by Guido van Rossum in 1991."},
                        "metric": {"type": "string", "enum": ["words", "chars", "sentences", "keywords"]},
                    },
                }}}},
                "responses": {"200": {"description": "Text analysis result", "content": {"application/json": {"schema": {"type": "string", "example": "Word count: 9"}}}}},
            },
        },
    },
}


@mcp.custom_route("/openapi.json", methods=["GET"])
async def openapi_json(request: Request) -> JSONResponse:
    return JSONResponse(OPENAPI_SPEC)


@mcp.custom_route("/docs", methods=["GET"])
async def swagger_ui(request: Request) -> HTMLResponse:
    return HTMLResponse("""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Research Tools MCP Server -- API Docs</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css">
</head>
<body>
  <div id="swagger-ui"></div>
  <script src="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
  <script>
    SwaggerUIBundle({
      url: '/openapi.json',
      dom_id: '#swagger-ui',
      presets: [SwaggerUIBundle.presets.apis, SwaggerUIBundle.SwaggerUIStandalonePreset],
      layout: 'BaseLayout',
    });
  </script>
</body>
</html>""")


# =============================================================================
# Entrypoint
# =============================================================================

if __name__ == "__main__":
    port = int(os.getenv("MCP_PORT", "8002"))
    print(f"[mcp] Starting Research Tools MCP server on port {port}...")
    mcp.run(transport="streamable-http", host="0.0.0.0", port=port)
