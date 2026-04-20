#!/usr/bin/env python3
"""Generate the Agentic Architecture Labs presentation."""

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
tb(s, 1, 1.2, 11.3, 1, "Agentic Architecture Labs", 44, WHITE, True, PP_ALIGN.CENTER)
tb(s, 1, 2.5, 11.3, 0.8, "14 Patterns  x  4 Frameworks  x  Langfuse Monitoring", 26, ACCENT_LIGHT, False, PP_ALIGN.CENTER)
tb(s, 1, 3.8, 11.3, 0.5, "Pydantic AI 1.76  |  LangGraph 1.1  |  smolagents 1.22  |  Google ADK 1.31  |  Langfuse SDK 4.0", 18, GRAY, False, PP_ALIGN.CENTER)
tb(s, 1, 5.0, 11.3, 0.5, "145 runnable lab scripts (56 standard + 56 barebone + 32 OCR + 1 MCP server) with full observability", 20, GREEN, False, PP_ALIGN.CENTER)
tb(s, 1, 6.0, 11.3, 0.5, "docs/labs-guide.md  |  docs/guide-pydantic-ai.md  |  docs/guide-langgraph.md  |  docs/guide-smolagents.md  |  docs/guide-adk.md", 14, GRAY, False, PP_ALIGN.CENTER)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 2 — Labs Overview Table
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "14 Architecture Pattern Labs", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Each lab: same use case, 4 implementations + OCR variants for labs 01-04, full Langfuse traces + scores", 18, ACCENT_LIGHT)

labs = [
    ("01", "Pipeline Chain", "Customer feedback: extract > classify > summarize", "Per-stage timing, validation gates", "pipeline-chain"),
    ("02", "Router", "Support tickets: technical / billing / general", "Routing accuracy (BOOLEAN)", "router"),
    ("03", "Parallelization", "Product review: 3 parallel analyzers + aggregator", "Sibling span latency comparison", "parallel-analysis"),
    ("04", "Eval-Optimizer", "Tech Q&A: generate > evaluate > refine loop", "Quality progression per iteration", "eval-opt-loop"),
    ("05", "Tool Use", "Research assistant: calculator, lookup, analyzer", "Tool selection & execution spans", "tool-use-agent"),
    ("06", "ReAct Agent", "Fact verification: think > act > observe cycle", "Iteration count, reasoning depth", "react-agent"),
    ("07", "Planning Agent", "Tech research: plan steps, execute each", "Plan completion ratio, per-step", "planning-agent"),
    ("08", "RAG Agent", "Knowledge base Q&A with citations", "Retrieval relevance, groundedness", "rag-pipeline"),
    ("09", "Tool Calling + MCP", "Multi-domain tool orchestration (8 tools)", "Tool selection, chaining, MCP", "tool-calling-mcp"),
    ("10", "RAG + Reranking", "Multi-strategy retrieval + LLM reranking", "Rerank scores, RRF fusion", "rag-rerank"),
    ("11", "GraphRAG", "Knowledge graph retrieval + traversal", "Entity extraction, graph connectivity", "graphrag"),
    ("12", "A2A Communication", "Agent-to-Agent specialist routing", "Agent discovery, task routing", "a2a-communication"),
    ("13", "A2A Orchestrator", "Dynamic task decomposition + workers", "Sub-task creation, dispatch", "a2a-orchestrator"),
    ("14", "A2A Debate", "Multi-perspective argumentation + judge", "Argument quality, consensus", "a2a-debate"),
]

# Header
card(s, 0.5, 1.45, 12.3, 0.38, ACCENT)
tb(s, 0.7, 1.46, 0.6, 0.3, "Lab", 11, WHITE, True)
tb(s, 1.4, 1.46, 2.0, 0.3, "Pattern", 11, WHITE, True)
tb(s, 3.5, 1.46, 3.2, 0.3, "Use Case", 11, WHITE, True)
tb(s, 6.9, 1.46, 3.2, 0.3, "Langfuse Focus", 11, WHITE, True)
tb(s, 10.3, 1.46, 2.3, 0.3, "Root Trace", 11, WHITE, True)

for i, (num, pat, uc, lf, trace) in enumerate(labs):
    y = 1.88 + i * 0.34
    bg = BG_CARD if i % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
    card(s, 0.5, y, 12.3, 0.32, bg)
    tb(s, 0.7, y + 0.02, 0.6, 0.3, num, 11, ACCENT_LIGHT, True)
    tb(s, 1.4, y + 0.02, 2.0, 0.3, pat, 11, WHITE, True)
    tb(s, 3.5, y + 0.02, 3.2, 0.3, uc, 10, GRAY)
    tb(s, 6.9, y + 0.02, 3.2, 0.3, lf, 10, GREEN)
    tb(s, 10.3, y + 0.02, 2.3, 0.3, trace, 10, ACCENT_LIGHT)

card(s, 0.5, 6.7, 12.3, 0.5, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 6.72, 12, 0.25, "Run any lab:", 13, YELLOW, True)
tb(s, 0.8, 6.92, 12, 0.25, "Standard: python labs/lab01_.../pydantic_ai_pipeline.py  |  Barebone: python labs/lab01_.../pydantic_ai_pipeline_barebone.py", 11, GRAY)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 3 — Four Frameworks
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Four Frameworks, One Pattern", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Compare how each framework approaches the same architecture pattern", 18, ACCENT_LIGHT)

# Pydantic AI
card(s, 0.3, 1.6, 3.05, 5.0, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.45, 1.7, 2.75, 0.5, "Pydantic AI", 20, BLUE, True, PP_ALIGN.CENTER)
tb(s, 0.45, 2.2, 2.75, 0.3, "v1.84  |  Primary", 11, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 0.45, 2.55, 2.75, 3.9, [
    "  Type-safe run_sync()",
    "  @tool_plain + RunContext",
    "  asyncio.gather() parallelism",
    "  20+ providers",
    "  Pydantic result_type",
    "  OTEL-native Langfuse",
    "  Most transparent",
], 11)

# LangGraph
card(s, 3.45, 1.6, 3.05, 5.0, RGBColor(0x2A, 0x1A, 0x45))
tb(s, 3.6, 1.7, 2.75, 0.5, "LangGraph", 20, PURPLE, True, PP_ALIGN.CENTER)
tb(s, 3.6, 2.2, 2.75, 0.3, "v1.1.8  |  Stateful", 11, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 3.6, 2.55, 2.75, 3.9, [
    "  StateGraph + TypedDict",
    "  Conditional edges",
    "  Cyclic edges for loops",
    "  Fan-out / fan-in",
    "  llm_client (no LC-openai)",
    "  @observe on nodes",
    "  Explicit control flow",
], 11)

# smolagents
card(s, 6.6, 1.6, 3.05, 5.0, RGBColor(0x1A, 0x35, 0x1A))
tb(s, 6.75, 1.7, 2.75, 0.5, "smolagents", 20, TEAL, True, PP_ALIGN.CENTER)
tb(s, 6.75, 2.2, 2.75, 0.3, "v1.24  |  Agent-native", 11, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 6.75, 2.55, 2.75, 3.9, [
    "  ToolCallingAgent orchestrates",
    "  @tool with Args: docstring",
    "  Agent picks tool order",
    "  Native ReAct loop",
    "  OpenAIServerModel (Ollama)",
    "  OTEL-native Langfuse",
    "  ~1000 lines of source",
], 11)

# Google ADK
ORANGE = RGBColor(0xFB, 0xBF, 0x24)
card(s, 9.75, 1.6, 3.05, 5.0, RGBColor(0x35, 0x28, 0x15))
tb(s, 9.9, 1.7, 2.75, 0.5, "Google ADK", 20, ORANGE, True, PP_ALIGN.CENTER)
tb(s, 9.9, 2.2, 2.75, 0.3, "v1.31  |  Production", 11, GRAY, False, PP_ALIGN.CENTER)
bullets(s, 9.9, 2.55, 2.75, 3.9, [
    "  LlmAgent + InMemoryRunner",
    "  LiteLlm prefix routing",
    "  Plain Python tools + Args:",
    "  async run_async() events",
    "  types.Content multimodal",
    "  @observe(as_type='agent')",
    "  OTEL passthrough",
], 11)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 4 — Pydantic AI Deep Dive
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 8, 0.7, "Pydantic AI + Langfuse", 36, WHITE, True)
tb(s, 0.8, 0.9, 11, 0.4, "OTEL-native: agent runs auto-produce spans that Langfuse captures", 18, ACCENT_LIGHT)

tb(s, 0.8, 1.5, 5.5, 0.4, "Model Configuration", 22, BLUE, True)
bullets(s, 0.8, 1.9, 5.8, 2.8, [
    "  from pydantic_ai.models.openai import OpenAIChatModel",
    "  from pydantic_ai.providers.ollama import OllamaProvider",
    "  model = OpenAIChatModel('gemma4:e2b',",
    "      provider=OllamaProvider())",
    "",
    "  # Or use the shared helper:",
    "  from labs._lab_common import get_pydantic_model",
    "  model = get_pydantic_model()  # auto-detects provider",
], 13, GRAY)

tb(s, 7, 1.5, 5.5, 0.4, "Langfuse Tracing", 22, GREEN, True)
bullets(s, 7, 1.9, 5.8, 2.8, [
    "  @observe(name='my-pipeline')",
    "  def pipeline(query):",
    "      result = agent.run_sync(query,",
    "          model_settings=pydantic_model_settings())",
    "      score_trace('quality', 0.9)",
    "      return result.output",
    "",
    "  with propagate_attributes(tags=['lab-01']):",
    "      answer = pipeline('my query')",
], 13, GRAY)

tb(s, 0.8, 4.8, 5.5, 0.4, "Key Patterns in Labs", 22, YELLOW, True)
bullets(s, 0.8, 5.2, 5.8, 2, [
    "  Pipeline: 3 Agent instances, sequential run_sync()",
    "  Router: classifier agent + handler agents",
    "  Parallel: asyncio.gather() on agent.run() (Lab 03)",
    "  Tools: @agent.tool_plain with type hints (Lab 05)",
    "  ReAct: agent loop naturally implements think-act (Lab 06)",
], 13, GRAY)

tb(s, 7, 4.8, 5.5, 0.4, "What Shows in Langfuse", 22, GREEN, True)
bullets(s, 7, 5.2, 5.8, 2, [
    "  Root trace from @observe wrapper",
    "  Agent run as auto-traced child span",
    "  Each LLM call as generation (model + tokens)",
    "  Tool calls as sub-spans with I/O",
    "  Typed observations: agent, tool, retriever, evaluator, chain",
    "  Scores + metadata on root trace",
], 13, GRAY)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 5 — LangGraph Deep Dive
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 8, 0.7, "LangGraph + Langfuse", 36, WHITE, True)
tb(s, 0.8, 0.9, 11, 0.4, "Manual tracing: @observe on every node + traced_llm_call for generations", 18, ACCENT_LIGHT)

tb(s, 0.8, 1.5, 5.5, 0.4, "Graph Construction", 22, PURPLE, True)
bullets(s, 0.8, 1.9, 5.8, 2.8, [
    "  graph = StateGraph(MyState)  # TypedDict",
    "  graph.add_node('extract', extract_fn)",
    "  graph.add_node('classify', classify_fn)",
    "  graph.add_edge(START, 'extract')",
    "  graph.add_edge('extract', 'classify')",
    "  graph.add_edge('classify', END)",
    "  app = graph.compile()",
    "  result = app.invoke({...})",
], 13, GRAY)

tb(s, 7, 1.5, 5.5, 0.4, "LLM Calls (no langchain-openai)", 22, GREEN, True)
bullets(s, 7, 1.9, 5.8, 2.8, [
    "  @observe(name='extract-issues')",
    "  def extract_fn(state):",
    "      content = traced_llm_call([",
    "          {'role': 'system', 'content': SYS},",
    "          {'role': 'user', 'content': state['query']}",
    "      ])",
    "      return {'issues': content}",
    "  # traced_llm_call logs model/tokens to Langfuse",
], 13, GRAY)

tb(s, 0.8, 4.8, 12, 0.4, "Graph Patterns Used in Labs", 22, YELLOW, True)

patterns = [
    ("Sequential", "Lab 01", "add_edge(A, B)", "Pipeline chain"),
    ("Conditional", "Lab 02", "add_conditional_edges()", "Router dispatch"),
    ("Fan-out", "Lab 03", "START > 3 nodes > aggregate", "Parallel analysis"),
    ("Cyclic", "Lab 04", "evaluate > optimize > evaluate", "Eval-opt loop"),
    ("Think-Act", "Lab 06", "think > act > (loop or end)", "ReAct agent"),
    ("Plan-Execute", "Lab 07", "plan > execute (loop) > summarize", "Planning agent"),
    ("Retrieve-Generate", "Lab 08-11", "retrieve > (rerank) > generate", "RAG / GraphRAG"),
    ("Multi-Agent", "Lab 12-14", "discover > route > specialist > synthesize", "A2A patterns"),
]

card(s, 0.5, 5.2, 12.3, 0.3, ACCENT)
tb(s, 0.7, 5.21, 2.0, 0.28, "Pattern", 10, WHITE, True)
tb(s, 2.8, 5.21, 1.0, 0.28, "Lab", 10, WHITE, True)
tb(s, 3.9, 5.21, 4.5, 0.28, "Edge Type", 10, WHITE, True)
tb(s, 8.5, 5.21, 4.0, 0.28, "Use Case", 10, WHITE, True)

for i, (pat, lab, edge, uc) in enumerate(patterns):
    y = 5.52 + i * 0.24
    tb(s, 0.7, y, 2.0, 0.23, pat, 10, WHITE, True)
    tb(s, 2.8, y, 1.0, 0.23, lab, 10, ACCENT_LIGHT)
    tb(s, 3.9, y, 4.5, 0.23, edge, 10, GRAY)
    tb(s, 8.5, y, 4.0, 0.23, uc, 10, GREEN)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 6 — smolagents Deep Dive
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 8, 0.7, "smolagents + Langfuse", 36, WHITE, True)
tb(s, 0.8, 0.9, 11, 0.4, "OTEL-native: ToolCallingAgent auto-traces; @observe adds custom spans", 18, ACCENT_LIGHT)

tb(s, 0.8, 1.5, 5.5, 0.4, "Tool Definition (CRITICAL)", 22, TEAL, True)
bullets(s, 0.8, 1.9, 5.8, 3.0, [
    "  from smolagents import tool",
    "",
    "  @tool",
    "  def calculator(expression: str) -> str:",
    '      """Evaluate a math expression.',
    "",
    "      Args:",
    "          expression: Python math, e.g. '15*2'",
    '      """',
    "      return str(eval(expression, {'__builtins__': {}}))",
    "",
    "  # Args: section is REQUIRED or TypeError!",
], 13, GRAY)

tb(s, 7, 1.5, 5.5, 0.4, "Agent + Langfuse", 22, GREEN, True)
bullets(s, 7, 1.9, 5.8, 3.0, [
    "  model = get_smolagents_model()",
    "  agent = ToolCallingAgent(",
    "      tools=[calculator, search],",
    "      model=model, max_steps=6)",
    "",
    "  @observe(name='tool-use-agent')",
    "  def answer(query):",
    "      result = agent.run(query)",
    "      # Inspect what happened:",
    "      for step in agent.memory.steps:",
    "          if hasattr(step, 'tool_calls'):",
    "              for tc in step.tool_calls:",
    "                  print(tc.name, tc.arguments)",
], 13, GRAY)

tb(s, 0.8, 5.2, 5.5, 0.4, "Natural Patterns", 22, YELLOW, True)
bullets(s, 0.8, 5.6, 5.8, 1.5, [
    "  ReAct: built-in (agent IS a ReAct loop)",
    "  Router: agent picks the right tool by docstring",
    "  Pipeline: tools called in sequence by instruction",
    "  Planning: system prompt instructs plan-first",
], 13, GRAY)

tb(s, 7, 5.2, 5.5, 0.4, "What Shows in Langfuse", 22, GREEN, True)
bullets(s, 7, 5.6, 5.8, 1.5, [
    "  Root trace from @observe",
    "  Agent loop as auto-traced child spans",
    "  Tool calls as sub-spans with I/O",
    "  LLM reasoning + tool calls as generations",
    "  Observation types: agent, tool, retriever, chain",
], 13, GRAY)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 7 — Langfuse Monitoring Across All Labs
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Langfuse Monitoring Across Labs", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "Every lab produces traces with typed observations (agent, tool, retriever, evaluator, chain, generation) and scores", 18, ACCENT_LIGHT)

tb(s, 0.8, 1.5, 5.8, 0.4, "Scoring Summary", 22, YELLOW, True)

scores = [
    ("01", "pipeline-completeness", "NUMERIC", "All stages produced output?"),
    ("02", "routing-accuracy", "BOOLEAN", "Correct handler selected?"),
    ("03", "analysis-completeness", "NUMERIC", "All 3 analyses ran?"),
    ("04", "iteration-N-quality", "NUMERIC", "Quality at each iteration"),
    ("05", "tool-usage / tool-count", "NUMERIC", "Agent used tools?"),
    ("06", "verification-accuracy", "BOOLEAN", "Correct verdict?"),
    ("07", "plan-completion", "NUMERIC", "Steps completed / planned"),
    ("08", "answer-groundedness", "NUMERIC", "Answer grounded in docs?"),
    ("09", "tool-selection", "NUMERIC", "Correct tools selected?"),
    ("10", "rerank-precision", "NUMERIC", "Reranking improved retrieval?"),
    ("11", "graph-connectivity", "NUMERIC", "Graph traversal quality?"),
    ("12", "task-routing", "NUMERIC", "Specialist routing accuracy?"),
    ("13", "decomposition", "NUMERIC", "Sub-tasks well-decomposed?"),
    ("14", "consensus-quality", "NUMERIC", "Debate converged well?"),
]

for i, (lab, score, dtype, desc) in enumerate(scores):
    y = 1.95 + i * 0.32
    bg = BG_CARD if i % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
    card(s, 0.5, y, 6.2, 0.30, bg)
    tb(s, 0.6, y + 0.01, 0.5, 0.28, lab, 10, ACCENT_LIGHT, True)
    tb(s, 1.2, y + 0.01, 2.5, 0.28, score, 10, GREEN)
    tb(s, 3.8, y + 0.01, 1.1, 0.28, dtype, 9, GRAY)
    tb(s, 5.0, y + 0.01, 1.6, 0.28, desc, 9, GRAY)

tb(s, 7.2, 1.5, 5.5, 0.4, "Comparing Frameworks", 22, GREEN, True)
bullets(s, 7.2, 1.95, 5.5, 4.5, [
    "  Filter by tag in Langfuse Tracing:",
    "    pydantic-ai | langgraph | smolagents",
    "",
    "  Filter by lab:",
    "    lab-01 | lab-02 | ... | lab-14",
    "",
    "  What to compare:",
    "    Latency: which adds least overhead?",
    "    Trace depth: which is most useful?",
    "    Token usage: which is most efficient?",
    "    Scores: which produces best quality?",
    "",
    "  Common metadata on every trace:",
    "    pattern: 'pipeline-chain', 'router', ...",
    "    framework: 'pydantic-ai', 'langgraph', ...",
], 13, GRAY)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 8 — Shared Infrastructure
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Shared Infrastructure", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4, "labs/_lab_common.py — single module powering all 145 scripts (barebone variants inline all code; labs 05, 09, 12-14 require Docker services)", 18, ACCENT_LIGHT)

tb(s, 0.8, 1.5, 5.5, 0.4, "Model Configuration", 22, BLUE, True)
exports_left = [
    ("get_pydantic_model()", "OpenAIChatModel + OllamaProvider"),
    ("pydantic_model_settings()", "ModelSettings(max_tokens=2048)"),
    ("get_smolagents_model()", "OpenAIServerModel for Ollama"),
    ("call_llm(messages)", "Raw call -> (content, usage)"),
    ("traced_llm_call(messages)", "Langfuse-traced generation"),
]
for i, (fn, desc) in enumerate(exports_left):
    y = 1.95 + i * 0.55
    card(s, 0.5, y, 6.0, 0.48, BG_CARD)
    tb(s, 0.7, y + 0.02, 3.0, 0.3, fn, 13, GREEN, True)
    tb(s, 0.7, y + 0.22, 5.5, 0.3, desc, 12, GRAY)

tb(s, 7.2, 1.5, 5.5, 0.4, "Langfuse & Display", 22, GREEN, True)
exports_right = [
    ("langfuse", "Pre-initialized Langfuse client"),
    ("observe / propagate_attributes", "Tracing decorators + context"),
    ("score_trace(name, value)", "Score the current trace"),
    ("print_header / print_footer", "Console formatting + flush()"),
    ("Timer", "Context-manager for timing"),
]
for i, (fn, desc) in enumerate(exports_right):
    y = 1.95 + i * 0.55
    card(s, 6.9, y, 6.0, 0.48, BG_CARD)
    tb(s, 7.1, y + 0.02, 3.0, 0.3, fn, 13, YELLOW, True)
    tb(s, 7.1, y + 0.22, 5.5, 0.3, desc, 12, GRAY)

tb(s, 0.8, 4.8, 12, 0.4, "Prompts", 22, ORANGE, True)
bullets(s, 0.8, 5.2, 12, 1.0, [
    "  All system prompts stored in prompts/labNN_*.txt (65 files)",
    "  Loaded via: from prompt_loader import load_prompt",
    "  Shared across frameworks: lab01_extract_issues.txt used by pydantic_ai, langgraph, and smolagents variants",
    "  Optional: upload to Langfuse with python scripts/upload_prompts.py, then set PROMPT_SOURCE=langfuse in .env",
], 14, GRAY)

card(s, 0.5, 6.4, 12.3, 0.8, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 6.45, 12, 0.35, "Provider Support", 16, ACCENT_LIGHT, True)
tb(s, 0.8, 6.75, 12, 0.35,
   "All scripts auto-detect LLM_PROVIDER from .env: ollama (default) | azure | gcp | aws", 14, GRAY)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 9 — Test Data & OCR
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Test Data & OCR Images", 36, WHITE, True)
tb(s, 0.8, 0.9, 11.7, 0.4,
   "Externalized, configurable test data — no hardcoded strings in lab scripts", 18, ACCENT_LIGHT)

# Left column: User Inputs
card(s, 0.5, 1.5, 5.8, 3.2, RGBColor(0x1A, 0x30, 0x55))
tb(s, 0.7, 1.6, 5.4, 0.5, "User Inputs (synthetic_data/user_inputs/)", 18, BLUE, True)
bullets(s, 0.7, 2.1, 5.4, 2.5, [
    "  lab01-07 — feedback, tickets, reviews, Q&A, tools, claims, planning",
    "  lab08_rag.json — 15-doc KB + 5 queries (simple, multi-hop)",
    "  lab09_tool_calling_mcp.json — 8 tool defs + 5 queries",
    "  lab10_rag_rerank.json — 18-doc KB + 6 queries + reranking",
    "  lab11_graphrag.json — 18-doc KB + 6 queries + entity extraction",
    "  lab12_a2a_communication.json — 3 agents + 8-doc KB + 5 queries",
    "  lab13_a2a_orchestrator.json — 6-doc KB + 4 complex tasks",
    "  lab14_a2a_debate.json — 5 debate topics, 2-3 perspectives each",
    "  ocr_samples.json — OCR ground-truth for multimodal image labs",
], 13)

# Right column: Image Generation
card(s, 6.7, 1.5, 5.8, 3.2, RGBColor(0x35, 0x2A, 0x1A))
tb(s, 6.9, 1.6, 5.4, 0.5, "OCR Image Generation", 18, ORANGE, True)
bullets(s, 6.9, 2.1, 5.4, 2.5, [
    "  5 doc types: invoice, receipt, letter, form, report",
    "  3 quality levels: clean, scanned, dirty",
    "  6 effects: noise, rotation, lighting, blur, dirt, aging",
    "  All configurable in synthetic_data/config.json",
    "",
    "  CLI flags:",
    "    --type invoice    filter by doc type",
    "    --variant dirty   filter by quality level",
    "    --seed 99         reproducible degradation",
    "    --output-dir DIR  custom output path",
    "    --list            show all options",
], 12)

# Bottom: How it works + CLI examples
card(s, 0.5, 5.0, 12.3, 2.2, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.8, 5.05, 6, 0.3, "How Labs Load Data", 16, YELLOW, True)
bullets(s, 0.8, 5.3, 6, 1.0, [
    "  from prompt_loader import load_user_inputs",
    "  SAMPLES = load_user_inputs('lab01_feedback_samples.json')",
    "  Barebone scripts: unchanged (inline by design)",
    "  To add data: edit the JSON, labs pick up on next run",
], 12)

tb(s, 6.9, 5.05, 5.8, 0.3, "Generate Images On Demand", 16, YELLOW, True)
bullets(s, 6.9, 5.3, 5.8, 1.0, [
    "  python synthetic_data/generate_images.py",
    "  python synthetic_data/generate_images.py --type receipt",
    "  python synthetic_data/generate_images.py --variant dirty",
    "  python synthetic_data/generate_images.py --type form --seed 99",
], 12)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 10 — Running the Labs
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Running the Labs", 36, WHITE, True)

steps = [
    ("1", "Start the stack", "docker compose up -d"),
    ("2", "Install dependencies", "uv sync"),
    ("3", "Run setup", "python scripts/00_setup.py"),
    ("4", "Pick a lab + framework", "python labs/lab01_.../pydantic_ai_pipeline.py  or  ..._barebone.py"),
    ("5", "Check Langfuse", "http://localhost:3000 > Tracing"),
    ("6", "Compare frameworks", "Filter traces by tag: pydantic-ai, langgraph, smolagents"),
]

for i, (num, title, cmd) in enumerate(steps):
    y = 1.2 + i * 0.95
    card(s, 0.8, y, 11.7, 0.8)
    tb(s, 1.1, y + 0.1, 0.5, 0.5, num, 26, ACCENT, True, PP_ALIGN.CENTER)
    tb(s, 1.8, y + 0.05, 4.0, 0.4, title, 18, WHITE, True)
    tb(s, 1.8, y + 0.4, 10, 0.35, cmd, 15, GREEN)

tb(s, 0.8, 7.0, 11.7, 0.3, "Login: admin@example.com / admin123", 16, YELLOW, False, PP_ALIGN.CENTER)

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 10 — Resources
# ═══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
tb(s, 0.8, 0.3, 11.7, 0.7, "Documentation & Resources", 36, WHITE, True)

docs = [
    ("Labs Guide", "docs/labs-guide.md", "Full walkthrough of all 14 labs"),
    ("Pydantic AI Guide", "docs/guide-pydantic-ai.md", "Agents, tools, OTEL, Langfuse patterns"),
    ("LangGraph Guide", "docs/guide-langgraph.md", "State graphs, edges, cycles, tracing"),
    ("smolagents Guide", "docs/guide-smolagents.md", "ToolCallingAgent, @tool, step logs"),
    ("Architecture Report", "docs/agentic-architectures-report.md", "15 architecture patterns in depth"),
    ("Framework Comparison", "docs/agentic-framework-comparison.md", "12 frameworks evaluated"),
    ("Known Issues", "docs/known-issues-and-fixes.md", "Thinking mode, SDK v4 changes, etc."),
]

for i, (name, path, desc) in enumerate(docs):
    y = 1.3 + i * 0.75
    card(s, 0.8, y, 11.7, 0.65, BG_CARD)
    tb(s, 1.1, y + 0.05, 3.0, 0.3, name, 18, ACCENT_LIGHT, True)
    tb(s, 4.3, y + 0.05, 3.5, 0.3, path, 14, GREEN)
    tb(s, 8.0, y + 0.05, 4.2, 0.3, desc, 14, GRAY)

tb(s, 0.8, 6.8, 11.7, 0.4, "Happy tracing!", 28, GREEN, False, PP_ALIGN.CENTER)

# ═══════════════════════════════════════════════════════════════════════════
ROOT = Path(__file__).resolve().parent.parent
out = str(ROOT / "langfuse-labs-workshop.pptx")
prs.save(out)
print(f"Presentation saved to: {out}")
