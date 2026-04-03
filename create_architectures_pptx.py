#!/usr/bin/env python3
"""Generate the Agentic Architecture Patterns theory presentation."""

import io
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from svglib.svglib import svg2rlg
from reportlab.graphics import renderPM

IMAGES = Path("docs/images")


def svg_to_png(svg_path: str, dpi: int = 300) -> io.BytesIO:
    """Convert an SVG file to a PNG BytesIO with transparent background.

    Uses a chroma-key technique: renders with a magenta background, then
    replaces magenta pixels with full transparency so the slide background
    shows through instead of an opaque white rectangle.
    """
    from PIL import Image, ImageChops

    drawing = svg2rlg(str(IMAGES / svg_path))
    if drawing is None:
        raise FileNotFoundError(f"Could not parse SVG: {svg_path}")

    # Render with magenta background (chroma key)
    raw = renderPM.drawToString(drawing, fmt="PNG", dpi=dpi, bg=0xFF00FF)
    img = Image.open(io.BytesIO(raw)).convert("RGBA")

    # Replace magenta (255, 0, 255) with transparent
    r, g, b, a = img.split()
    mr = r.point(lambda x: 1 if x == 255 else 0, "1")
    mg = g.point(lambda x: 1 if x == 0 else 0, "1")
    mb = b.point(lambda x: 1 if x == 255 else 0, "1")
    mask = ImageChops.logical_and(ImageChops.logical_and(mr, mg), mb)
    mask_l = mask.convert("L").point(lambda x: 255 if x else 0)
    a = Image.composite(Image.new("L", img.size, 0), a, mask_l)
    img = Image.merge("RGBA", (r, g, b, a))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def add_svg(slide, svg_path: str, left, top, width, dpi=300, max_height=None):
    """Add an SVG image to a slide (converted to PNG).

    If *max_height* is given (inches), the image is scaled down so that it
    fits within both *width* and *max_height*.  By default max_height is
    calculated so the image does not overflow the 7.5" slide bottom.
    """
    if max_height is None:
        max_height = 7.5 - top - 0.1          # 0.1" bottom margin
    try:
        png = svg_to_png(svg_path, dpi=dpi)
        # Probe the natural size at the requested width to check overflow
        from PIL import Image as _PILImage
        png.seek(0)
        img = _PILImage.open(png)
        nat_w, nat_h = img.size                # pixels
        aspect = nat_h / nat_w if nat_w else 1
        rendered_h = width * aspect            # inches at requested width
        if rendered_h > max_height:
            width = max_height / aspect         # shrink width to fit height
        png.seek(0)
        slide.shapes.add_picture(png, Inches(left), Inches(top), Inches(width))
    except Exception as e:
        # Fallback: show filename as text if conversion fails
        tb(slide, left, top, width, 0.3, f"[diagram: {svg_path}]", 10, G)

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


def pattern_slide(name, number, desc, how_items, strengths, weaknesses, best_for,
                  color=PU, svg_note=""):
    """Create a standardized pattern slide with embedded SVG diagram."""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg(s)
    tb(s, 0.8, 0.2, 0.8, 0.5, f"{number}", 28, color, True)
    tb(s, 1.6, 0.2, 10, 0.5, name, 32, W, True)
    tb(s, 0.8, 0.75, 12, 0.4, desc, 17, ALIGHT)

    # How it works
    cd(s, 0.5, 1.3, 5.8, 2.6, CARD)
    tb(s, 0.7, 1.35, 5.4, 0.35, "How It Works", 20, YE, True)
    bl(s, 0.7, 1.75, 5.4, 2.0, how_items, 14, G)

    # Strengths
    cd(s, 6.5, 1.3, 3.1, 2.6, RGBColor(0x1A, 0x30, 0x20))
    tb(s, 6.7, 1.35, 2.7, 0.35, "Strengths", 18, GR, True)
    bl(s, 6.7, 1.75, 2.7, 1.3, strengths, 13, G)

    # Weaknesses
    cd(s, 9.8, 1.3, 3.1, 2.6, RGBColor(0x30, 0x1A, 0x1A))
    tb(s, 10.0, 1.35, 2.7, 0.35, "Weaknesses", 18, RD, True)
    bl(s, 10.0, 1.75, 2.7, 1.3, weaknesses, 13, G)

    # Best for
    cd(s, 0.5, 4.1, 12.4, 0.6, RGBColor(0x20, 0x20, 0x35))
    tb(s, 0.7, 4.13, 1.5, 0.35, "Best for:", 15, color, True)
    tb(s, 2.3, 4.13, 10.3, 0.5, best_for, 13, W)

    # Embedded SVG diagram
    if svg_note:
        add_svg(s, svg_note, 2.5, 4.85, 8.3)

    return s


# ══════════════════════════════════════════════════════════════════════════
# SLIDE 1 — Title
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 1, 1.0, 11.3, 1, "Agentic Architecture Patterns", 44, W, True, PP_ALIGN.CENTER)
tb(s, 1, 2.3, 11.3, 0.8, "A Visual Theory Guide to 15 Architecture Patterns", 26, ALIGHT, False, PP_ALIGN.CENTER)
tb(s, 1, 3.5, 11.3, 0.5, "From simple pipelines to autonomous multi-agent systems", 18, G, False, PP_ALIGN.CENTER)
tb(s, 1, 5.0, 11.3, 0.5,
   "Based on: docs/agentic-architectures-reference.md  |  Anthropic, Google, LangChain research", 14, G, False, PP_ALIGN.CENTER)
tb(s, 1, 5.8, 11.3, 0.4, "15 patterns  |  SVG diagrams  |  Strengths & weaknesses  |  When to use each", 16, GR, False, PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE 2 — Foundational Concepts
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Foundational Concepts", 36, W, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "The building blocks behind every agentic system", 18, ALIGHT)

# Workflows vs Agents
cd(s, 0.5, 1.3, 6.0, 2.5, CARD)
tb(s, 0.7, 1.35, 5.6, 0.35, "Workflows vs. Agents", 20, YE, True)
bl(s, 0.7, 1.8, 5.6, 2.0, [
    "  Workflows: predefined code paths, developer controls flow",
    "  Agents: LLM dynamically directs its own processes",
    "  Most production systems are on a spectrum between both",
    "  Start simple, add complexity only when beneficial",
], 14, G)

# The Augmented LLM
cd(s, 6.7, 1.3, 6.0, 2.5, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "The Augmented LLM", 20, GR, True)
bl(s, 6.9, 1.8, 5.6, 2.0, [
    "  1. Retrieval — access external knowledge",
    "  2. Tools — execute actions (APIs, code, queries)",
    "  3. Memory — persist info across interactions",
    "  Agent = LLM + Memory + Planning + Tool Use",
], 14, G)

# Complexity spectrum
cd(s, 0.5, 4.0, 12.2, 2.5, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.7, 4.05, 12, 0.35, "Complexity Spectrum", 20, ALIGHT, True)

levels = [
    ("Simple", "Single LLM call + prompt", GR, 0.5),
    ("Chain", "Sequential LLM calls", BL, 2.6),
    ("Router", "Classify & dispatch", PU, 4.7),
    ("Tool Agent", "LLM selects tools", YE, 6.8),
    ("Multi-Agent", "Collaborating agents", OR, 8.9),
    ("Autonomous", "Self-directed loops", RD, 11.0),
]
for label, desc, color, x in levels:
    cd(s, x, 4.5, 1.9, 1.5, RGBColor(0x2A, 0x2A, 0x45))
    tb(s, x + 0.1, 4.55, 1.7, 0.35, label, 14, color, True, PP_ALIGN.CENTER)
    tb(s, x + 0.1, 4.95, 1.7, 0.5, desc, 11, G, False, PP_ALIGN.CENTER)

# Arrow
tb(s, 0.5, 6.2, 12.2, 0.3, "Simple ──────────────────────────────────────────────────────────────> Complex",
   12, G, False, PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════
# Pattern slides (3-17)
# ══════════════════════════════════════════════════════════════════════════

pattern_slide(
    "Pipeline / Chain", "01", "Decompose complex tasks into a sequence of specialized LLM steps",
    ["  Each stage is a specialized LLM call",
     "  Output of one stage feeds into the next",
     "  Validation gates checkpoint quality between stages",
     "  Error handlers manage failures (retry, skip, abort)"],
    ["  Predictable, deterministic execution",
     "  Easy to debug — clear stage boundaries"],
    ["  Latency scales linearly with steps",
     "  Rigid — does not adapt to surprises"],
    "Document processing (parse > extract > summarize), content creation (outline > draft > edit), data transformation pipelines",
    svg_note="01-pipeline-chain.svg"
)

pattern_slide(
    "Router", "02", "Classify incoming inputs and direct them to specialized downstream handlers",
    ["  Intent Classifier determines query category",
     "  Routes to specialized handler via registry",
     "  Fallback handler catches unclassified queries",
     "  Can route to different models (cheap vs. expensive)"],
    ["  Optimizes cost — simple queries go to cheaper models",
     "  Specialized handlers outperform generalists"],
    ["  Classification errors cascade into wrong handlers",
     "  Maintaining handler registry as domains evolve"],
    "Customer service systems, multi-domain assistants, cost-optimized inference pipelines",
    svg_note="02-router.svg"
)

pattern_slide(
    "Parallelization", "03", "Execute multiple LLM tasks simultaneously and aggregate outputs",
    ["  Sectioning: break task into independent subtasks",
     "  Voting: run same task N times, majority wins",
     "  Scatter-Gather: send to multiple units, aggregate",
     "  Map-Reduce: same op on many items, combine all"],
    ["  Dramatic latency reduction for independent tasks",
     "  Improved quality through diversity (voting)"],
    ["  Higher total token cost (N parallel calls)",
     "  Aggregation logic can be complex"],
    "Content moderation, multi-dimensional evaluation, federated search, price comparison, aggregated analysis",
    svg_note="03-parallelization.svg"
)

pattern_slide(
    "Evaluator-Optimizer Loop", "04", "One LLM generates, another evaluates — iterate until quality threshold met",
    ["  Generator LLM produces initial output",
     "  Evaluator LLM assesses quality on criteria",
     "  Feedback drives iterative improvement cycles",
     "  Loop until score threshold or max iterations"],
    ["  Measurable quality improvement per iteration",
     "  Clear separation of generation and evaluation"],
    ["  2-5x cost increase per evaluation cycle",
     "  Latency multiplied by iteration count"],
    "Literary translation, compliance-critical content, code generation with test suites, research with quality requirements",
    svg_note="04-evaluator-optimizer.svg"
)

pattern_slide(
    "Tool-Use Agent", "05", "LLM uses native function calling to interact with external systems",
    ["  LLM receives tool definitions as JSON schemas",
     "  Model generates structured tool-call outputs",
     "  Tool Executor validates, runs function, returns results",
     "  Parallel tool calls reduce latency"],
    ["  Structured, typed interactions with validation",
     "  Native support in modern models (GPT-4, Claude)"],
    ["  Limited to tools defined upfront",
     "  Schema complexity confuses models with many tools"],
    "API integrations, database operations, CRUD, structured data retrieval, calculations",
    svg_note="05-tool-use-agent.svg"
)

pattern_slide(
    "ReAct Agent", "06", "LLM interleaves reasoning traces with actions in a structured loop",
    ["  Thought: model reasons about what to do",
     "  Action: selects and executes a tool call",
     "  Observation: receives tool result",
     "  Loop until final answer or max iterations"],
    ["  Transparent reasoning (each step interpretable)",
     "  Dynamic adaptation to new information"],
    ["  Latency increases with each loop iteration",
     "  Token costs accumulate as scratchpad grows"],
    "Tasks requiring tool use + complex reasoning: API interactions, multi-step research, calculations with verification",
    svg_note="06-react-agent.svg"
)

pattern_slide(
    "Planning Agent", "07", "Separate planning from execution through explicit multi-step decomposition",
    ["  Planner decomposes goal into ordered sub-tasks",
     "  Executor runs each sub-task step by step",
     "  Optional Replanner revises based on results",
     "  Progress tracked via task completion checklist"],
    ["  Handles complex multi-step objectives",
     "  Clear progress tracking (step checklist)"],
    ["  Plans can become stale if environment changes",
     "  Upfront planning wasted if early steps fail"],
    "Complex research, multi-file code changes, project management, tasks where upfront strategy improves quality",
    svg_note="07-planning-agent.svg"
)

pattern_slide(
    "Reflection / Self-Critique", "08", "LLM reflects on its own output, critiques, and iteratively refines",
    ["  Generator produces initial output",
     "  Critic reviews and identifies weaknesses",
     "  Reflector generates structured self-critique",
     "  Refiner incorporates critique into improved version"],
    ["  Quality improves without additional training",
     "  Episodic memory enables cross-trial learning"],
    ["  2-5x cost for multiple LLM calls",
     "  Self-critique can be superficial (blind spots)"],
    "Code generation (run tests, fix errors), content creation (editorial review), translation (nuance refinement)",
    svg_note="08-reflection-agent.svg"
)

pattern_slide(
    "RAG Agent", "09", "Autonomous agent that dynamically decides what and where to retrieve",
    ["  Agent decides what information to retrieve",
     "  Evaluates relevance of retrieved results",
     "  Refines queries iteratively if needed",
     "  Iterates until sufficient context for answer"],
    ["  Dynamic retrieval outperforms static RAG",
     "  Self-correcting retrieval reduces hallucination"],
    ["  Multiple retrieval rounds increase latency",
     "  Relevance evaluation adds token cost"],
    "Enterprise knowledge bases, research assistance, legal/compliance, customer support with documentation",
    svg_note="09-rag-agent.svg"
)

pattern_slide(
    "Orchestrator-Worker", "10", "Central orchestrator decomposes tasks and delegates to workers in parallel",
    ["  Orchestrator analyzes task and plans decomposition",
     "  Worker Pool executes subtasks in parallel",
     "  Result Aggregator combines outputs",
     "  Subtasks are dynamic — determined at runtime"],
    ["  Flexible: subtasks determined dynamically",
     "  Parallel execution reduces latency"],
    ["  Orchestrator is bottleneck / single point of failure",
     "  Higher total token cost (orchestrator + workers)"],
    "Complex research, multi-file code modifications, data gathering from multiple sources, multi-domain analysis",
    svg_note="10-orchestrator-worker.svg"
)

pattern_slide(
    "Multi-Agent Systems", "11", "Multiple independent LLM agents collaborate in varied topologies",
    ["  Supervisor: single agent delegates to specialists",
     "  Peer-to-Peer: agents communicate via shared workspace",
     "  Hierarchical: tiers of strategic and execution agents",
     "  Each agent has own tools, prompts, memory"],
    ["  Natural division of labor for complex tasks",
     "  Specialized agents outperform generalists"],
    ["  Coordination overhead (latency, tokens, complexity)",
     "  40% of multi-agent pilots fail within 6 months"],
    "Multi-domain problems, tasks requiring specialized experts, projects where modularity and team structure matter",
    svg_note="11-multi-agent-topologies.svg"
)

pattern_slide(
    "Human-in-the-Loop Agent", "12", "Governed architecture with explicit human approval for risky actions",
    ["  Agent proposes actions based on task",
     "  HITL Policy Layer classifies risk (allow/approve/deny)",
     "  Human Reviewer decides with full context",
     "  Only approved actions execute"],
    ["  Enables tiered autonomy progression",
     "  Critical operations get human validation"],
    ["  Approval bottlenecks overwhelm reviewers",
     "  Sub-second response not feasible"],
    "Irreversible actions (deletes, transfers), compliance-required operations, accountable decision trails",
    svg_note="12-human-in-the-loop.svg"
)

pattern_slide(
    "Agent with Memory", "13", "LLM augmented with persistent storage beyond the context window",
    ["  Short-term / Working memory (context window)",
     "  Episodic memory (specific past interactions)",
     "  Semantic memory (facts and knowledge)",
     "  Procedural memory (workflows and skills)"],
    ["  Enables personalization across sessions",
     "  Agents improve through accumulated experience"],
    ["  Memory retrieval adds latency per query",
     "  Stale/incorrect memories mislead the agent"],
    "Personal assistants, customer service with history, long-running projects, systems needing cross-interaction continuity",
    svg_note="13-agent-with-memory.svg"
)

pattern_slide(
    "Code Generation Agent", "14", "Operates in write-execute-debug loop, autonomously generating and fixing code",
    ["  Planning Module breaks down coding tasks",
     "  Code Generator writes/modifies code in files",
     "  Sandboxed Runtime executes code",
     "  Error Analyzer parses stack traces, identifies fixes"],
    ["  Autonomous bug fixing and feature implementation",
     "  Self-verifying through test execution"],
    ["  Requires comprehensive test suites",
     "  Security risk from code execution (sandboxing needed)"],
    "Bug fixes with reproducible tests, feature implementation with clear specs, code refactoring, test generation",
    svg_note="14-code-generation-agent.svg"
)

pattern_slide(
    "Autonomous Agent", "15", "Self-directed agent pursuing high-level objectives with minimal intervention",
    ["  Task Creation Agent generates sub-tasks",
     "  Task Execution Agent carries out each task",
     "  Prioritization Agent orders task queue",
     "  Continuous loop with vector memory for context"],
    ["  Handles open-ended, complex objectives",
     "  Self-directed exploration finds novel approaches"],
    ["  Unbounded loops consume significant tokens",
     "  Gets stuck in loops or pursues tangential tasks"],
    "Research exploration, creative ideation, automated scaffolding (NOT recommended for production without guardrails)",
    svg_note="15-autonomous-agent.svg"
)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Observability
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Observability: Why It Matters for Agents", 36, W, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Error compounding makes tracing essential — not optional", 18, ALIGHT)

# Error compounding
cd(s, 0.5, 1.3, 6.0, 2.0, RGBColor(0x30, 0x1A, 0x1A))
tb(s, 0.7, 1.35, 5.6, 0.35, "The Error Compounding Problem", 18, RD, True)
bl(s, 0.7, 1.8, 5.6, 1.3, [
    "  10 steps at 99% accuracy each = 90% overall",
    "  10 steps at 97% accuracy each = 74% overall",
    "  10 steps at 95% accuracy each = 60% overall",
    "  Every step matters — you need per-step visibility",
], 14, G)

# Three evaluation approaches
cd(s, 6.7, 1.3, 6.0, 2.0, CARD)
tb(s, 6.9, 1.35, 5.6, 0.35, "Three Evaluation Approaches", 18, YE, True)
bl(s, 6.9, 1.8, 5.6, 1.3, [
    "  Black-Box: input + final output only",
    "  Glass-Box: actual execution path vs. expected",
    "  White-Box: individual tool calls and results",
], 14, G)

# Key metrics
cd(s, 0.5, 3.5, 12.2, 2.8, RGBColor(0x20, 0x20, 0x35))
tb(s, 0.7, 3.55, 12, 0.35, "Key Metrics to Track", 20, GR, True)

metrics = [
    ("Trace Latency", "End-to-end and per-step timing"),
    ("Token Usage", "Per-generation and cumulative cost"),
    ("Tool Accuracy", "Did agent select the right tool?"),
    ("Loop Rate", "Iterations per task — detect infinite loops"),
    ("Error Rate", "Per-step and per-tool failures"),
    ("Quality Scores", "Per-trace evaluation (human, LLM judge, programmatic)"),
]
for i, (metric, desc) in enumerate(metrics):
    col = i % 3
    row = i // 3
    x = 0.7 + col * 4.0
    y = 4.0 + row * 1.1
    cd(s, x, y, 3.8, 0.95, RGBColor(0x2A, 0x2A, 0x45))
    tb(s, x + 0.15, y + 0.05, 3.5, 0.35, metric, 14, GR, True)
    tb(s, x + 0.15, y + 0.4, 3.5, 0.35, desc, 12, G)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Pattern Decision Guide
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Which Pattern Should I Use?", 36, W, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Match the pattern to your task — start simple, add complexity only when needed", 18, ALIGHT)

decisions = [
    ("Sequential steps, predictable flow?", "Pipeline / Chain", "01", GR),
    ("Classify input, dispatch to handler?", "Router", "02", BL),
    ("Independent subtasks, speed matters?", "Parallelization", "03", PU),
    ("Quality needs iterative improvement?", "Evaluator-Optimizer", "04", YE),
    ("Need external data / APIs / functions?", "Tool-Use Agent", "05", OR),
    ("Reasoning + tool use in a loop?", "ReAct Agent", "06", RD),
    ("Complex goal needing a plan first?", "Planning Agent", "07", TL),
    ("Self-improvement on output quality?", "Reflection / Self-Critique", "08", ALIGHT),
    ("Dynamic knowledge retrieval needed?", "RAG Agent", "09", BL),
    ("Parallel workers with dynamic decomp?", "Orchestrator-Worker", "10", PU),
    ("Multiple specialized experts needed?", "Multi-Agent Systems", "11", YE),
    ("Risky actions need human approval?", "Human-in-the-Loop", "12", OR),
]

for i, (question, pattern, num, color) in enumerate(decisions):
    col = i % 3
    row = i // 3
    x = 0.5 + col * 4.2
    y = 1.3 + row * 1.45
    cd(s, x, y, 4.0, 1.3, CARD)
    tb(s, x + 0.15, y + 0.05, 0.5, 0.35, num, 14, color, True)
    tb(s, x + 0.7, y + 0.05, 3.1, 0.35, pattern, 14, color, True)
    tb(s, x + 0.15, y + 0.45, 3.7, 0.6, question, 13, G)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Framework Mapping
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Framework-to-Pattern Mapping", 36, W, True)
tb(s, 0.8, 0.75, 11.7, 0.4, "Which framework is best for which pattern?", 18, ALIGHT)

# Header
cd(s, 0.5, 1.2, 12.3, 0.45, ACCENT)
tb(s, 0.7, 1.22, 2.5, 0.4, "Framework", 13, W, True)
tb(s, 3.3, 1.22, 5.5, 0.4, "Best Patterns", 13, W, True)
tb(s, 9.0, 1.22, 3.5, 0.4, "Key Strength", 13, W, True)

fws = [
    ("LangGraph", "ReAct, Planning, Multi-Agent, Eval-Opt, Pipeline, Router, Parallel", "Cyclic graphs, state management", PU),
    ("Pydantic AI", "Pipeline, Router, Tool-Use, Parallelization, Eval-Opt", "Type-safe, transparent, OTEL-native", BL),
    ("smolagents", "ReAct (native), Tool-Use, Planning", "Minimal, educational, read the source", TL),
    ("OpenAI Agents SDK", "Tool-Use, Multi-Agent (handoffs), HITL, Router", "Lightweight, Python-first, guardrails", YE),
    ("CrewAI", "Multi-Agent (hierarchical), Tool-Use, Reflection", "Fast prototyping, opinionated", OR),
    ("AutoGen (AG2)", "Multi-Agent (swarm), Reflection, HITL", "Enterprise, async event-driven", ALIGHT),
    ("Google ADK", "Planning, Eval-Opt, Multi-Agent, Pipeline", "Model-agnostic, Gemini-optimized", GR),
]

for i, (fw, patterns, strength, color) in enumerate(fws):
    y = 1.75 + i * 0.7
    bgc = CARD if i % 2 == 0 else RGBColor(0x2A, 0x2A, 0x45)
    cd(s, 0.5, y, 12.3, 0.63, bgc)
    tb(s, 0.7, y + 0.05, 2.5, 0.3, fw, 14, color, True)
    tb(s, 3.3, y + 0.05, 5.5, 0.5, patterns, 12, G)
    tb(s, 9.0, y + 0.05, 3.5, 0.5, strength, 12, W)

cd(s, 0.5, 6.7, 12.3, 0.5, RGBColor(0x20, 0x30, 0x20))
tb(s, 0.8, 6.75, 12, 0.4,
   "This project uses Pydantic AI + LangGraph + smolagents — see labs/ for 42 runnable implementations (21 standard + 21 barebone)",
   14, GR)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — Key Takeaways
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.2, 11.7, 0.6, "Key Takeaways", 36, W, True)

takeaways = [
    ("Start simple", "Single LLM call with good prompts before reaching for agents", GR),
    ("Workflows before agents", "Predefined paths are more predictable and debuggable than autonomous control", BL),
    ("Composition over monoliths", "Combine simple patterns — a pipeline of tool-using agents is powerful", PU),
    ("Observability is non-negotiable", "Error compounding means you MUST trace every step, not just the final output", RD),
    ("Match pattern to problem", "Don't use multi-agent systems when a router would do — complexity has real costs", YE),
    ("Evaluate continuously", "Scores, datasets, experiments — measure quality at every level", OR),
]

for i, (title, desc, color) in enumerate(takeaways):
    y = 1.0 + i * 1.0
    cd(s, 0.8, y, 11.7, 0.85)
    tb(s, 1.1, y + 0.05, 0.5, 0.4, str(i + 1), 22, color, True, PP_ALIGN.CENTER)
    tb(s, 1.7, y + 0.05, 3.5, 0.4, title, 18, color, True)
    tb(s, 5.3, y + 0.05, 6.8, 0.7, desc, 15, W)

# ══════════════════════════════════════════════════════════════════════════
# SLIDE — References
# ══════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
tb(s, 0.8, 0.3, 11.7, 0.6, "References & Further Reading", 36, W, True)

refs = [
    ("Full Reference Guide", "docs/agentic-architectures-reference.md", "15 patterns with diagrams, data flows, and observability"),
    ("Architecture Report", "docs/agentic-architectures-report.md", "In-depth analysis with lab exercises"),
    ("Framework Comparison", "docs/agentic-framework-comparison.md", "12 frameworks evaluated across 10 dimensions"),
    ("Labs Guide", "docs/labs-guide.md", "7 hands-on labs implementing these patterns"),
    ("Pydantic AI Guide", "docs/guide-pydantic-ai.md", "Framework guide with Langfuse integration"),
    ("LangGraph Guide", "docs/guide-langgraph.md", "State graphs, edges, and Langfuse tracing"),
    ("smolagents Guide", "docs/guide-smolagents.md", "ToolCallingAgent and Langfuse observability"),
]

for i, (name, path, desc) in enumerate(refs):
    y = 1.2 + i * 0.8
    cd(s, 0.8, y, 11.7, 0.7, CARD)
    tb(s, 1.1, y + 0.05, 3.5, 0.3, name, 17, ALIGHT, True)
    tb(s, 4.8, y + 0.05, 3.5, 0.3, path, 13, GR)
    tb(s, 8.5, y + 0.05, 3.8, 0.3, desc, 12, G)

tb(s, 0.8, 7.0, 11.7, 0.3,
   "Anthropic  |  Google DeepMind  |  LangChain  |  Hugging Face  |  academic surveys (2024-2026)",
   13, G, False, PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════
out = "langfuse-architectures-theory.pptx"
prs.save(out)
print(f"Presentation saved to: {out}")
