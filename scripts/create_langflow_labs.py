#!/usr/bin/env python3
"""Create Langflow visual flows for all 14 agentic architecture labs.

Connects to the running Langflow instance, fetches real component definitions,
builds flows programmatically, and uploads them via the API.

Usage:
    uv run python scripts/create_langflow_labs.py

Configure the provider in Langflow first. See docs/langflow-guide.md.
"""

from __future__ import annotations

import copy
import json
import os
import random
import string
import sys

import requests
from dotenv import load_dotenv
from model_config import endpoint, required

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LANGFLOW_URL = os.getenv("LANGFLOW_URL", "http://localhost:7860")
FOLDER_NAME = os.getenv("LANGFLOW_FOLDER", "Agentic Architecture Labs")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rand(n: int = 5) -> str:
    return "".join(random.choices(string.ascii_letters + string.digits, k=n))


def _oe(d: dict | list) -> str:
    """Encode a value as an œ-quoted compact JSON string for Langflow handle fields."""
    s = json.dumps(d, separators=(",", ":"))
    return s.replace('"', "\u0153")


def _nid(comp_type: str) -> str:
    return f"{comp_type}-{_rand()}"


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------


def api(token: str, method: str, path: str, **kwargs):
    r = requests.request(
        method,
        f"{LANGFLOW_URL}{path}",
        headers={"x-api-key": token}, timeout=float(os.getenv("LANGFLOW_TIMEOUT", "60")),
        **kwargs,
    )
    r.raise_for_status()
    return r.json() if r.content else {}


def get_components(token: str) -> dict:
    return api(token, "GET", "/api/v1/all")


def create_folder(token: str, name: str) -> str:
    """Create a folder and return its ID."""
    data = api(token, "POST", "/api/v1/folders/", json={"name": name})
    return data["id"]


def upload_flow(token: str, flow: dict, folder_id: str):
    flow["folder_id"] = folder_id
    return api(token, "POST", "/api/v1/flows/", json=flow)


# ---------------------------------------------------------------------------
# Node / Edge builders
# ---------------------------------------------------------------------------


def make_node(
    comp_def: dict,
    comp_type: str,
    node_id: str,
    x: float,
    y: float,
    display_name: str | None = None,
    overrides: dict | None = None,
) -> dict:
    """Build a flow node from a component definition."""
    nd = copy.deepcopy(comp_def)
    if overrides:
        for key, val in overrides.items():
            if key in nd.get("template", {}):
                nd["template"][key]["value"] = val
    if display_name:
        nd["display_name"] = display_name
    return {
        "id": node_id,
        "type": "genericNode",
        "position": {"x": x, "y": y},
        "data": {
            "id": node_id,
            "type": comp_type,
            "node": nd,
        },
    }


def make_edge(
    src_id: str,
    src_data_type: str,
    src_output: str,
    src_out_types: list[str],
    tgt_id: str,
    tgt_field: str,
    tgt_in_types: list[str],
    tgt_type: str = "str",
) -> dict:
    """Build an edge connecting two nodes.

    Matches the exact format Langflow's UI creates:
    - xy-edge__ prefix (not reactflow__edge-)
    - Compact œ-encoded JSON in sourceHandle/targetHandle strings (no spaces)
    - data.sourceHandle/targetHandle as proper dicts
    """
    sh = {"dataType": src_data_type, "id": src_id, "name": src_output, "output_types": src_out_types}
    th = {"fieldName": tgt_field, "id": tgt_id, "inputTypes": tgt_in_types, "type": tgt_type}
    return {
        "source": src_id,
        "sourceHandle": _oe(sh),
        "target": tgt_id,
        "targetHandle": _oe(th),
        "data": {"sourceHandle": sh, "targetHandle": th},
        "id": f"xy-edge__{src_id}{_oe(sh)}-{tgt_id}{_oe(th)}",
    }


def flow_data(nodes: list[dict], edges: list[dict]) -> dict:
    return {"nodes": nodes, "edges": edges, "viewport": {"x": 0, "y": 0, "zoom": 0.7}}


# ---------------------------------------------------------------------------
# Reusable node factories
# ---------------------------------------------------------------------------


class NodeFactory:
    """Wraps component definitions fetched from the API."""

    def __init__(self, components: dict):
        self.c = components

    def _get(self, category: str, name: str) -> dict:
        return self.c[category][name]

    # -- Chat I/O --
    def chat_input(self, nid: str, x: float, y: float) -> dict:
        return make_node(self._get("input_output", "ChatInput"), "ChatInput", nid, x, y)

    def chat_output(self, nid: str, x: float, y: float) -> dict:
        return make_node(self._get("input_output", "ChatOutput"), "ChatOutput", nid, x, y)

    # -- Agent --
    def agent(self, nid: str, x: float, y: float, system_prompt: str, display: str = "Agent") -> dict:
        definition = self._get("models_and_agents", "Agent")
        if "model" not in definition["template"]:
            raise ValueError("Expected a Langflow Agent with a model field")
        selection = {"name": endpoint().model, "provider": required("LANGFLOW_PROVIDER")}
        return make_node(
            definition,
            "Agent",
            nid, x, y, display,
            overrides={"system_prompt": system_prompt, "model": [selection],
                       "max_iterations": int(os.getenv("LANGFLOW_MAX_ITERATIONS", "10")),
                       "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "2048")),
                       "temperature": float(os.getenv("LLM_TEMPERATURE", "0.7"))},
        )

    # -- Conditional Router --
    def cond_router(
        self, nid: str, x: float, y: float, match_text: str,
        operator: str = "contains", display: str = "Router",
    ) -> dict:
        return make_node(
            self._get("flow_controls", "ConditionalRouter"),
            "ConditionalRouter",
            nid, x, y, display,
            overrides={"match_text": match_text, "operator": operator, "case_sensitive": False},
        )

    # -- Combine Text --
    def combine(self, nid: str, x: float, y: float, delimiter: str = "\n\n---\n\n") -> dict:
        return make_node(
            self._get("processing", "CombineText"),
            "CombineText",
            nid, x, y, "Combine Text",
            overrides={"delimiter": delimiter},
        )

    # -- Calculator Tool --
    def calculator(self, nid: str, x: float, y: float) -> dict:
        return make_node(self._get("tools", "CalculatorTool"), "CalculatorTool", nid, x, y)

    # -- Python Code Structured Tool --
    def python_tool(
        self, nid: str, x: float, y: float,
        name: str, description: str, code: str, func: str,
    ) -> dict:
        return make_node(
            self._get("tools", "PythonCodeStructuredTool"),
            "PythonCodeStructuredTool",
            nid, x, y, name,
            overrides={
                "tool_name": name,
                "tool_description": description,
                "tool_code": code,
                "tool_function": func,
            },
        )

    # -- Prompt Template --
    def prompt(self, nid: str, x: float, y: float, template: str, display: str = "Prompt") -> dict:
        return make_node(
            self._get("models_and_agents", "Prompt Template"),
            "Prompt",
            nid, x, y, display,
            overrides={"template": template},
        )


# ---------------------------------------------------------------------------
# Edge shortcuts
# ---------------------------------------------------------------------------

def e_msg(src_id: str, src_type: str, tgt_id: str, tgt_type: str, tgt_field: str = "input_value") -> dict:
    """Message edge: source.text_output/message → target.input_value."""
    out_name = "message" if src_type == "ChatInput" else "text_output"
    return make_edge(src_id, src_type, out_name, ["Message"], tgt_id, tgt_field, ["Message"])




def e_tool(tool_id: str, tool_type: str, agent_id: str) -> dict:
    """Connect a tool → Agent.tools."""
    out_name = "api_build_tool" if tool_type != "PythonCodeStructuredTool" else "result_tool"
    return make_edge(
        tool_id, tool_type, out_name, ["Tool"],
        agent_id, "tools", ["Tool"], tgt_type="other",
    )


def e_agent_out(agent_id: str, output_id: str) -> dict:
    """Agent.response → ChatOutput.input_value."""
    return make_edge(
        agent_id, "Agent", "response", ["Message"],
        output_id, "input_value", ["Data", "DataFrame", "Message"], tgt_type="other",
    )


def e_agent_agent(src_id: str, tgt_id: str) -> dict:
    """Agent.response → Agent.input_value (for chaining agents)."""
    return make_edge(
        src_id, "Agent", "response", ["Message"],
        tgt_id, "input_value", ["Message"],
    )


def e_agent_router(agent_id: str, router_id: str) -> dict:
    """Agent.response → ConditionalRouter.input_text."""
    return make_edge(
        agent_id, "Agent", "response", ["Message"],
        router_id, "input_text", ["Message"],
    )


def e_router_to(router_id: str, output_name: str, tgt_id: str, tgt_field: str, tgt_types: list[str]) -> dict:
    """ConditionalRouter output → target field."""
    return make_edge(
        router_id, "ConditionalRouter", output_name, ["Message"],
        tgt_id, tgt_field, tgt_types,
    )


def e_agent_combine(agent_id: str, combine_id: str, field: str) -> dict:
    """Agent.response → CombineText.text1/text2."""
    return make_edge(
        agent_id, "Agent", "response", ["Message"],
        combine_id, field, ["Message"],
    )


def e_combine_agent(combine_id: str, agent_id: str) -> dict:
    """CombineText.combined_text → Agent.input_value."""
    return make_edge(
        combine_id, "CombineText", "combined_text", ["Message"],
        agent_id, "input_value", ["Message"],
    )


def e_combine_combine(src_id: str, tgt_id: str, field: str) -> dict:
    """CombineText → CombineText."""
    return make_edge(
        src_id, "CombineText", "combined_text", ["Message"],
        tgt_id, field, ["Message"],
    )


# ---------------------------------------------------------------------------
# Lab flow builders
# NOTE: Labs 01-04 use Agent components (not bare OllamaModel) because
# Langflow 1.8.x has a UI bug that strips edges on OllamaModel text ports.
# ---------------------------------------------------------------------------


def lab01_pipeline_chain(f: NodeFactory) -> dict:
    """Lab 01 — Pipeline/Prompt Chain: Extract → Classify → Summarize."""
    ci = _nid("ChatInput")
    a1 = _nid("Agent")
    a2 = _nid("Agent")
    a3 = _nid("Agent")
    co = _nid("ChatOutput")

    nodes = [
        f.chat_input(ci, 0, 300),
        f.agent(a1, 500, 200,
                "You extract key issues from customer feedback. List each issue as a bullet point. Be concise.",
                "1. Extract Issues"),
        f.agent(a2, 900, 200,
                "You classify feedback. Given extracted issues, output exactly:\nSentiment: positive|negative|neutral\nUrgency: high|medium|low\nReason: one line explanation",
                "2. Classify"),
        f.agent(a3, 1300, 200,
                "You write action summaries. Given the original feedback, extracted issues, and classification, write a 2-3 sentence action summary with specific recommendations.",
                "3. Summarize"),
        f.chat_output(co, 1700, 300),
    ]
    edges = [
        e_msg(ci, "ChatInput", a1, "Agent", "input_value"),
        e_agent_agent(a1, a2),
        e_agent_agent(a2, a3),
        e_agent_out(a3, co),
    ]
    return {
        "name": "Lab 01 — Pipeline Chain",
        "description": "Three-stage sequential pipeline: extract issues → classify sentiment/urgency → summarize actions. Demonstrates prompt chaining with Langfuse observability.",
        "data": flow_data(nodes, edges),
    }


def lab02_router(f: NodeFactory) -> dict:
    """Lab 02 — Router: Classify query → route to specialist handler."""
    ci = _nid("ChatInput")
    router = _nid("Agent")
    cr1 = _nid("ConditionalRouter")
    cr2 = _nid("ConditionalRouter")
    tech = _nid("Agent")
    billing = _nid("Agent")
    general = _nid("Agent")
    co = _nid("ChatOutput")

    nodes = [
        f.chat_input(ci, 0, 400),
        f.agent(router, 400, 300,
                "You are a support ticket router. Classify the query into exactly one category: technical, billing, or general. Reply with ONLY the category name, nothing else.",
                "Router"),
        f.cond_router(cr1, 800, 200, "technical", display="Is Technical?"),
        f.cond_router(cr2, 800, 600, "billing", display="Is Billing?"),
        f.agent(tech, 1200, 100,
                "You are a technical support specialist. Diagnose the issue and suggest specific troubleshooting steps.",
                "Technical Handler"),
        f.agent(billing, 1200, 400,
                "You are a billing support specialist. Help with invoices, payments, refunds, and pricing questions.",
                "Billing Handler"),
        f.agent(general, 1200, 700,
                "You are a general support agent. Help with account info, feature requests, and general inquiries.",
                "General Handler"),
        f.chat_output(co, 1600, 400),
    ]
    edges = [
        e_msg(ci, "ChatInput", router, "Agent", "input_value"),
        e_agent_router(router, cr1),
        e_router_to(cr1, "true_result", tech, "input_value", ["Message"]),
        e_router_to(cr1, "false_result", cr2, "input_text", ["Message"]),
        e_router_to(cr2, "true_result", billing, "input_value", ["Message"]),
        e_router_to(cr2, "false_result", general, "input_value", ["Message"]),
        e_agent_out(tech, co),
        e_agent_out(billing, co),
        e_agent_out(general, co),
    ]
    return {
        "name": "Lab 02 — Router",
        "description": "Classify support queries and route to specialist handlers (technical / billing / general). Demonstrates conditional routing with Langfuse observability.",
        "data": flow_data(nodes, edges),
    }


def lab03_parallelization(f: NodeFactory) -> dict:
    """Lab 03 — Parallelization: 3 analyses in parallel → aggregate."""
    ci = _nid("ChatInput")
    s = _nid("Agent")
    ft = _nid("Agent")
    rc = _nid("Agent")
    c1 = _nid("CombineText")
    c2 = _nid("CombineText")
    agg = _nid("Agent")
    co = _nid("ChatOutput")

    nodes = [
        f.chat_input(ci, 0, 400),
        f.agent(s, 500, 100,
                "Analyze the sentiment of this product review. Output exactly:\nSentiment: positive|negative|mixed\nConfidence: 0.0-1.0\nExplanation: one sentence",
                "Sentiment"),
        f.agent(ft, 500, 400,
                "Extract product features mentioned in this review. List each as:\n+ feature (positive)\n- feature (negative)",
                "Features"),
        f.agent(rc, 500, 700,
                "Based on this product review, suggest 2-3 specific improvements the company should make. Be concise.",
                "Recommendations"),
        f.combine(c1, 900, 200, delimiter="\n\n--- FEATURES ---\n\n"),
        f.combine(c2, 1100, 400, delimiter="\n\n--- RECOMMENDATIONS ---\n\n"),
        f.agent(agg, 1400, 400,
                "Combine the analysis results into a structured summary. Format:\n## Sentiment\n...\n## Features\n...\n## Recommendations\n...",
                "Aggregator"),
        f.chat_output(co, 1800, 400),
    ]
    edges = [
        # Fan-out
        e_msg(ci, "ChatInput", s, "Agent", "input_value"),
        e_msg(ci, "ChatInput", ft, "Agent", "input_value"),
        e_msg(ci, "ChatInput", rc, "Agent", "input_value"),
        # Combine
        e_agent_combine(s, c1, "text1"),
        e_agent_combine(ft, c1, "text2"),
        e_combine_combine(c1, c2, "text1"),
        e_agent_combine(rc, c2, "text2"),
        # Aggregate
        e_combine_agent(c2, agg),
        e_agent_out(agg, co),
    ]
    return {
        "name": "Lab 03 — Parallelization",
        "description": "Run 3 analyses in parallel (sentiment, features, recommendations) then aggregate into a structured summary. Demonstrates fan-out/fan-in with Langfuse observability.",
        "data": flow_data(nodes, edges),
    }


def lab04_evaluator_optimizer(f: NodeFactory) -> dict:
    """Lab 04 — Evaluator-Optimizer: Generate → Evaluate → Optimize → Re-evaluate → Output."""
    ci = _nid("ChatInput")
    gen = _nid("Agent")
    ev1 = _nid("Agent")
    opt = _nid("Agent")
    ev2 = _nid("Agent")
    co = _nid("ChatOutput")

    nodes = [
        f.chat_input(ci, 0, 300),
        f.agent(gen, 400, 200,
                "You are a technical expert. Provide clear, accurate, comprehensive answers to technical questions. Include examples where helpful.",
                "1. Generator"),
        f.agent(ev1, 800, 100,
                "You evaluate technical answers. Score each dimension 0.0-1.0.\n\nAccuracy: 1.0=all correct\nCompleteness: 1.0=every aspect covered\nClarity: 1.0=well-structured\n\nOutput EXACTLY:\nAccuracy: X.X\nCompleteness: X.X\nClarity: X.X\nOverall: X.X\nFeedback: one line of improvement suggestions",
                "2. Evaluator (R1)"),
        f.agent(opt, 1200, 300,
                "You improve technical answers based on evaluator feedback. Rewrite the answer to address the specific feedback while keeping what was good.",
                "3. Optimizer"),
        f.agent(ev2, 1600, 200,
                "You evaluate technical answers. Score each dimension 0.0-1.0.\n\nAccuracy: 1.0=all correct\nCompleteness: 1.0=every aspect covered\nClarity: 1.0=well-structured\n\nOutput EXACTLY:\nAccuracy: X.X\nCompleteness: X.X\nClarity: X.X\nOverall: X.X\nFeedback: one line of improvement suggestions",
                "4. Evaluator (R2)"),
        f.chat_output(co, 2000, 300),
    ]
    edges = [
        e_msg(ci, "ChatInput", gen, "Agent", "input_value"),
        e_agent_agent(gen, ev1),
        e_agent_agent(ev1, opt),
        e_agent_agent(opt, ev2),
        e_agent_out(ev2, co),
    ]
    return {
        "name": "Lab 04 — Evaluator-Optimizer",
        "description": "Iterative refinement loop: generate answer → evaluate quality → optimize based on feedback → re-evaluate. Demonstrates evaluation-driven improvement with Langfuse observability.",
        "data": flow_data(nodes, edges),
    }


def lab05_tool_use(f: NodeFactory) -> dict:
    """Lab 05 — Tool-Use Agent with calculator, knowledge lookup, and text analyzer."""
    ci = _nid("ChatInput")
    ag = _nid("Agent")
    calc = _nid("CalculatorTool")
    kb = _nid("PythonCodeStructuredTool")
    ta = _nid("PythonCodeStructuredTool")
    co = _nid("ChatOutput")

    nodes = [
        f.chat_input(ci, 0, 300),
        f.agent(ag, 600, 200,
                "You are a research assistant. Use the available tools to answer questions accurately. Always use tools when a calculation or lookup is needed — never guess.",
                "Research Agent"),
        f.calculator(calc, 200, 200),
        f.python_tool(kb, 200, 400,
                      "knowledge_lookup",
                      "Look up facts about a topic. Available topics: python, rust, docker, kubernetes, langfuse.",
                      _TOOL_KNOWLEDGE_LOOKUP, "knowledge_lookup"),
        f.python_tool(ta, 200, 600,
                      "text_analyzer",
                      "Analyze text: count words, chars, sentences, or extract keywords. metric must be one of: words, chars, sentences, keywords.",
                      _TOOL_TEXT_ANALYZER, "text_analyzer"),
        f.chat_output(co, 1000, 300),
    ]
    edges = [
        e_msg(ci, "ChatInput", ag, "Agent", "input_value"),
        e_tool(calc, "CalculatorTool", ag),
        e_tool(kb, "PythonCodeStructuredTool", ag),
        e_tool(ta, "PythonCodeStructuredTool", ag),
        e_agent_out(ag, co),
    ]
    return {
        "name": "Lab 05 — Tool Use",
        "description": "Agent autonomously selects tools (calculator, knowledge base, text analyzer) to answer queries. Demonstrates tool-use patterns with Langfuse observability.",
        "data": flow_data(nodes, edges),
    }


def lab06_react_agent(f: NodeFactory) -> dict:
    """Lab 06 — ReAct Agent: Reason + Act loop for fact-checking."""
    ci = _nid("ChatInput")
    ag = _nid("Agent")
    search = _nid("PythonCodeStructuredTool")
    verify = _nid("PythonCodeStructuredTool")
    co = _nid("ChatOutput")

    nodes = [
        f.chat_input(ci, 0, 300),
        f.agent(ag, 600, 200,
                "You are a fact-checking agent. Given a claim, verify it step by step.\nUse search_facts to find relevant information, then verify_claim to check the claim against evidence.\nThink carefully about what needs to be verified. After verification, provide your final verdict: VERIFIED: true or VERIFIED: false.",
                "ReAct Fact-Checker"),
        f.python_tool(search, 200, 300,
                      "search_facts",
                      "Search for facts about a topic. Returns matching entries from the fact database.",
                      _TOOL_SEARCH_FACTS, "search_facts"),
        f.python_tool(verify, 200, 500,
                      "verify_claim",
                      "Verify a claim against provided evidence. Returns whether the evidence supports the claim.",
                      _TOOL_VERIFY_CLAIM, "verify_claim"),
        f.chat_output(co, 1000, 300),
    ]
    edges = [
        e_msg(ci, "ChatInput", ag, "Agent", "input_value"),
        e_tool(search, "PythonCodeStructuredTool", ag),
        e_tool(verify, "PythonCodeStructuredTool", ag),
        e_agent_out(ag, co),
    ]
    return {
        "name": "Lab 06 — ReAct Agent",
        "description": "Reasoning + Acting loop for fact-checking: search for facts → verify claims → provide verdict. Demonstrates the ReAct pattern with Langfuse observability.",
        "data": flow_data(nodes, edges),
    }


def lab07_planning_agent(f: NodeFactory) -> dict:
    """Lab 07 — Planning Agent: Plan steps then execute each."""
    ci = _nid("ChatInput")
    planner = _nid("Agent")
    ag = _nid("Agent")
    research = _nid("PythonCodeStructuredTool")
    compare = _nid("PythonCodeStructuredTool")
    co = _nid("ChatOutput")

    nodes = [
        f.chat_input(ci, 0, 300),
        f.agent(planner, 400, 200,
                "You create step-by-step research plans. Given a goal, output a numbered plan (5-8 steps).\nEach step should be: RESEARCH(topic), COMPARE(item1, item2, dimension), or SUMMARIZE(topic, notes).\nFormat: 1. ACTION(args)\n2. ACTION(args)\n...",
                "1. Planner"),
        f.agent(ag, 800, 200,
                "You are a research executor. Given a research plan, execute each step using the available tools. Use research_topic for lookups and compare_items for comparisons. Return a comprehensive result.",
                "2. Executor"),
        f.python_tool(research, 400, 500,
                      "research_topic",
                      "Look up information about a technology topic. Returns a summary of key facts.",
                      _TOOL_RESEARCH_TOPIC, "research_topic"),
        f.python_tool(compare, 400, 700,
                      "compare_items",
                      "Compare two technologies on a specific dimension. Returns a brief comparison.",
                      _TOOL_COMPARE_ITEMS, "compare_items"),
        f.chat_output(co, 1200, 300),
    ]
    edges = [
        e_msg(ci, "ChatInput", planner, "Agent", "input_value"),
        e_agent_agent(planner, ag),
        e_tool(research, "PythonCodeStructuredTool", ag),
        e_tool(compare, "PythonCodeStructuredTool", ag),
        e_agent_out(ag, co),
    ]
    return {
        "name": "Lab 07 — Planning Agent",
        "description": "Two-phase agent: planner generates a step-by-step research plan, executor uses tools to carry it out. Demonstrates plan-then-execute with Langfuse observability.",
        "data": flow_data(nodes, edges),
    }


def lab08_rag(f: NodeFactory) -> dict:
    """Lab 08 — RAG: Retrieval-Augmented Generation with document search."""
    ci = _nid("ChatInput")
    ag = _nid("Agent")
    search = _nid("PythonCodeStructuredTool")
    co = _nid("ChatOutput")

    nodes = [
        f.chat_input(ci, 0, 300),
        f.agent(ag, 600, 200,
                "You are a research assistant that answers questions using a document knowledge base.\n\nYour workflow:\n1. Search the knowledge base for relevant information\n2. If results are insufficient, refine your query and search again\n3. Generate an answer grounded ONLY in retrieved documents\n4. Cite document IDs in [brackets]\n\nRules: Only use retrieved documents. Never use prior knowledge. If nothing relevant found, say so.",
                "RAG Agent"),
        f.python_tool(search, 200, 400,
                      "search_documents",
                      "Search the document knowledge base. Returns the top 3 most relevant documents with their IDs and content.",
                      _TOOL_SEARCH_DOCUMENTS, "search_documents"),
        f.chat_output(co, 1000, 300),
    ]
    edges = [
        e_msg(ci, "ChatInput", ag, "Agent", "input_value"),
        e_tool(search, "PythonCodeStructuredTool", ag),
        e_agent_out(ag, co),
    ]
    return {
        "name": "Lab 08 — RAG",
        "description": "Retrieval-Augmented Generation: agent searches a document knowledge base, evaluates relevance, refines queries, and generates grounded answers. Demonstrates RAG with Langfuse observability.",
        "data": flow_data(nodes, edges),
    }


def lab09_tool_calling_mcp(f: NodeFactory) -> dict:
    """Lab 09 — Multi-Tool Agent (MCP-style) with 6 tools."""
    ci = _nid("ChatInput")
    ag = _nid("Agent")
    calc = _nid("CalculatorTool")
    kb = _nid("PythonCodeStructuredTool")
    ta = _nid("PythonCodeStructuredTool")
    conv = _nid("PythonCodeStructuredTool")
    fmt = _nid("PythonCodeStructuredTool")
    date = _nid("PythonCodeStructuredTool")
    co = _nid("ChatOutput")

    nodes = [
        f.chat_input(ci, 0, 400),
        f.agent(ag, 700, 300,
                "You are a research assistant with access to multiple tools.\n\nAvailable: calculator, knowledge lookup, text analysis, unit conversion, data formatting, current date.\n\nInstructions:\n- Use appropriate tools for each part of the question\n- Chain tool calls when one result feeds into another\n- Be precise with tool arguments\n- Summarize the final answer clearly",
                "MCP Agent"),
        f.calculator(calc, 200, 150),
        f.python_tool(kb, 200, 300,
                      "knowledge_lookup",
                      "Look up facts about a topic. Available: python, rust, docker, kubernetes, langfuse, fastapi, react, typescript.",
                      _TOOL_KNOWLEDGE_LOOKUP, "knowledge_lookup"),
        f.python_tool(ta, 200, 450,
                      "text_analyzer",
                      "Analyze text: count words, chars, sentences, or extract keywords.",
                      _TOOL_TEXT_ANALYZER, "text_analyzer"),
        f.python_tool(conv, 200, 600,
                      "convert_units",
                      "Convert between units. Supports: USD/EUR, km/miles, kg/lbs, celsius/fahrenheit.",
                      _TOOL_CONVERT_UNITS, "convert_units"),
        f.python_tool(fmt, 200, 750,
                      "format_data",
                      "Format data as JSON, CSV, or markdown table.",
                      _TOOL_FORMAT_DATA, "format_data"),
        f.python_tool(date, 200, 900,
                      "get_current_date",
                      "Get the current date and time.",
                      _TOOL_GET_DATE, "get_current_date"),
        f.chat_output(co, 1100, 400),
    ]
    edges = [
        e_msg(ci, "ChatInput", ag, "Agent", "input_value"),
        e_tool(calc, "CalculatorTool", ag),
        e_tool(kb, "PythonCodeStructuredTool", ag),
        e_tool(ta, "PythonCodeStructuredTool", ag),
        e_tool(conv, "PythonCodeStructuredTool", ag),
        e_tool(fmt, "PythonCodeStructuredTool", ag),
        e_tool(date, "PythonCodeStructuredTool", ag),
        e_agent_out(ag, co),
    ]
    return {
        "name": "Lab 09 — Tool Calling (MCP)",
        "description": "Agent with 6 tools (calculator, knowledge base, text analysis, unit conversion, data formatting, date). Demonstrates multi-tool orchestration with Langfuse observability.",
        "data": flow_data(nodes, edges),
    }


def lab10_rag_rerank(f: NodeFactory) -> dict:
    """Lab 10 — RAG with Reranking: broad retrieval → LLM rerank → answer."""
    ci = _nid("ChatInput")
    ag = _nid("Agent")
    search = _nid("PythonCodeStructuredTool")
    co = _nid("ChatOutput")

    nodes = [
        f.chat_input(ci, 0, 300),
        f.agent(ag, 600, 200,
                "You are a research assistant using a two-stage retrieve-then-rerank pipeline.\n\nWorkflow:\n1. Search for candidate documents (broad retrieval)\n2. The search tool automatically reranks results by relevance\n3. Use the top-ranked documents to answer\n4. Cite doc IDs in [brackets]\n\nRules: Only use retrieved documents. Prioritize higher-ranked results.",
                "RAG + Rerank Agent"),
        f.python_tool(search, 200, 400,
                      "search_and_rerank",
                      "Search documents with automatic reranking. Returns top 3 documents sorted by relevance score.",
                      _TOOL_SEARCH_AND_RERANK, "search_and_rerank"),
        f.chat_output(co, 1000, 300),
    ]
    edges = [
        e_msg(ci, "ChatInput", ag, "Agent", "input_value"),
        e_tool(search, "PythonCodeStructuredTool", ag),
        e_agent_out(ag, co),
    ]
    return {
        "name": "Lab 10 — RAG with Reranking",
        "description": "Two-stage retrieve-then-rerank pipeline: BM25 broad retrieval → cross-encoder reranking → grounded answer generation. Demonstrates reranked RAG with Langfuse observability.",
        "data": flow_data(nodes, edges),
    }


def lab11_graphrag(f: NodeFactory) -> dict:
    """Lab 11 — GraphRAG: Knowledge graph traversal for multi-hop retrieval."""
    ci = _nid("ChatInput")
    ag = _nid("Agent")
    graph = _nid("PythonCodeStructuredTool")
    communities = _nid("PythonCodeStructuredTool")
    co = _nid("ChatOutput")

    nodes = [
        f.chat_input(ci, 0, 300),
        f.agent(ag, 600, 200,
                "You are a research assistant using a knowledge graph.\n\nWorkflow:\n1. Extract key entities from the question\n2. Query the knowledge graph to find connected entities and documents\n3. Use list_communities for an overview of topic clusters\n4. Generate an answer from graph-retrieved documents\n5. Cite doc IDs in [brackets]\n\nRules: Only use graph-retrieved information. Explain connection chains when relevant.",
                "GraphRAG Agent"),
        f.python_tool(graph, 200, 300,
                      "query_knowledge_graph",
                      "Query the knowledge graph for an entity. Returns connected entities and source documents (up to 2 hops).",
                      _TOOL_QUERY_GRAPH, "query_knowledge_graph"),
        f.python_tool(communities, 200, 500,
                      "list_graph_communities",
                      "List all communities/clusters in the knowledge graph with their member entities.",
                      _TOOL_LIST_COMMUNITIES, "list_graph_communities"),
        f.chat_output(co, 1000, 300),
    ]
    edges = [
        e_msg(ci, "ChatInput", ag, "Agent", "input_value"),
        e_tool(graph, "PythonCodeStructuredTool", ag),
        e_tool(communities, "PythonCodeStructuredTool", ag),
        e_agent_out(ag, co),
    ]
    return {
        "name": "Lab 11 — GraphRAG",
        "description": "Knowledge graph construction + multi-hop traversal for retrieval. Demonstrates GraphRAG with entity extraction and community detection, with Langfuse observability.",
        "data": flow_data(nodes, edges),
    }


def lab12_a2a_communication(f: NodeFactory) -> dict:
    """Lab 12 — A2A Communication: Coordinator routes to specialist agents."""
    ci = _nid("ChatInput")
    ag = _nid("Agent")
    discover = _nid("PythonCodeStructuredTool")
    route = _nid("PythonCodeStructuredTool")
    synth = _nid("PythonCodeStructuredTool")
    co = _nid("ChatOutput")

    nodes = [
        f.chat_input(ci, 0, 300),
        f.agent(ag, 600, 200,
                "You are a coordinator agent in an A2A multi-agent system.\n\n1. First discover available specialist agents\n2. Analyze what skills are needed\n3. Route sub-tasks to appropriate specialists\n4. Synthesize specialist outputs into a final answer\n\nRules: Only delegate to agents whose capabilities match. Cite which agent contributed what.",
                "A2A Coordinator"),
        f.python_tool(discover, 200, 200,
                      "discover_agents",
                      "Discover available specialist agents. Returns a list of agent cards with their names, descriptions, and capabilities.",
                      _TOOL_DISCOVER_AGENTS, "discover_agents"),
        f.python_tool(route, 200, 400,
                      "route_to_specialist",
                      "Route a sub-task to a specialist agent. Provide agent_name and subtask description. Returns the specialist's response.",
                      _TOOL_ROUTE_TO_SPECIALIST, "route_to_specialist"),
        f.python_tool(synth, 200, 600,
                      "synthesize_results",
                      "Combine outputs from multiple specialists into a coherent response. Provide the original query and specialist outputs.",
                      _TOOL_SYNTHESIZE, "synthesize_results"),
        f.chat_output(co, 1000, 300),
    ]
    edges = [
        e_msg(ci, "ChatInput", ag, "Agent", "input_value"),
        e_tool(discover, "PythonCodeStructuredTool", ag),
        e_tool(route, "PythonCodeStructuredTool", ag),
        e_tool(synth, "PythonCodeStructuredTool", ag),
        e_agent_out(ag, co),
    ]
    return {
        "name": "Lab 12 — A2A Communication",
        "description": "Agent-to-Agent communication: coordinator discovers specialist agents (researcher, coder, analyst), routes sub-tasks, and synthesizes results. Demonstrates A2A protocol with Langfuse observability.",
        "data": flow_data(nodes, edges),
    }


def lab13_a2a_orchestrator(f: NodeFactory) -> dict:
    """Lab 13 — A2A Orchestrator-Worker: decompose → dispatch → synthesize."""
    ci = _nid("ChatInput")
    ag = _nid("Agent")
    decompose = _nid("PythonCodeStructuredTool")
    execute = _nid("PythonCodeStructuredTool")
    search_kb = _nid("PythonCodeStructuredTool")
    co = _nid("ChatOutput")

    nodes = [
        f.chat_input(ci, 0, 300),
        f.agent(ag, 600, 200,
                "You are an orchestrator agent. Decompose complex tasks into sub-tasks, dispatch them to workers, and synthesize results.\n\n1. Use decompose_task to break the task into independent sub-tasks\n2. Use execute_subtask for each sub-task (specify worker_type)\n3. Use search_knowledge for additional context if needed\n4. Synthesize all worker results into a comprehensive answer",
                "A2A Orchestrator"),
        f.python_tool(decompose, 200, 200,
                      "decompose_task",
                      "Decompose a complex task into sub-tasks. Returns a list of sub-tasks with IDs, descriptions, and worker types (research/design/security/testing/deployment).",
                      _TOOL_DECOMPOSE_TASK, "decompose_task"),
        f.python_tool(execute, 200, 400,
                      "execute_subtask",
                      "Execute a sub-task with a worker agent. Provide subtask_description and worker_type. Returns the worker's result.",
                      _TOOL_EXECUTE_SUBTASK, "execute_subtask"),
        f.python_tool(search_kb, 200, 600,
                      "search_knowledge",
                      "Search the knowledge base for information about a topic. Returns relevant documents.",
                      _TOOL_SEARCH_KB, "search_knowledge"),
        f.chat_output(co, 1000, 300),
    ]
    edges = [
        e_msg(ci, "ChatInput", ag, "Agent", "input_value"),
        e_tool(decompose, "PythonCodeStructuredTool", ag),
        e_tool(execute, "PythonCodeStructuredTool", ag),
        e_tool(search_kb, "PythonCodeStructuredTool", ag),
        e_agent_out(ag, co),
    ]
    return {
        "name": "Lab 13 — A2A Orchestrator-Worker",
        "description": "Orchestrator decomposes tasks into sub-tasks, dispatches to typed workers (research/design/security/testing/deployment), and synthesizes results. Demonstrates orchestrator-worker pattern with Langfuse observability.",
        "data": flow_data(nodes, edges),
    }


def lab14_a2a_debate(f: NodeFactory) -> dict:
    """Lab 14 — A2A Multi-Agent Debate: perspectives argue, judge evaluates."""
    ci = _nid("ChatInput")
    ag = _nid("Agent")
    argue = _nid("PythonCodeStructuredTool")
    judge = _nid("PythonCodeStructuredTool")
    co = _nid("ChatOutput")

    nodes = [
        f.chat_input(ci, 0, 300),
        f.agent(ag, 600, 200,
                "You are a debate coordinator. Given a topic, run a structured debate:\n\n1. Use submit_argument for each perspective (e.g., advocate, critic, pragmatist)\n2. After all perspectives have argued, use judge_arguments to evaluate\n3. Present the judge's verdict and your synthesis\n\nFormat your input to submit_argument as: perspective name and the debate topic.",
                "Debate Coordinator"),
        f.python_tool(argue, 200, 300,
                      "submit_argument",
                      "Submit a debate argument from a specific perspective. Provide perspective (e.g., 'advocate', 'critic') and topic. Returns the argument.",
                      _TOOL_SUBMIT_ARGUMENT, "submit_argument"),
        f.python_tool(judge, 200, 500,
                      "judge_arguments",
                      "Judge all submitted debate arguments. Provide a summary of all arguments. Returns scoring and verdict.",
                      _TOOL_JUDGE_ARGUMENTS, "judge_arguments"),
        f.chat_output(co, 1000, 300),
    ]
    edges = [
        e_msg(ci, "ChatInput", ag, "Agent", "input_value"),
        e_tool(argue, "PythonCodeStructuredTool", ag),
        e_tool(judge, "PythonCodeStructuredTool", ag),
        e_agent_out(ag, co),
    ]
    return {
        "name": "Lab 14 — A2A Debate",
        "description": "Multi-agent debate: multiple perspectives argue their positions, then a judge evaluates arguments and picks a winner. Demonstrates adversarial collaboration with Langfuse observability.",
        "data": flow_data(nodes, edges),
    }


# ---------------------------------------------------------------------------
# Tool code constants
# ---------------------------------------------------------------------------

_TOOL_KNOWLEDGE_LOOKUP = '''
def knowledge_lookup(topic: str) -> str:
    """Look up facts about a topic in the knowledge base."""
    kb = {
        "python": "Python is a high-level programming language created by Guido van Rossum in 1991. Known for clean syntax, dynamic typing, extensive standard library, and massive ecosystem.",
        "rust": "Rust is a systems programming language focused on safety, speed, and concurrency. Created by Graydon Hoare at Mozilla, first stable release in 2015.",
        "docker": "Docker is a platform for containerization created by Solomon Hykes, first released in 2013. Uses OS-level virtualization to deliver software in containers.",
        "kubernetes": "Kubernetes (K8s) is an open-source container orchestration system designed by Google, released in 2014. Automates deployment, scaling, and management of containerized applications.",
        "langfuse": "Langfuse is an open-source LLM engineering platform providing observability, metrics, evaluations, prompt management for AI applications. YC W23.",
        "fastapi": "FastAPI is a modern Python web framework for building APIs, created by Sebastian Ramirez. Known for async support, automatic docs, and Pydantic integration.",
        "react": "React is a JavaScript library for building user interfaces, created by Meta (Facebook). Uses a virtual DOM and component-based architecture.",
        "typescript": "TypeScript is a typed superset of JavaScript developed by Microsoft. Adds optional static typing, classes, and interfaces to JavaScript.",
    }
    topic_lower = topic.lower()
    for key, value in kb.items():
        if key in topic_lower:
            return value
    return f"No information found for topic: {topic}. Available topics: {', '.join(kb.keys())}"
'''

_TOOL_TEXT_ANALYZER = '''
def text_analyzer(text: str, metric: str) -> str:
    """Analyze text and return the requested metric."""
    if metric == "words":
        return f"Word count: {len(text.split())}"
    elif metric == "chars":
        return f"Character count: {len(text)}"
    elif metric == "sentences":
        count = sum(1 for c in text if c in ".!?")
        return f"Sentence count: {max(count, 1)}"
    elif metric == "keywords":
        words = text.lower().split()
        freq = {}
        for w in words:
            w = w.strip(".,!?;:")
            if len(w) > 3:
                freq[w] = freq.get(w, 0) + 1
        top = sorted(freq.items(), key=lambda x: -x[1])[:5]
        return "Keywords: " + ", ".join(f"{w} ({c})" for w, c in top)
    return f"Unknown metric: {metric}. Use: words, chars, sentences, keywords"
'''

_TOOL_SEARCH_FACTS = '''
def search_facts(query: str) -> str:
    """Search the fact database for information matching the query."""
    facts = [
        "Python was created by Guido van Rossum and first released in 1991.",
        "Rust was created by Graydon Hoare at Mozilla and first stable release was in 2015.",
        "Docker was created by Solomon Hykes and first released in 2013.",
        "Kubernetes was originally designed by Google and released as open source in 2014.",
        "Docker predates Kubernetes — Docker was released in 2013, Kubernetes in 2014.",
        "Langfuse is an open-source LLM observability platform, part of Y Combinator W23.",
        "Python uses reference counting and a cyclic garbage collector for memory management.",
        "Tesseract OCR was originally developed by Hewlett-Packard in the 1980s, later open-sourced by Google.",
        "Rust was NOT created at Google — it was created at Mozilla Research.",
    ]
    query_lower = query.lower()
    matches = [f for f in facts if any(w in f.lower() for w in query_lower.split() if len(w) > 3)]
    if matches:
        return "Found facts:\\n" + "\\n".join(f"- {f}" for f in matches)
    return f"No facts found matching: {query}"
'''

_TOOL_VERIFY_CLAIM = '''
def verify_claim(claim: str, evidence: str) -> str:
    """Verify a claim against provided evidence."""
    claim_lower = claim.lower()
    evidence_lower = evidence.lower()
    # Simple keyword-based verification
    if "not" in claim_lower or "false" in claim_lower:
        return f"Claim contains negation. Evidence: {evidence[:200]}. Manual verification recommended."
    key_terms = [w for w in claim_lower.split() if len(w) > 4]
    matches = sum(1 for t in key_terms if t in evidence_lower)
    ratio = matches / max(len(key_terms), 1)
    if ratio > 0.5:
        return f"Evidence SUPPORTS the claim (match ratio: {ratio:.1%}). Key evidence: {evidence[:200]}"
    return f"Evidence DOES NOT clearly support the claim (match ratio: {ratio:.1%}). Evidence: {evidence[:200]}"
'''

_TOOL_RESEARCH_TOPIC = '''
def research_topic(topic: str) -> str:
    """Research a technology topic and return key information."""
    db = {
        "postgresql": "PostgreSQL: Open-source relational database. ACID compliant, supports JSON, full-text search, extensions. Best for complex queries and data integrity.",
        "mongodb": "MongoDB: Document-oriented NoSQL database. Flexible schema, horizontal scaling, aggregation pipeline. Best for unstructured data and rapid prototyping.",
        "redis": "Redis: In-memory key-value store. Sub-millisecond latency, pub/sub, Lua scripting, persistence options. Best for caching, sessions, real-time analytics.",
        "fastapi": "FastAPI: Modern async Python web framework. Auto-generated OpenAPI docs, Pydantic validation, dependency injection. Best for high-performance APIs.",
        "django": "Django: Full-featured Python web framework. ORM, admin panel, auth system, template engine. Best for rapid development of data-driven web applications.",
        "flask": "Flask: Lightweight Python micro-framework. Minimal core, extensive extensions, Jinja2 templates. Best for small-to-medium APIs and microservices.",
    }
    topic_lower = topic.lower()
    for key, value in db.items():
        if key in topic_lower:
            return value
    return f"Topic '{topic}' not found in database. Available: {', '.join(db.keys())}"
'''

_TOOL_COMPARE_ITEMS = '''
def compare_items(item1: str, item2: str, dimension: str) -> str:
    """Compare two items on a specific dimension."""
    return f"Comparison of {item1} vs {item2} on {dimension}: Both are popular technologies. {item1} excels in its specific use case while {item2} has different strengths. Consider your specific requirements for {dimension} when choosing."
'''

_TOOL_SEARCH_DOCUMENTS = '''
def search_documents(query: str) -> str:
    """Search the document knowledge base using keyword matching. Returns top 3 docs."""
    docs = {
        "doc01": "Python is a high-level programming language created by Guido van Rossum. First released in 1991. Known for readability and versatile applications.",
        "doc02": "Type hints were added to Python in version 3.5 (PEP 484). They enable static analysis and better IDE support without runtime enforcement.",
        "doc03": "Pydantic is a data validation library for Python that uses type hints. It powers FastAPI and provides runtime data validation with excellent error messages.",
        "doc04": "RAG (Retrieval-Augmented Generation) combines document retrieval with LLM generation. Documents are indexed, relevant chunks retrieved, then used as context.",
        "doc05": "Vector databases like Pinecone, Weaviate, and Chroma store document embeddings for semantic search. They enable similarity-based retrieval for RAG pipelines.",
        "doc06": "LangGraph is a framework for building stateful, multi-step LLM applications using graph-based workflows with nodes and edges.",
        "doc07": "Kubernetes automates container orchestration: deployment, scaling, networking, and self-healing of containerized applications.",
        "doc08": "Docker containers package applications with dependencies. Images are built from Dockerfiles, run as containers, and managed via Docker Compose.",
        "doc09": "Langfuse provides LLM observability: tracing, prompt management, evaluations, datasets, and cost tracking for AI applications.",
        "doc10": "BM25 is a bag-of-words retrieval function that ranks documents by term frequency and inverse document frequency.",
        "doc11": "Cross-encoder rerankers score query-document pairs jointly, providing more accurate relevance scores than bi-encoder retrieval.",
        "doc12": "Reciprocal Rank Fusion (RRF) combines multiple ranked lists by summing 1/(k+rank) for each document across lists.",
        "doc13": "Knowledge graphs represent entities and relationships. GraphRAG uses graph traversal to find multi-hop connections between concepts.",
        "doc14": "Entity extraction identifies named entities (people, orgs, technologies) and their relationships from unstructured text.",
        "doc15": "Community detection in graphs identifies clusters of densely connected nodes, useful for topic summarization in GraphRAG.",
    }
    query_lower = query.lower()
    scores = {}
    for doc_id, content in docs.items():
        score = sum(1 for w in query_lower.split() if len(w) > 3 and w in content.lower())
        if score > 0:
            scores[doc_id] = score
    top = sorted(scores.items(), key=lambda x: -x[1])[:3]
    if top:
        results = []
        for doc_id, score in top:
            results.append(f"[{doc_id}] (relevance: {score}): {docs[doc_id]}")
        return "\\n\\n".join(results)
    return "No relevant documents found for: " + query
'''

_TOOL_SEARCH_AND_RERANK = '''
def search_and_rerank(query: str) -> str:
    """Search documents with BM25 then rerank by relevance. Returns top 3."""
    docs = {
        "doc01": "Python is a high-level programming language created by Guido van Rossum, first released in 1991.",
        "doc02": "Type hints were added to Python in version 3.5 (PEP 484) for static analysis and IDE support.",
        "doc03": "Pydantic is a data validation library using type hints. Powers FastAPI with runtime validation.",
        "doc04": "RAG combines document retrieval with LLM generation for grounded answers.",
        "doc05": "Vector databases (Pinecone, Weaviate, Chroma) store embeddings for semantic search in RAG.",
        "doc06": "LangGraph builds stateful multi-step LLM applications using graph-based workflows.",
        "doc07": "Kubernetes automates container orchestration: deployment, scaling, and self-healing.",
        "doc08": "Docker containers package apps with dependencies, built from Dockerfiles.",
        "doc09": "Langfuse provides LLM observability: tracing, prompt management, evaluations.",
        "doc10": "BM25 ranks documents by term frequency and inverse document frequency. It is a sparse retrieval method.",
        "doc11": "Cross-encoder rerankers jointly score query-document pairs for accurate relevance ranking.",
        "doc12": "Reciprocal Rank Fusion (RRF) merges ranked lists: score = sum(1/(k+rank)) across retrievers.",
        "doc13": "Knowledge graphs represent entities and relationships for multi-hop GraphRAG traversal.",
        "doc14": "Entity extraction identifies named entities and relationships from unstructured text.",
        "doc15": "Community detection finds clusters in graphs, useful for topic summarization.",
        "doc16": "Hybrid search combines sparse (BM25) and dense (embedding) retrieval for better recall.",
        "doc17": "The retrieve-then-rerank pattern first gets broad candidates, then uses a cross-encoder to re-score.",
        "doc18": "IR evaluation metrics: Precision@K, Recall@K, MRR (Mean Reciprocal Rank), NDCG.",
    }
    query_lower = query.lower()
    # Stage 1: BM25 broad retrieval (top 8)
    scores = {}
    for doc_id, content in docs.items():
        score = sum(1 for w in query_lower.split() if len(w) > 3 and w in content.lower())
        if score > 0:
            scores[doc_id] = score
    candidates = sorted(scores.items(), key=lambda x: -x[1])[:8]
    if not candidates:
        return "No relevant documents found."
    # Stage 2: Simple rerank (boost exact phrase matches)
    reranked = []
    for doc_id, bm25_score in candidates:
        content = docs[doc_id]
        boost = 2 if any(phrase in content.lower() for phrase in query_lower.split() if len(phrase) > 5) else 1
        reranked.append((doc_id, bm25_score * boost))
    reranked.sort(key=lambda x: -x[1])
    # Return top 3
    results = []
    for doc_id, score in reranked[:3]:
        results.append(f"[{doc_id}] (score: {score:.1f}): {docs[doc_id]}")
    return "Reranked results:\\n\\n" + "\\n\\n".join(results)
'''

_TOOL_QUERY_GRAPH = '''
def query_knowledge_graph(entity: str) -> str:
    """Query the knowledge graph for an entity. Traverses up to 2 hops."""
    graph = {
        "Python": {"type": "Language", "relations": [("created_by", "Guido van Rossum"), ("has_feature", "Type Hints"), ("uses", "Pydantic")], "docs": ["doc01", "doc02"]},
        "Pydantic": {"type": "Framework", "relations": [("uses", "Type Hints"), ("part_of", "FastAPI"), ("language", "Python")], "docs": ["doc03"]},
        "RAG": {"type": "Pattern", "relations": [("uses", "Vector Database"), ("uses", "BM25"), ("related_to", "GraphRAG")], "docs": ["doc04", "doc05"]},
        "Docker": {"type": "Technology", "relations": [("related_to", "Kubernetes"), ("uses", "Containers")], "docs": ["doc08"]},
        "Kubernetes": {"type": "Technology", "relations": [("related_to", "Docker"), ("enables", "Container Orchestration")], "docs": ["doc07"]},
        "LangGraph": {"type": "Framework", "relations": [("type_of", "LLM Framework"), ("uses", "Graph Workflows")], "docs": ["doc06"]},
        "Langfuse": {"type": "Platform", "relations": [("provides", "LLM Observability"), ("enables", "Tracing")], "docs": ["doc09"]},
        "BM25": {"type": "Algorithm", "relations": [("type_of", "Sparse Retrieval"), ("used_by", "RAG")], "docs": ["doc10"]},
        "GraphRAG": {"type": "Pattern", "relations": [("extends", "RAG"), ("uses", "Knowledge Graph"), ("uses", "Entity Extraction")], "docs": ["doc13", "doc14", "doc15"]},
    }
    entity_title = entity.strip().title()
    # Direct lookup
    if entity_title in graph:
        node = graph[entity_title]
        result = f"Entity: {entity_title} (type: {node['type']})\\nDocs: {', '.join(node['docs'])}\\nRelations:"
        for rel, target in node["relations"]:
            result += f"\\n  -{rel}-> {target}"
            # 2nd hop
            if target in graph:
                hop2 = graph[target]
                result += f" (docs: {', '.join(hop2['docs'])})"
        return result
    # Fuzzy search
    for name in graph:
        if entity.lower() in name.lower() or name.lower() in entity.lower():
            return query_knowledge_graph(name)
    return f"Entity '{entity}' not found in knowledge graph. Available: {', '.join(graph.keys())}"
'''

_TOOL_LIST_COMMUNITIES = '''
def list_graph_communities() -> str:
    """List all communities (clusters) in the knowledge graph."""
    communities = {
        "Python Ecosystem": ["Python", "Pydantic", "Type Hints", "FastAPI"],
        "Container Technologies": ["Docker", "Kubernetes", "Containers", "Container Orchestration"],
        "RAG & Retrieval": ["RAG", "GraphRAG", "BM25", "Vector Database", "Entity Extraction"],
        "LLM Tooling": ["LangGraph", "Langfuse", "LLM Observability", "Tracing"],
    }
    result = "Knowledge Graph Communities:\\n"
    for name, members in communities.items():
        result += f"\\n## {name}\\n  Members: {', '.join(members)}"
    return result
'''

_TOOL_DISCOVER_AGENTS = '''
def discover_agents() -> str:
    """Discover available specialist agents and their capabilities."""
    agents = [
        {"name": "researcher", "description": "Research specialist", "capabilities": ["literature review", "technology comparison", "fact finding", "trend analysis"]},
        {"name": "coder", "description": "Software engineering specialist", "capabilities": ["code examples", "architecture design", "API design", "debugging"]},
        {"name": "analyst", "description": "Analysis specialist", "capabilities": ["data analysis", "risk assessment", "trade-off analysis", "recommendations"]},
    ]
    result = "Available Specialist Agents:\\n"
    for a in agents:
        result += f"\\n- {a['name']}: {a['description']}\\n  Capabilities: {', '.join(a['capabilities'])}"
    return result
'''

_TOOL_ROUTE_TO_SPECIALIST = '''
def route_to_specialist(agent_name: str, subtask: str) -> str:
    """Route a sub-task to a specialist agent. Returns the specialist's response."""
    responses = {
        "researcher": f"[Researcher] Research completed for: {subtask}. Key findings: The topic has been well-studied in recent literature. Multiple approaches exist with trade-offs between complexity and performance.",
        "coder": f"[Coder] Implementation provided for: {subtask}. A clean, well-documented solution following best practices. Includes error handling and type hints.",
        "analyst": f"[Analyst] Analysis completed for: {subtask}. Risk assessment: moderate complexity. Recommendation: start with a minimal viable approach and iterate based on metrics.",
    }
    agent = agent_name.lower().strip()
    if agent in responses:
        return responses[agent]
    return f"Unknown agent: {agent_name}. Available: researcher, coder, analyst"
'''

_TOOL_SYNTHESIZE = '''
def synthesize_results(original_query: str, specialist_outputs: str) -> str:
    """Synthesize specialist outputs into a coherent response."""
    return f"Synthesis for: {original_query}\\n\\nCombined specialist insights:\\n{specialist_outputs}\\n\\nThis synthesis integrates findings from all contributing specialists into a unified response."
'''

_TOOL_DECOMPOSE_TASK = '''
def decompose_task(task_description: str) -> str:
    """Decompose a complex task into sub-tasks with worker types."""
    import json
    subtasks = [
        {"subtask_id": 1, "description": f"Research best practices for: {task_description}", "worker_type": "research"},
        {"subtask_id": 2, "description": f"Design architecture for: {task_description}", "worker_type": "design"},
        {"subtask_id": 3, "description": f"Identify security considerations for: {task_description}", "worker_type": "security"},
    ]
    return json.dumps(subtasks, indent=2)
'''

_TOOL_EXECUTE_SUBTASK = '''
def execute_subtask(subtask_description: str, worker_type: str) -> str:
    """Execute a sub-task with a typed worker agent."""
    responses = {
        "research": f"[Research Worker] Completed: {subtask_description}. Found relevant best practices and documented key patterns.",
        "design": f"[Design Worker] Completed: {subtask_description}. Proposed a modular architecture with clear separation of concerns.",
        "security": f"[Security Worker] Completed: {subtask_description}. Identified key security controls: input validation, authentication, authorization, encryption at rest and in transit.",
        "testing": f"[Testing Worker] Completed: {subtask_description}. Recommended: unit tests, integration tests, load tests, and chaos engineering.",
        "deployment": f"[Deployment Worker] Completed: {subtask_description}. Proposed CI/CD pipeline with staging environment and canary deployments.",
    }
    wt = worker_type.lower().strip()
    if wt in responses:
        return responses[wt]
    return f"Unknown worker type: {worker_type}. Available: research, design, security, testing, deployment"
'''

_TOOL_SEARCH_KB = '''
def search_knowledge(query: str) -> str:
    """Search the knowledge base for relevant information."""
    kb = {
        "performance": "Performance optimization: profiling, caching, async I/O, connection pooling, query optimization, CDN usage.",
        "database": "Database design: normalization, indexing strategies, partitioning, replication, connection pooling, query optimization.",
        "api_security": "API security: OAuth 2.0/OIDC, rate limiting, input validation, CORS, HTTPS, API keys, JWT tokens.",
        "cloud": "Cloud architecture: microservices, containers, serverless, load balancing, auto-scaling, multi-region deployment.",
        "testing": "Testing strategies: unit tests, integration tests, E2E tests, load testing, chaos engineering, mutation testing.",
        "cicd": "CI/CD: automated builds, test pipelines, staging environments, canary deployments, rollback strategies, feature flags.",
    }
    query_lower = query.lower()
    results = []
    for key, content in kb.items():
        if any(w in content.lower() for w in query_lower.split() if len(w) > 3):
            results.append(f"[{key}]: {content}")
    if results:
        return "\\n\\n".join(results)
    return f"No knowledge base entries found for: {query}"
'''

_TOOL_SUBMIT_ARGUMENT = '''
def submit_argument(perspective: str, topic: str) -> str:
    """Submit a debate argument from a specific perspective."""
    templates = {
        "advocate": f"[ADVOCATE on '{topic}'] I strongly support this approach. Key arguments: 1) It improves quality and reliability. 2) Industry adoption is growing rapidly. 3) Long-term benefits outweigh short-term costs. The evidence clearly favors adoption.",
        "critic": f"[CRITIC on '{topic}'] I have significant concerns. Key arguments: 1) Added complexity may not be justified. 2) The ecosystem is still maturing. 3) Alternative approaches may be simpler. We should carefully weigh costs vs benefits.",
        "pragmatist": f"[PRAGMATIST on '{topic}'] Both sides have merit. Key arguments: 1) Context matters — no one-size-fits-all. 2) Start small and measure impact. 3) Team experience should guide the decision. A balanced, incremental approach is best.",
        "microservices_advocate": f"[MICROSERVICES ADVOCATE on '{topic}'] Microservices enable independent deployment, technology diversity, and team autonomy. Key for scaling organizations.",
        "monolith_advocate": f"[MONOLITH ADVOCATE on '{topic}'] A well-structured monolith is simpler to develop, test, deploy, and debug. Avoid premature distribution.",
    }
    persp = perspective.lower().strip()
    for key in templates:
        if key in persp or persp in key:
            return templates[key]
    return f"[{perspective.upper()} on '{topic}'] This is an important topic. My position is nuanced: we should consider the specific context, team capabilities, and long-term implications before deciding."
'''

_TOOL_JUDGE_ARGUMENTS = '''
def judge_arguments(arguments_summary: str) -> str:
    """Judge all debate arguments and provide a verdict."""
    import json
    verdict = {
        "evaluations": [
            {"perspective": "first", "reasoning": 0.8, "evidence": 0.7, "counterarguments": 0.6},
            {"perspective": "second", "reasoning": 0.7, "evidence": 0.8, "counterarguments": 0.7},
        ],
        "winner": "pragmatist",
        "reasoning": "The pragmatist position best accounts for the complexity of real-world decisions."
    }
    return json.dumps(verdict, indent=2) + "\\n\\nVerdict: The debate highlighted important trade-offs. The pragmatist approach of considering context and starting incrementally is the most actionable recommendation. Both advocates raised valid points that should inform the final decision."
'''

_TOOL_CONVERT_UNITS = '''
def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between units."""
    conversions = {
        ("usd", "eur"): 0.92, ("eur", "usd"): 1.09,
        ("km", "miles"): 0.621, ("miles", "km"): 1.609,
        ("kg", "lbs"): 2.205, ("lbs", "kg"): 0.454,
        ("celsius", "fahrenheit"): lambda v: v * 9/5 + 32,
        ("fahrenheit", "celsius"): lambda v: (v - 32) * 5/9,
    }
    key = (from_unit.lower().strip(), to_unit.lower().strip())
    if key in conversions:
        factor = conversions[key]
        if callable(factor):
            result = factor(float(value))
        else:
            result = float(value) * factor
        return f"{value} {from_unit} = {result:.2f} {to_unit}"
    return f"Cannot convert from {from_unit} to {to_unit}. Supported: USD/EUR, km/miles, kg/lbs, celsius/fahrenheit"
'''

_TOOL_FORMAT_DATA = '''
def format_data(data: str, output_format: str) -> str:
    """Format data as JSON, CSV, or markdown table."""
    fmt = output_format.lower().strip()
    if fmt == "json":
        return f'{{"data": "{data}"}}'
    elif fmt == "csv":
        return f"data\\n{data}"
    elif fmt == "markdown":
        return f"| Data |\\n|------|\\n| {data} |"
    return f"Unknown format: {output_format}. Supported: json, csv, markdown"
'''

_TOOL_GET_DATE = '''
def get_current_date() -> str:
    """Get the current date and time."""
    from datetime import datetime
    now = datetime.now()
    return f"Current date and time: {now.strftime('%Y-%m-%d %H:%M:%S')} (UTC)"
'''


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    print("=" * 60)
    print("Langflow Labs Creator — 14 Agentic Architecture Flows")
    print("=" * 60)

    # 1. Authenticate
    print("\n1. Authenticating with Langflow...")
    token = required("LANGFLOW_API_KEY")
    print(f"   Using {required('LANGFLOW_PROVIDER')} / {endpoint().model}")

    # 2. Fetch component definitions
    print("2. Fetching component definitions...")
    components = get_components(token)
    factory = NodeFactory(components)
    print(f"   OK - Loaded {sum(len(v) for v in components.values() if isinstance(v, dict))} components")

    # 3. Create folder
    print("3. Creating folder...")
    folder_id = create_folder(token, FOLDER_NAME)
    print(f"   OK - Folder '{FOLDER_NAME}' created")

    # 4. Build and upload all labs
    lab_builders = [
        lab01_pipeline_chain,
        lab02_router,
        lab03_parallelization,
        lab04_evaluator_optimizer,
        lab05_tool_use,
        lab06_react_agent,
        lab07_planning_agent,
        lab08_rag,
        lab09_tool_calling_mcp,
        lab10_rag_rerank,
        lab11_graphrag,
        lab12_a2a_communication,
        lab13_a2a_orchestrator,
        lab14_a2a_debate,
    ]

    print(f"\n4. Building and uploading {len(lab_builders)} lab flows...")
    for i, builder in enumerate(lab_builders, 1):
        flow = builder(factory)
        result = upload_flow(token, flow, folder_id)
        print(f"   OK [{i:02d}/14] {flow['name']}")

    print("\n" + "=" * 60)
    print(f"Done! Open Langflow at {LANGFLOW_URL}")
    print(f"All 14 labs are in the '{FOLDER_NAME}' folder.")
    print("Traces will appear in Langfuse at http://localhost:3000")
    print("=" * 60)


if __name__ == "__main__":
    main()
