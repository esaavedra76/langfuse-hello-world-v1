"""
Lab 05 - Tool-Use Agent (Google ADK) [BAREBONE]

Self-contained ADK LlmAgent with function tools that proxy to an MCP server.
Requires: docker compose up -d mcp-tools-server
"""

import asyncio
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()


def _load_prompt(name: str, default: str) -> str:
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            return langfuse.get_prompt(name).prompt
        except Exception:
            pass
    return default


_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MCP_URL = os.getenv("MCP_TOOLS_SERVER_URL", "http://localhost:8002/mcp")

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types
from fastmcp import Client

QUERIES = [
    "What is Python and how many characters are in its description?",
    "Calculate 15% of 2500 and tell me about Docker.",
    "How many words are in the Rust description? Also, what's 42 * 17?",
]

FRAMEWORK = "google-adk"


def _call_mcp(tool: str, args: dict) -> str:
    async def _do():
        async with Client(MCP_URL) as client:
            result = await client.call_tool(tool, args)
            texts = [c.text for c in result.content if hasattr(c, "text")]
            return "\n".join(texts) if texts else "(empty result)"

    try:
        return asyncio.run(_do())
    except Exception as e:
        return f"Error calling MCP tool '{tool}': {e}"


def calculator(expression: str) -> str:
    """Evaluate a math expression.

    Args:
        expression: Python-syntax math expression.
    """
    return _call_mcp("calculator", {"expression": expression})


def knowledge_lookup(topic: str) -> str:
    """Look up a tech topic.

    Args:
        topic: Topic name.
    """
    return _call_mcp("knowledge_lookup", {"topic": topic})


def text_analyzer(text: str, metric: str) -> str:
    """Analyze text.

    Args:
        text: The text.
        metric: words, chars, sentences or keywords.
    """
    return _call_mcp("text_analyzer", {"text": text, "metric": metric})


model = LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA_BASE)
agent = LlmAgent(
    name="research_assistant",
    model=model,
    instruction=_load_prompt("lab05_research_assistant", "You are a research assistant. Use the available tools to answer questions accurately. Never guess — always use the tools."),
    tools=[calculator, knowledge_lookup, text_analyzer],
)


def run_agent(agent, text: str, *, app: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name=app)

    async def _run():
        session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
        content = types.Content(role="user", parts=[types.Part(text=text)])
        out = ""
        async for event in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
            if event.is_final_response() and event.content and event.content.parts:
                out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


@observe(name="tool-use-agent", as_type="agent")
def answer_query(query: str) -> str:
    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "tool-use", "framework": FRAMEWORK, "mcp_url": MCP_URL},
    )
    t0 = time.perf_counter()
    result = run_agent(agent, query, app="lab05-barebone")
    elapsed = time.perf_counter() - t0
    langfuse.update_current_span(output=result, metadata={"elapsed_s": round(elapsed, 2)})
    score_trace("tool-usage", 1.0)
    return result


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 05: Tool-Use (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}  |  MCP: {MCP_URL}")
    print("=" * 70)

    for i, query in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}  Q{i}: {query}")
        with propagate_attributes(tags=["lab-05", "tool-use", FRAMEWORK, "barebone"]):
            answer = answer_query(query)
        print(f"  [Answer] {answer[:300]}")

    langfuse.flush()
    print("=" * 70)
