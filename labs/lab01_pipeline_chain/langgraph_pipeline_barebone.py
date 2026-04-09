"""
Lab 01 - Pipeline / Prompt Chain (LangGraph) [BAREBONE]

Three-stage customer feedback processing pipeline:
  1. Extract key issues from raw feedback
  2. Classify sentiment and urgency
  3. Generate action summary with recommendations

Self-contained script — no imports from shared project modules.
Uses LangGraph StateGraph with raw Ollama HTTP calls and Langfuse tracing.
"""

import os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()
# ── Prompt loading (supports PROMPT_SOURCE=langfuse) ─────────────────────

def _load_prompt(name: str, default: str) -> str:
    """Load prompt from Langfuse if PROMPT_SOURCE=langfuse, else use default."""
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            prompt = langfuse.get_prompt(name)
            return prompt.prompt
        except Exception:
            pass
    return default


_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

import requests
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# ── Test data ──────────────────────────────────────────────────────────────

FEEDBACK_SAMPLES = [
    "The checkout process kept crashing on mobile. I lost my cart twice and almost gave up. Please fix this ASAP!",
    "Love the new dashboard design! The analytics are much clearer now. Would be great to add export to PDF.",
    "Delivery was on time and packaging was fine. Nothing special but no complaints either.",
]

# ── Inline prompts ─────────────────────────────────────────────────────────

EXTRACT_PROMPT = _load_prompt("lab01_extract_issues", "You extract key issues from customer feedback. List each issue as a bullet point. Be concise.")
CLASSIFY_PROMPT = _load_prompt("lab01_classify_feedback", "You classify feedback. Given extracted issues, output exactly:\nSentiment: positive|negative|neutral\nUrgency: high|medium|low\nReason: one line explanation")
SUMMARIZE_PROMPT = _load_prompt("lab01_summarize_actions", "You write action summaries. Given the original feedback, extracted issues, and classification, write a 2-3 sentence action summary with specific recommendations.")

# ── Framework setup ────────────────────────────────────────────────────────

FRAMEWORK = "langgraph"


def call_llm(messages, max_tokens=2048, temperature=0.7):
    """Call the LLM — auto-detects provider from LLM_PROVIDER."""
    if _PROVIDER == "gcp":
        api_key = os.environ["GEMINI_API_KEY"]
        contents, sys_parts = [], []
        for msg in messages:
            if msg["role"] == "system":
                sys_parts.append({"text": msg["content"] if isinstance(msg["content"], str) else str(msg["content"])})
                continue
            parts = []
            c = msg.get("content", "")
            if isinstance(c, str):
                parts.append({"text": c})
            for img in msg.get("images", []):
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": img}})
            if parts:
                contents.append({"role": "model" if msg["role"] == "assistant" else "user", "parts": parts})
        body = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}}
        if sys_parts:
            body["systemInstruction"] = {"parts": sys_parts}
        resp = requests.post(
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/{MODEL}:generateContent?key={api_key}",
            json=body, headers={"Content-Type": "application/json"}, timeout=300,
        )
        resp.raise_for_status()
        return "".join(p.get("text", "") for p in resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", []))
    # Default: Ollama native API
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": messages, "think": False, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }, timeout=300)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    """Langfuse-traced LLM call — logs input, output, model, and token usage."""
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
        metadata={"provider": "ollama"},
    )
    content = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content)
    return content


# ── Scoring ────────────────────────────────────────────────────────────────

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# ── Graph state & nodes ───────────────────────────────────────────────────

class PipelineState(TypedDict):
    feedback: str
    issues: str
    classification: str
    summary: str


@observe(name="extract-issues")
def extract_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": EXTRACT_PROMPT},
        {"role": "user", "content": state["feedback"]},
    ])
    langfuse.update_current_span(output=content)
    return {"issues": content}


@observe(name="classify-feedback")
def classify_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": CLASSIFY_PROMPT},
        {"role": "user", "content": f"Original feedback: {state['feedback']}\n\nExtracted issues:\n{state['issues']}"},
    ])
    langfuse.update_current_span(output=content)
    return {"classification": content}


@observe(name="summarize-actions")
def summarize_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": SUMMARIZE_PROMPT},
        {"role": "user", "content": f"Feedback: {state['feedback']}\nIssues: {state['issues']}\nClassification: {state['classification']}"},
    ])
    langfuse.update_current_span(output=content)
    return {"summary": content}


# ── Build graph: extract -> classify -> summarize ──────────────────────────

graph = StateGraph(PipelineState)
graph.add_node("extract", extract_node)
graph.add_node("classify", classify_node)
graph.add_node("summarize", summarize_node)
graph.add_edge(START, "extract")
graph.add_edge("extract", "classify")
graph.add_edge("classify", "summarize")
graph.add_edge("summarize", END)
pipeline = graph.compile()


# ── Pipeline ───────────────────────────────────────────────────────────────

@observe(name="pipeline-chain", as_type="chain")
def run_pipeline(feedback: str) -> dict:
    langfuse.update_current_span(
        input=feedback,
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK},
    )

    result = pipeline.invoke(
        {"feedback": feedback, "issues": "", "classification": "", "summary": ""}
    )

    cls = result["classification"]

    # Score: pipeline-completeness
    has_sentiment = any(w in cls.lower() for w in ["positive", "negative", "neutral"])
    score_trace(
        "pipeline-completeness",
        1.0 if has_sentiment else 0.5,
        comment="All stages produced output" if has_sentiment else "Classification may be incomplete",
    )

    # Score: classification-valid (BOOLEAN)
    has_urgency = any(w in cls.lower() for w in ["high", "medium", "low"])
    score_trace(
        "classification-valid",
        has_sentiment and has_urgency,
        data_type="BOOLEAN",
        comment="Format check: sentiment and urgency present",
    )

    langfuse.update_current_span(output=result["summary"])
    return {
        "issues": result["issues"],
        "classification": result["classification"],
        "summary": result["summary"],
    }


# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print(f"  Lab 01: Pipeline / Prompt Chain (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, feedback in enumerate(FEEDBACK_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(FEEDBACK_SAMPLES)}")
        print(f"  Feedback: {feedback[:80]}...")

        with propagate_attributes(tags=["lab-01", "pipeline", FRAMEWORK, "barebone"]):
            result = run_pipeline(feedback)

        for key, val in result.items():
            display = val[:300] + ("..." if len(val) > 300 else "")
            print(f"  [{key}] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
