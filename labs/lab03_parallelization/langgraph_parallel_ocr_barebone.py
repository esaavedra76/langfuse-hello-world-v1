"""
Lab 03 - Parallelization — OCR Document Multi-Analysis - Barebone (LangGraph)

SELF-CONTAINED script -- no shared-module imports.
Fan-out from START to 3 parallel analysis nodes, fan-in to an
aggregator node, then END.

Uses raw HTTP requests to Ollama for LLM calls.
"""

import os, sys, time, requests

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()

MODEL = os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

FRAMEWORK = "langgraph"

# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------
OCR_SAMPLES = [
    {
        "source_type": "invoice",
        "ocr_text": "INVOICE INV-2026-0042\nDate: April 1, 2026\nCustomer: Acme Corp.\n\nItem              Qty    Unit Price    Total\nWidget A           3      $12.99       $38.97\nGadget B           1      $49.50       $49.50\nConnector C        5      $3.25        $16.25\n\nTOTAL: $104.72",
    },
    {
        "source_type": "report",
        "ocr_text": "Q1 2026 - PERFORMANCE SUMMARY REPORT\nDataFlow Analytics - Internal\nApril 1, 2026\n\nKey Metrics\nRevenue: $1.24M (+12% QoQ)\nActive Users: 8,420 (+18% QoQ)\nUptime: 99.97%\nAvg Response Time: 142ms (-8% QoQ)\n\nHighlights\n- Launched v3.2 with real-time dashboards\n- Onboarded 3 enterprise clients\n- Reduced infrastructure costs by 15%\n\nAction Items\n1. Scale ingestion pipeline to 50K events/sec\n2. Complete SOC 2 Type II audit by June\n3. Hire 2 senior backend engineers",
    },
]

# ---------------------------------------------------------------------------
# Inline prompts
# ---------------------------------------------------------------------------
ENTITIES_PROMPT = (
    "Extract all named entities from this OCR text. List each as:\n"
    "- PERSON: name\n"
    "- ORG: organization\n"
    "- DATE: date\n"
    "- MONEY: amount\n"
    "- ID: identifier"
)

KVPAIRS_PROMPT = (
    "Extract all key-value pairs from this OCR text. Output each as:\n"
    "Key: Value\n"
    "Include dates, amounts, names, IDs, and any labeled fields."
)

ANOMALIES_PROMPT = (
    "Analyze this OCR text for anomalies, errors, or missing information. Check for:\n"
    "- Math errors (do line items add up to the total?)\n"
    "- Missing required fields\n"
    "- Formatting inconsistencies\n"
    "- Suspicious or unusual values\n"
    'Output: list of findings, or "No anomalies detected" if clean.'
)

AGGREGATE_PROMPT = (
    "Combine these analysis results into a unified document profile. Format:\n"
    "## Entities\n...\n## Extracted Fields\n...\n## Anomalies\n...\n"
    "## Summary\nOne-paragraph document summary."
)

# ---------------------------------------------------------------------------
# Inline helpers
# ---------------------------------------------------------------------------

def call_llm(messages: list[dict], *, model: str = MODEL) -> str:
    """Raw Ollama /v1/chat/completions call."""
    resp = requests.post(
        f"{OLLAMA_BASE}/v1/chat/completions",
        json={"model": model, "messages": messages, "max_tokens": 2048, "temperature": 0.7},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def score_trace(name: str, value: float, comment: str = "") -> None:
    """Score the current trace."""
    trace_id = langfuse.get_current_trace_id()
    if trace_id:
        langfuse.score(trace_id=trace_id, name=name, value=value, comment=comment)


# ---------------------------------------------------------------------------
# LangGraph setup
# ---------------------------------------------------------------------------
from langgraph.graph import StateGraph, START, END
from typing import TypedDict


class AnalysisState(TypedDict):
    ocr_text: str
    entities: str
    fields: str
    anomalies: str
    summary: str


def _llm_node(system_prompt: str, user_content: str) -> str:
    return call_llm([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ])


@observe(name="extract-entities")
def entities_node(state: AnalysisState) -> dict:
    content = _llm_node(ENTITIES_PROMPT, state["ocr_text"])
    langfuse.update_current_span(output=content)
    return {"entities": content}


@observe(name="extract-kvpairs")
def fields_node(state: AnalysisState) -> dict:
    content = _llm_node(KVPAIRS_PROMPT, state["ocr_text"])
    langfuse.update_current_span(output=content)
    return {"fields": content}


@observe(name="detect-anomalies")
def anomalies_node(state: AnalysisState) -> dict:
    content = _llm_node(ANOMALIES_PROMPT, state["ocr_text"])
    langfuse.update_current_span(output=content)
    return {"anomalies": content}


@observe(name="aggregate-results")
def aggregate_node(state: AnalysisState) -> dict:
    combined = (
        f"Entity Extraction:\n{state['entities']}\n\n"
        f"Key-Value Extraction:\n{state['fields']}\n\n"
        f"Anomaly Detection:\n{state['anomalies']}"
    )
    content = _llm_node(
        AGGREGATE_PROMPT,
        f"OCR Text:\n{state['ocr_text']}\n\nAnalysis results:\n{combined}",
    )
    langfuse.update_current_span(output=content)
    return {"summary": content}


# Build graph: fan-out START -> 3 nodes, fan-in -> aggregate -> END
graph = StateGraph(AnalysisState)
graph.add_node("entities", entities_node)
graph.add_node("fields", fields_node)
graph.add_node("anomalies", anomalies_node)
graph.add_node("aggregate", aggregate_node)

graph.add_edge(START, "entities")
graph.add_edge(START, "fields")
graph.add_edge(START, "anomalies")

graph.add_edge("entities", "aggregate")
graph.add_edge("fields", "aggregate")
graph.add_edge("anomalies", "aggregate")
graph.add_edge("aggregate", END)

analyzer = graph.compile()

# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

@observe(name="parallel-analysis")
def analyze_document(sample: dict) -> dict:
    ocr_text = sample["ocr_text"]
    langfuse.update_current_span(
        input=ocr_text,
        metadata={
            "pattern": "parallelization",
            "framework": FRAMEWORK,
            "use_case": "ocr",
            "source_type": sample.get("source_type", "unknown"),
        },
    )

    t0 = time.perf_counter()
    result = analyzer.invoke({
        "ocr_text": ocr_text,
        "entities": "",
        "fields": "",
        "anomalies": "",
        "summary": "",
    })
    elapsed = time.perf_counter() - t0

    # Score
    all_present = all([result["entities"], result["fields"], result["anomalies"]])
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses produced output" if all_present else "Some analyses empty",
    )

    langfuse.update_current_span(
        output=result["summary"],
        metadata={"total_time_s": round(elapsed, 2)},
    )
    return {k: result[k] for k in ("entities", "fields", "anomalies", "summary")}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"\n{'=' * 60}")
    print(f"  Lab 03 - Parallelization — OCR (barebone) [{FRAMEWORK}]")
    print(f"{'=' * 60}")

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample['source_type']})")
        print(f"  OCR text: {sample['ocr_text'][:80]}...")

        with propagate_attributes(
            tags=["lab-03", "parallelization", FRAMEWORK, "ocr", "barebone"],
            metadata={"pattern": "parallelization", "use_case": "ocr"},
        ):
            result = analyze_document(sample)

        for key in ("entities", "fields", "anomalies", "summary"):
            print(f"\n  [{key.upper()}]\n  {result[key]}")

    langfuse.flush()
    print(f"\n{'=' * 60}")
    print("  Done.")
    print(f"{'=' * 60}\n")
