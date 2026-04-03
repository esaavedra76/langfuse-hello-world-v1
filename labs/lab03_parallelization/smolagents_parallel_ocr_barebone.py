"""
Lab 03 - Parallelization — OCR Document Multi-Analysis - Barebone (smolagents)

SELF-CONTAINED script -- no shared-module imports.
3 @tool functions for analysis + a ToolCallingAgent that calls them
sequentially and then aggregates. smolagents does not natively
support parallel tool execution.

Uses raw HTTP requests to Ollama inside each tool.
"""

import os, sys, time, requests

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()

MODEL = os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

FRAMEWORK = "smolagents"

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
# smolagents setup
# ---------------------------------------------------------------------------
from smolagents import ToolCallingAgent, OpenAIServerModel, tool


@tool
def extract_entities(ocr_text: str) -> str:
    """Extract all named entities (PERSON, ORG, DATE, MONEY, ID) from OCR document text."""
    return call_llm([
        {"role": "system", "content": ENTITIES_PROMPT},
        {"role": "user", "content": ocr_text},
    ])


@tool
def extract_key_value_pairs(ocr_text: str) -> str:
    """Extract all key-value pairs (dates, amounts, names, IDs, labelled fields) from OCR document text."""
    return call_llm([
        {"role": "system", "content": KVPAIRS_PROMPT},
        {"role": "user", "content": ocr_text},
    ])


@tool
def detect_anomalies(ocr_text: str) -> str:
    """Analyze OCR document text for anomalies: math errors, missing fields, formatting issues, suspicious values."""
    return call_llm([
        {"role": "system", "content": ANOMALIES_PROMPT},
        {"role": "user", "content": ocr_text},
    ])


smol_model = OpenAIServerModel(
    model_id=MODEL,
    api_base=f"{OLLAMA_BASE}/v1",
    api_key="ollama",
)

agent = ToolCallingAgent(
    tools=[extract_entities, extract_key_value_pairs, detect_anomalies],
    model=smol_model,
    max_steps=6,
)

# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

@observe(name="parallel-analysis")
def analyze_document(sample: dict) -> str:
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
    result = agent.run(
        f"Analyze this OCR document from three perspectives, then combine "
        f"the results into a unified document profile.\n"
        f"1. Call extract_entities with the OCR text\n"
        f"2. Call extract_key_value_pairs with the OCR text\n"
        f"3. Call detect_anomalies with the OCR text\n"
        f"After getting all three results, produce a final profile with sections: "
        f"## Entities, ## Extracted Fields, ## Anomalies, ## Summary.\n\n"
        f"OCR text: {ocr_text}"
    )
    elapsed = time.perf_counter() - t0

    result_str = str(result)

    # Score: analysis-completeness
    result_lower = result_str.lower()
    has_entities = any(w in result_lower for w in ["person", "org", "date", "money", "id:"])
    has_fields = "key" in result_lower or "value" in result_lower or ":" in result_str
    has_anomalies = "anomal" in result_lower or "error" in result_lower or "no anomalies" in result_lower or "clean" in result_lower
    all_present = has_entities and has_fields and has_anomalies
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses reflected in output" if all_present else "Some analyses missing",
    )

    langfuse.update_current_span(
        output=result_str,
        metadata={"total_time_s": round(elapsed, 2)},
    )
    return result_str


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

        print(f"\n  [RESULT]\n  {result}")

    langfuse.flush()
    print(f"\n{'=' * 60}")
    print("  Done.")
    print(f"{'=' * 60}\n")
