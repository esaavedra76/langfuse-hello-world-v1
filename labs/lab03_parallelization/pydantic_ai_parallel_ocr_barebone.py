"""
Lab 03 - Parallelization — OCR Document Multi-Analysis - Barebone (Pydantic AI)

SELF-CONTAINED script -- no shared-module imports.
Runs 3 parallel analyses on OCR documents (entity extraction, key-value
extraction, anomaly detection) then aggregates results via a 4th agent.

Uses asyncio.gather for true async parallelism.
"""

import os, sys, time, asyncio

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()

MODEL = os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

FRAMEWORK = "pydantic-ai"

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

def score_trace(name: str, value: float, comment: str = "") -> None:
    """Score the current trace."""
    trace_id = langfuse.get_current_trace_id()
    if trace_id:
        langfuse.score(trace_id=trace_id, name=name, value=value, comment=comment)


# ---------------------------------------------------------------------------
# Pydantic AI setup
# ---------------------------------------------------------------------------
from pydantic_ai import Agent, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

model = OpenAIChatModel(MODEL, provider=OllamaProvider(base_url=OLLAMA_BASE))
settings = ModelSettings(max_tokens=2048, temperature=0.7)

entities_agent = Agent(model, system_prompt=ENTITIES_PROMPT)
fields_agent = Agent(model, system_prompt=KVPAIRS_PROMPT)
anomalies_agent = Agent(model, system_prompt=ANOMALIES_PROMPT)
aggregator_agent = Agent(model, system_prompt=AGGREGATE_PROMPT)

# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

@observe(name="parallel-analysis")
async def analyze_document(sample: dict) -> dict:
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

    # ---- Parallel phase: 3 agents at once ----
    t0 = time.perf_counter()
    entities_r, fields_r, anomalies_r = await asyncio.gather(
        entities_agent.run(ocr_text, model_settings=settings),
        fields_agent.run(ocr_text, model_settings=settings),
        anomalies_agent.run(ocr_text, model_settings=settings),
    )
    parallel_time = time.perf_counter() - t0

    entities_output = entities_r.output
    fields_output = fields_r.output
    anomalies_output = anomalies_r.output

    # ---- Sequential aggregation ----
    combined_input = (
        f"Entity Extraction:\n{entities_output}\n\n"
        f"Key-Value Extraction:\n{fields_output}\n\n"
        f"Anomaly Detection:\n{anomalies_output}"
    )
    t1 = time.perf_counter()
    summary = await aggregator_agent.run(
        f"OCR Text:\n{ocr_text}\n\nAnalysis results:\n{combined_input}",
        model_settings=settings,
    )
    aggregate_time = time.perf_counter() - t1

    # ---- Score ----
    all_present = all([entities_output, fields_output, anomalies_output])
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses produced output" if all_present else "Some analyses empty",
    )

    langfuse.update_current_span(
        output=summary.output,
        metadata={
            "parallel_time_s": round(parallel_time, 2),
            "aggregate_time_s": round(aggregate_time, 2),
        },
    )
    return {
        "entities": entities_output,
        "fields": fields_output,
        "anomalies": anomalies_output,
        "summary": summary.output,
    }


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
            result = asyncio.run(analyze_document(sample))

        for key in ("entities", "fields", "anomalies", "summary"):
            print(f"\n  [{key.upper()}]\n  {result[key]}")

    langfuse.flush()
    print(f"\n{'=' * 60}")
    print("  Done.")
    print(f"{'=' * 60}\n")
