"""
Lab 03 - Parallelization — OCR Document Multi-Analysis - Barebone (Pydantic AI)

SELF-CONTAINED script -- no shared-module imports.
Runs 3 parallel multimodal analyses on document IMAGES (entity extraction,
key-value extraction, anomaly detection) then aggregates results via a 4th agent.

Uses BinaryContent for image input and asyncio.gather for true async parallelism.
"""

import os, sys, time, asyncio
from pathlib import Path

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

FRAMEWORK = "pydantic-ai"

# ---------------------------------------------------------------------------
# Image path helper
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
IMAGES_DIR = _PROJECT_ROOT / "synthetic_data" / "images"

# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------
OCR_SAMPLES = [
    {"image": "invoice_00_clean.jpg", "source_type": "invoice"},
    {"image": "report_00_scanned.jpg", "source_type": "report"},
]

# ---------------------------------------------------------------------------
# Inline prompts
# ---------------------------------------------------------------------------
ENTITIES_PROMPT = _load_prompt("lab03_ocr_extract_entities", (
    "Extract all named entities from this document image. List each as:\n"
    "- PERSON: name\n"
    "- ORG: organization\n"
    "- DATE: date\n"
    "- MONEY: amount\n"
    "- ID: identifier"
))

KVPAIRS_PROMPT = _load_prompt("lab03_ocr_extract_kvpairs", (
    "Extract all key-value pairs from this document image. Output each as:\n"
    "Key: Value\n"
    "Include dates, amounts, names, IDs, and any labeled fields."
))

ANOMALIES_PROMPT = _load_prompt("lab03_ocr_detect_anomalies", (
    "Analyze this document image for anomalies, errors, or missing information. Check for:\n"
    "- Math errors (do line items add up to the total?)\n"
    "- Missing required fields\n"
    "- Formatting inconsistencies\n"
    "- Suspicious or unusual values\n"
    'Output: list of findings, or "No anomalies detected" if clean.'
))

AGGREGATE_PROMPT = _load_prompt("lab03_ocr_aggregate", (
    "Combine these analysis results into a unified document profile. Format:\n"
    "## Entities\n...\n## Extracted Fields\n...\n## Anomalies\n...\n"
    "## Summary\nOne-paragraph document summary."
))

# ---------------------------------------------------------------------------
# Inline helpers
# ---------------------------------------------------------------------------

def score_trace(name: str, value: float, comment: str = "") -> None:
    """Score the current trace."""
    trace_id = langfuse.get_current_trace_id()
    if trace_id:
        langfuse.create_score(trace_id=trace_id, name=name, value=value, comment=comment)


# ---------------------------------------------------------------------------
# Pydantic AI setup — use OpenAIProvider for multimodal support
# ---------------------------------------------------------------------------
from pydantic_ai import Agent, ModelSettings, BinaryContent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

model = OpenAIChatModel(
    MODEL,
    provider=OpenAIProvider(base_url=f"{OLLAMA_BASE}/v1", api_key="ollama"),
)
settings = ModelSettings(max_tokens=2048, temperature=0.7)

entities_agent = Agent(model, system_prompt=ENTITIES_PROMPT)
fields_agent = Agent(model, system_prompt=KVPAIRS_PROMPT)
anomalies_agent = Agent(model, system_prompt=ANOMALIES_PROMPT)
aggregator_agent = Agent(model, system_prompt=AGGREGATE_PROMPT)

# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

@observe(name="parallel-analysis", as_type="chain")
async def analyze_document(sample: dict) -> dict:
    image_name = sample["image"]
    img_path = IMAGES_DIR / image_name
    img_bytes = img_path.read_bytes()

    langfuse.update_current_span(
        input={"image": image_name},
        metadata={
            "pattern": "parallelization",
            "framework": FRAMEWORK,
            "use_case": "ocr",
            "source_type": sample.get("source_type", "unknown"),
        },
    )

    # Build multimodal content
    img_content = BinaryContent(data=img_bytes, media_type="image/jpeg")

    # ---- Parallel phase: 3 agents each receive the document image ----
    t0 = time.perf_counter()
    entities_r, fields_r, anomalies_r = await asyncio.gather(
        entities_agent.run(
            ["Extract all named entities from this document image.", img_content],
            model_settings=settings,
        ),
        fields_agent.run(
            ["Extract all key-value pairs from this document image.", img_content],
            model_settings=settings,
        ),
        anomalies_agent.run(
            ["Analyze this document image for anomalies.", img_content],
            model_settings=settings,
        ),
    )
    parallel_time = time.perf_counter() - t0

    entities_output = entities_r.output
    fields_output = fields_r.output
    anomalies_output = anomalies_r.output

    # ---- Sequential aggregation — text only ----
    combined_input = (
        f"Entity Extraction:\n{entities_output}\n\n"
        f"Key-Value Extraction:\n{fields_output}\n\n"
        f"Anomaly Detection:\n{anomalies_output}"
    )
    t1 = time.perf_counter()
    summary = await aggregator_agent.run(
        f"Analysis results:\n{combined_input}",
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
    print(f"  Lab 03 - Parallelization — OCR Multimodal (barebone) [{FRAMEWORK}]")
    print(f"{'=' * 60}")

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample['source_type']})")
        print(f"  Image: {sample['image']}")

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
