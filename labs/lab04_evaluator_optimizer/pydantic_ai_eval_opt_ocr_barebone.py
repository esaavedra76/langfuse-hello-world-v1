"""
Lab 04 - Evaluator-Optimizer Loop — OCR Extraction Refinement (Pydantic AI) [BAREBONE]

Multimodal evaluator-optimizer loop — sends actual document IMAGES to the LLM:
  1. Extractor  - reads the document IMAGE and extracts all structured data
  2. Evaluator  - scores extraction quality (text-only comparison)
  3. Optimizer  - re-reads the IMAGE with feedback to improve extraction

Self-contained script -- no imports from shared project modules.
Uses Pydantic AI Agents with BinaryContent for multimodal image input
and Langfuse tracing.
"""

import os, sys, time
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

from pydantic_ai import Agent, ModelSettings, BinaryContent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

# -- Image data ----------------------------------------------------------------

IMAGES_DIR = Path(__file__).resolve().parent.parent.parent / "synthetic_data" / "images"

OCR_SAMPLES = [
    {"image": "invoice_00_clean.jpg", "source_type": "invoice",
     "expected_fields": ["INV-2026-0042", "April 1, 2026", "Acme Corp.", "Widget A", "Gadget B", "Connector C", "$104.72"]},
    {"image": "form_00_clean.jpg", "source_type": "form",
     "expected_fields": ["Alexandra M. Rivera", "EMP-2026-0384", "Engineering - Backend Team", "April 15, 2026", "Kevin O'Brien", "a.rivera@company.com"]},
    {"image": "receipt_00_scanned.jpg", "source_type": "receipt",
     "expected_fields": ["CORNER MARKET", "04/01/2026", "Organic Milk", "Whole Wheat Bread", "Free Range Eggs", "$23.25", "VISA **** 4821"]},
]
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.95

# -- Inline prompts ------------------------------------------------------------

EXTRACTOR_PROMPT = _load_prompt("lab04_ocr_extractor", "You extract ALL structured data from document images. Output every field, value, item, and amount you can find. Be thorough — do not miss any data point. Format as structured text with clear labels.")
EVALUATOR_PROMPT = _load_prompt("lab04_ocr_evaluator", "You evaluate OCR data extraction quality. Given the extraction output, score:\nCompleteness: X.X (0-1, were all fields found?)\nAccuracy: X.X (0-1, are extracted values correct?)\nStructure: X.X (0-1, is the output well-organized?)\nOverall: X.X (0-1, average)\nMissing: list any fields that appear to be missing from extraction")
OPTIMIZER_PROMPT = _load_prompt("lab04_ocr_optimizer", "You improve OCR data extraction based on evaluator feedback. Re-extract data from the document image, specifically addressing the missing fields and accuracy issues noted in the feedback. Keep what was correct, fix what was wrong.")

# -- Framework setup -----------------------------------------------------------

FRAMEWORK = "pydantic-ai"

model = OpenAIChatModel(MODEL, provider=OpenAIProvider(base_url=f"{OLLAMA_BASE}/v1", api_key="ollama"))
settings = ModelSettings(max_tokens=2048, temperature=0.7)

extractor_agent = Agent(model, system_prompt=EXTRACTOR_PROMPT)
evaluator_agent = Agent(model, system_prompt=EVALUATOR_PROMPT)
optimizer_agent = Agent(model, system_prompt=OPTIMIZER_PROMPT)

# -- Helpers -------------------------------------------------------------------


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


def _parse_overall(eval_text):
    for line in eval_text.split("\n"):
        if "overall" in line.lower():
            try: return float(line.split(":")[-1].strip())
            except ValueError: pass
    return 0.5


# -- Evaluator-Optimizer Loop --------------------------------------------------


@observe(name="eval-opt-loop", as_type="chain")
def refine_extraction(sample: dict) -> dict:
    image_name = sample["image"]
    expected_fields = sample["expected_fields"]
    img_bytes = (IMAGES_DIR / image_name).read_bytes()

    langfuse.update_current_span(
        input={"image": image_name},
        metadata={
            "pattern": "evaluator-optimizer",
            "framework": FRAMEWORK,
            "use_case": "ocr",
            "source_type": sample["source_type"],
            "max_iterations": MAX_ITERATIONS,
        },
    )

    # Initial extraction from document image
    extraction = extractor_agent.run_sync(
        [
            "Extract ALL structured data from this document image.",
            BinaryContent(data=img_bytes, media_type="image/jpeg"),
        ],
        model_settings=settings,
    ).output
    overall = 0.0

    for i in range(MAX_ITERATIONS):
        # Evaluate (text-only — compares extraction against expected fields)
        eval_prompt = f"Extraction output:\n{extraction}"
        eval_result = evaluator_agent.run_sync(eval_prompt, model_settings=settings).output
        overall = _parse_overall(eval_result)

        score_trace(
            f"iteration-{i}-quality", overall,
            comment=f"Iteration {i} evaluation",
        )

        # Field-level accuracy
        output_lower = extraction.lower()
        found = sum(1 for f in expected_fields if f.lower() in output_lower)
        field_accuracy = found / len(expected_fields)
        score_trace(
            f"iteration-{i}-fields", field_accuracy,
            comment=f"{found}/{len(expected_fields)} fields found",
        )

        print(f"    Iteration {i}: score={overall:.2f}, fields={found}/{len(expected_fields)}")

        if overall >= QUALITY_THRESHOLD:
            langfuse.update_current_span(
                output=extraction,
                metadata={"iterations": i + 1, "final_score": overall,
                          "field_accuracy": field_accuracy, "converged": True},
            )
            return {"extraction": extraction, "score": overall,
                    "field_accuracy": field_accuracy,
                    "iterations": i + 1, "converged": True}

        # Optimize — re-read the image with feedback
        extraction = optimizer_agent.run_sync(
            [
                f"Current extraction:\n{extraction}\nFeedback:\n{eval_result}\n\n"
                f"Re-extract data from this document image, addressing the issues above.",
                BinaryContent(data=img_bytes, media_type="image/jpeg"),
            ],
            model_settings=settings,
        ).output

    # Final field-level accuracy
    output_lower = extraction.lower()
    found = sum(1 for f in expected_fields if f.lower() in output_lower)
    field_accuracy = found / len(expected_fields)

    score_trace("final-quality", overall)
    score_trace("final-fields", field_accuracy,
                comment=f"{found}/{len(expected_fields)} fields found")
    langfuse.update_current_span(
        output=extraction,
        metadata={"iterations": MAX_ITERATIONS, "final_score": overall,
                  "field_accuracy": field_accuracy, "converged": False},
    )
    return {"extraction": extraction, "score": overall,
            "field_accuracy": field_accuracy,
            "iterations": MAX_ITERATIONS, "converged": False}


# -- Main ----------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print(f"  Lab 04: Evaluator-Optimizer Loop — OCR Multimodal (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'---' * 20}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample['source_type']})")
        print(f"  Image: {sample['image']}")

        with propagate_attributes(tags=["lab-04", "evaluator-optimizer", FRAMEWORK, "ocr", "barebone"]):
            t0 = time.perf_counter()
            result = refine_extraction(sample)
            elapsed = time.perf_counter() - t0

        status = "CONVERGED" if result["converged"] else "MAX ITERATIONS"
        print(f"  Result: score={result['score']:.2f}, "
              f"fields={result['field_accuracy']:.0%}, "
              f"iterations={result['iterations']}, [{status}] ({elapsed:.2f}s)")
        display = result["extraction"][:300] + ("..." if len(result["extraction"]) > 300 else "")
        print(f"\n  [Extraction] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
