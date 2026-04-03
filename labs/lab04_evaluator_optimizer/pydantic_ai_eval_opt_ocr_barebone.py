"""
Lab 04 - Evaluator-Optimizer Loop — OCR Extraction Refinement (Pydantic AI) [BAREBONE]

Extract structured data from OCR text, evaluate against expected fields,
and iteratively refine until the quality threshold is met (max 3 iterations).
  1. Extractor  - pulls all structured data from OCR text
  2. Evaluator  - scores completeness, accuracy, structure (0-1 each)
  3. Optimizer  - re-extracts addressing missing fields / accuracy issues

Self-contained script -- no imports from shared project modules.
Uses Pydantic AI Agents with Langfuse tracing.
"""

import os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()
MODEL = os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

from pydantic_ai import Agent, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

# -- Test data -----------------------------------------------------------------

OCR_SAMPLES = [
    {
        "source_type": "invoice",
        "ocr_text": "INVOICE INV-2026-0042\nDate: April 1, 2026\nCustomer: Acme Corp.\n\nItem              Qty    Unit Price    Total\nWidget A           3      $12.99       $38.97\nGadget B           1      $49.50       $49.50\nConnector C        5      $3.25        $16.25\n\nTOTAL: $104.72",
        "expected_fields": ["INV-2026-0042", "April 1, 2026", "Acme Corp.", "Widget A", "Gadget B", "Connector C", "$104.72"],
    },
    {
        "source_type": "form",
        "ocr_text": "EMPLOYEE ONBOARDING FORM\n\nFull Name: Alexandra M. Rivera\nEmployee ID: EMP-2026-0384\nDepartment: Engineering - Backend Team\nStart Date: April 15, 2026\nManager: Kevin O'Brien\nOffice Location: Building C, Floor 3, Desk 42\nEmail: a.rivera@company.com\nEmergency Contact: Miguel Rivera - (555) 012-3456",
        "expected_fields": ["Alexandra M. Rivera", "EMP-2026-0384", "Engineering - Backend Team", "April 15, 2026", "Kevin O'Brien", "a.rivera@company.com"],
    },
    {
        "source_type": "receipt",
        "ocr_text": "CORNER MARKET\n123 Main St, Springfield\nDate: 04/01/2026 14:32\n\nOrganic Milk 1L         $4.99\nWhole Wheat Bread       $3.49\nFree Range Eggs (12)    $6.99\nBananas (bunch)         $2.29\nCheddar Cheese 200g     $5.49\n\nTOTAL  $23.25\nPaid: VISA **** 4821\nThank you for your purchase!",
        "expected_fields": ["CORNER MARKET", "04/01/2026", "Organic Milk", "Whole Wheat Bread", "Free Range Eggs", "$23.25", "VISA **** 4821"],
    },
]
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.7

# -- Inline prompts ------------------------------------------------------------

EXTRACTOR_PROMPT = "You extract ALL structured data from OCR document text. Output every field, value, item, and amount you can find. Be thorough — do not miss any data point. Format as structured text with clear labels."
EVALUATOR_PROMPT = "You evaluate OCR data extraction quality. Given the original OCR text and the extraction output, score:\nCompleteness: X.X (0-1, were all fields found?)\nAccuracy: X.X (0-1, are extracted values correct?)\nStructure: X.X (0-1, is the output well-organized?)\nOverall: X.X (0-1, average)\nMissing: list any fields present in the OCR text but missing from extraction"
OPTIMIZER_PROMPT = "You improve OCR data extraction based on evaluator feedback. Re-extract data from the OCR text, specifically addressing the missing fields and accuracy issues noted in the feedback. Keep what was correct, fix what was wrong."

# -- Framework setup -----------------------------------------------------------

FRAMEWORK = "pydantic-ai"

model = OpenAIChatModel(MODEL, provider=OllamaProvider())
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


@observe(name="eval-opt-loop")
def refine_extraction(sample: dict) -> dict:
    ocr_text = sample["ocr_text"]
    expected_fields = sample["expected_fields"]

    langfuse.update_current_span(
        input=ocr_text,
        metadata={
            "pattern": "evaluator-optimizer",
            "framework": FRAMEWORK,
            "use_case": "ocr",
            "source_type": sample["source_type"],
            "max_iterations": MAX_ITERATIONS,
        },
    )

    # Initial extraction
    extraction = extractor_agent.run_sync(ocr_text, model_settings=settings).output
    overall = 0.0

    for i in range(MAX_ITERATIONS):
        # Evaluate
        eval_prompt = f"OCR text:\n{ocr_text}\n\nExtraction output:\n{extraction}"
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

        # Optimize
        opt_prompt = (
            f"OCR text:\n{ocr_text}\n"
            f"Current extraction:\n{extraction}\n"
            f"Feedback:\n{eval_result}"
        )
        extraction = optimizer_agent.run_sync(opt_prompt, model_settings=settings).output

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
    print(f"  Lab 04: Evaluator-Optimizer Loop — OCR (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'---' * 20}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample['source_type']})")
        print(f"  OCR text: {sample['ocr_text'][:80]}...")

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
