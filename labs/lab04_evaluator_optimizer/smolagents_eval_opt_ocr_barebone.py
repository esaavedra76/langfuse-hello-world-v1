"""
Lab 04 - Evaluator-Optimizer Loop — OCR Extraction Refinement (smolagents) [BAREBONE]

ToolCallingAgent with extract/evaluate/optimize tools.
Extract structured data from OCR text, evaluate against expected fields,
and iteratively refine until the quality threshold is met (max 3 iterations).

Self-contained script -- no imports from shared project modules.
Uses smolagents ToolCallingAgent with Langfuse tracing.
"""

import os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()
MODEL = os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

from smolagents import ToolCallingAgent, OpenAIServerModel, tool
import requests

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

AGENT_PROMPT = (
    "Extract all structured data from this OCR text using the evaluator-optimizer loop:\n\n"
    "{ocr_text}\n\nProcess:\n"
    "1. extract_data to produce an initial extraction\n"
    "2. evaluate_extraction to score it\n"
    "3. If Overall < 0.7, optimize_extraction with feedback, then evaluate again\n"
    "4. Max {max_iter} evaluation cycles. Return the FINAL extraction text."
)

# -- Framework setup -----------------------------------------------------------

FRAMEWORK = "smolagents"

# -- Helpers -------------------------------------------------------------------


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


def call_llm(messages, max_tokens=2048, temperature=0.7):
    """Call Ollama chat API directly. Returns (content, usage_dict)."""
    resp = requests.post(
        f"{OLLAMA_BASE}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"] or ""
    usage = {
        "input": data.get("usage", {}).get("prompt_tokens", 0),
        "output": data.get("usage", {}).get("completion_tokens", 0),
    }
    return content, usage


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    """Langfuse-traced LLM call -- logs input, output, model, and token usage."""
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
    )
    content, usage = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content, usage_details=usage)
    return content


def _parse_overall(eval_text):
    for line in eval_text.split("\n"):
        if "overall" in line.lower():
            try: return float(line.split(":")[-1].strip())
            except ValueError: pass
    return 0.5


# -- Tools ---------------------------------------------------------------------


@tool
def extract_data(ocr_text: str) -> str:
    """Extract ALL structured data from OCR document text. Use this first.
    Args:
        ocr_text: The raw OCR text to extract data from.
    Returns:
        Structured extraction of all fields, values, items, and amounts.
    """
    return traced_llm_call([{"role": "system", "content": EXTRACTOR_PROMPT},
                            {"role": "user", "content": ocr_text}])


@tool
def evaluate_extraction(ocr_text: str, extraction: str) -> str:
    """Score an OCR extraction on Completeness, Accuracy, Structure, Overall (0-1). Use after extracting or optimizing.
    Args:
        ocr_text: The original OCR text.
        extraction: The extraction output to evaluate.
    Returns:
        Scores and list of missing fields.
    """
    return traced_llm_call([{"role": "system", "content": EVALUATOR_PROMPT},
                            {"role": "user", "content": (
                                f"OCR text:\n{ocr_text}\n\n"
                                f"Extraction output:\n{extraction}"
                            )}])


@tool
def optimize_extraction(ocr_text: str, extraction: str, feedback: str) -> str:
    """Improve OCR data extraction based on evaluator feedback. Use when Overall score < 0.7.
    Args:
        ocr_text: The original OCR text.
        extraction: The current extraction to improve.
        feedback: The evaluator's feedback and scores.
    Returns:
        An improved extraction addressing missing fields and accuracy issues.
    """
    return traced_llm_call([{"role": "system", "content": OPTIMIZER_PROMPT},
                            {"role": "user", "content": (
                                f"OCR text:\n{ocr_text}\n"
                                f"Current extraction:\n{extraction}\n"
                                f"Feedback:\n{feedback}"
                            )}])


smolagents_model = OpenAIServerModel(
    model_id=MODEL,
    api_base=f"{OLLAMA_BASE}/v1",
    api_key="ollama",
)
agent = ToolCallingAgent(
    tools=[extract_data, evaluate_extraction, optimize_extraction],
    model=smolagents_model,
    max_steps=10,
)


# -- Score extraction ----------------------------------------------------------


def _extract_eval_scores(agent_obj) -> list[float]:
    """Walk the agent step log to find evaluation scores from tool observations."""
    scores = []
    for step in agent_obj.step_log:
        if hasattr(step, "observations") and step.observations:
            obs = step.observations if isinstance(step.observations, str) else str(step.observations)
            if "overall" in obs.lower():
                scores.append(_parse_overall(obs))
    return scores


# -- Evaluator-Optimizer Loop --------------------------------------------------


@observe(name="eval-opt-loop")
def refine_extraction(sample: dict) -> dict:
    ocr_text = sample["ocr_text"]
    expected_fields = sample["expected_fields"]

    langfuse.update_current_span(input=ocr_text, metadata={
        "pattern": "evaluator-optimizer", "framework": FRAMEWORK,
        "use_case": "ocr", "source_type": sample["source_type"],
        "max_iterations": MAX_ITERATIONS,
    })

    response = str(agent.run(
        AGENT_PROMPT.format(ocr_text=ocr_text, max_iter=MAX_ITERATIONS)
    ))

    scores = _extract_eval_scores(agent)
    final_score = scores[-1] if scores else 0.5
    converged = final_score >= QUALITY_THRESHOLD

    # Field-level accuracy on the final response
    output_lower = response.lower()
    found = sum(1 for f in expected_fields if f.lower() in output_lower)
    field_accuracy = found / len(expected_fields)

    for idx, s in enumerate(scores):
        score_trace(f"iteration-{idx}-quality", s, comment=f"Iteration {idx} evaluation")
        print(f"    Iteration {idx}: score={s:.2f}")

    score_trace("final-quality", final_score, comment=f"Final after {len(scores)} evaluation(s)")
    score_trace("final-fields", field_accuracy,
                comment=f"{found}/{len(expected_fields)} fields found")

    langfuse.update_current_span(output=response, metadata={
        "iterations": len(scores), "final_score": final_score,
        "field_accuracy": field_accuracy, "converged": converged,
    })
    return {"extraction": response, "score": final_score,
            "field_accuracy": field_accuracy,
            "iterations": len(scores), "converged": converged}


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
